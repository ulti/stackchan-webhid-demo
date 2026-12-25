#pragma once
#include <cstdint>
#include <cmath>
#include <cstring>

// Lightweight 256-point Radix-2 real FFT + 20-band log spectrum analyzer
// Runs in <0.4 ms on ESP32-S3 FPU. Designed for lock-free single-producer
// (USB Audio callback) -> single-consumer (60 Hz visualizer loop).
class AudioSpectrum256 {
public:
    static constexpr size_t kN = 256;
    static constexpr size_t kBands = 20;

    void begin() {
        for (size_t i = 0; i < kN; ++i) {
            _hann[i] = 0.5f * (1.0f - cosf(2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(kN - 1)));
        }
        // Precompute bit-reversal table
        for (size_t i = 0; i < kN; ++i) {
            size_t x = i, rev = 0;
            for (int b = 0; b < 8; ++b) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            _bitRev[i] = static_cast<uint8_t>(rev);
        }
        // Precompute twiddle factors for stages 1..8
        for (size_t i = 0; i < kN / 2; ++i) {
            float ang = -2.0f * 3.14159265f * static_cast<float>(i) / static_cast<float>(kN);
            _cosTab[i] = cosf(ang);
            _sinTab[i] = sinf(ang);
        }
        // Logarithmic bin boundaries across bins 1..120 (93.75 Hz .. 11.25 kHz @ 24 kHz)
        static const uint8_t kEdges[kBands + 1] = {
            1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 19, 24, 30, 38, 48, 60, 74, 90, 104, 114, 124
        };
        memcpy(_bandEdge, kEdges, sizeof(kEdges));
    }

    // Called from USB Audio task at 48 kHz mono; decimates 2x -> 24 kHz
    inline void pushSample48k(int16_t mono) {
        _decimToggle = !_decimToggle;
        if (_decimToggle) return;
        float s = static_cast<float>(mono) * (1.0f / 32768.0f);
        uint8_t wb = _writeBuf;
        _inBuf[wb][_writePos++] = s;
        if (_writePos >= kN) {
            _writePos = 0;
            _frameIsMic[wb] = false;
            _readyBuf = wb;
            _writeBuf = wb ^ 1;
            _hasNewFrame = true;
        }
    }

    // Called from M5.Mic capture callback with a 24 kHz mono block (typically 256 samples)
    inline void pushBlock24k(const int16_t* samples, size_t count) {
        if (!samples || count == 0) return;
        // Remove DC bias across the incoming block so low FFT bins stay clean
        int32_t sum = 0;
        for (size_t i = 0; i < count; ++i) sum += samples[i];
        float mean = static_cast<float>(sum) / static_cast<float>(count);

        uint8_t wb = _writeBuf;
        for (size_t i = 0; i < count; ++i) {
            float s = (static_cast<float>(samples[i]) - mean) * (1.0f / 32768.0f);
            _inBuf[wb][_writePos++] = s;
            if (_writePos >= kN) {
                _writePos = 0;
                _frameIsMic[wb] = true;
                _readyBuf = wb;
                wb ^= 1;
                _writeBuf = wb;
                _hasNewFrame = true;
            }
        }
    }

    // Called at 60 Hz from display loop
    void update(uint32_t nowMs) {
        bool hadAudio = _hasNewFrame;
        if (_hasNewFrame) {
            _hasNewFrame = false;
            _lastFrameMs = nowMs;
            uint8_t rb = _readyBuf;
            bool isMic = _frameIsMic[rb];

            // Window & bit-reverse load
            for (size_t i = 0; i < kN; ++i) {
                uint8_t r = _bitRev[i];
                _re[r] = _inBuf[rb][i] * _hann[i];
                _im[r] = 0.0f;
            }

            // Iterative Radix-2 Cooley-Tukey FFT
            for (size_t size = 2; size <= kN; size <<= 1) {
                size_t half = size >> 1;
                size_t step = kN / size;
                for (size_t i = 0; i < kN; i += size) {
                    size_t tw = 0;
                    for (size_t j = 0; j < half; ++j) {
                        float wr = _cosTab[tw];
                        float wi = _sinTab[tw];
                        tw += step;
                        size_t u = i + j;
                        size_t v = u + half;
                        float tr = wr * _re[v] - wi * _im[v];
                        float ti = wr * _im[v] + wi * _re[v];
                        _re[v] = _re[u] - tr;
                        _im[v] = _im[u] - ti;
                        _re[u] += tr;
                        _im[u] += ti;
                    }
                }
            }

            // Group bins into 20 log bands
            float rawBand[kBands];
            float frameMax = 0.0f;
            for (size_t b = 0; b < kBands; ++b) {
                uint8_t b0 = _bandEdge[b];
                uint8_t b1 = _bandEdge[b + 1];
                float maxMag = 0.0f;
                for (uint8_t k = b0; k < b1; ++k) {
                    float m = sqrtf(_re[k] * _re[k] + _im[k] * _im[k]);
                    if (m > maxMag) maxMag = m;
                }
                float tilt = 1.0f + 0.07f * static_cast<float>(b);
                rawBand[b] = maxMag * tilt;
                if (rawBand[b] > frameMax) frameMax = rawBand[b];
            }

            if (isMic) {
                // Fast-attack, slow-release AGC so whispers, voice, and loud music all fill the box cleanly
                if (frameMax > _micAgc) {
                    _micAgc = _micAgc * 0.50f + frameMax * 0.50f;
                } else {
                    _micAgc = _micAgc * 0.985f + frameMax * 0.015f;
                }
                if (_micAgc < 0.006f) _micAgc = 0.006f;
            }

            for (size_t b = 0; b < kBands; ++b) {
                float norm;
                if (isMic) {
                    float rel = rawBand[b] / _micAgc;
                    norm = log1pf(rel * 4.5f) * (1.0f / 1.70475f); // 1 / ln(5.5)
                } else {
                    norm = log1pf(rawBand[b] * 0.45f) / 3.2f;
                }
                if (norm > 1.0f) norm = 1.0f;
                if (norm < 0.0f) norm = 0.0f;

                if (norm > _bars[b]) {
                    _bars[b] = _bars[b] * 0.35f + norm * 0.65f;
                } else {
                    _bars[b] = _bars[b] * 0.78f + norm * 0.22f;
                }
            }
        } else if (nowMs - _lastFrameMs > 80) {
            // Smooth decay when silent
            for (size_t b = 0; b < kBands; ++b) {
                _bars[b] *= 0.86f;
                if (_bars[b] < 0.005f) _bars[b] = 0.0f;
            }
        }

        // Peak-hold caps (slow gravity fall)
        for (size_t b = 0; b < kBands; ++b) {
            if (_bars[b] >= _peaks[b]) {
                _peaks[b] = _bars[b];
            } else {
                _peaks[b] -= 0.015f;
                if (_peaks[b] < 0.0f) _peaks[b] = 0.0f;
            }
        }
        (void)hadAudio;
    }

    const float* bars() const { return _bars; }
    const float* peaks() const { return _peaks; }

private:
    float _hann[kN] = {};
    uint8_t _bitRev[kN] = {};
    float _cosTab[kN / 2] = {};
    float _sinTab[kN / 2] = {};
    uint8_t _bandEdge[kBands + 1] = {};

    float _inBuf[2][kN] = {};
    volatile bool _frameIsMic[2] = {false, false};
    volatile uint8_t _writeBuf = 0;
    volatile uint8_t _readyBuf = 0;
    volatile bool _hasNewFrame = false;
    size_t _writePos = 0;
    bool _decimToggle = false;
    uint32_t _lastFrameMs = 0;

    float _re[kN] = {};
    float _im[kN] = {};
    float _bars[kBands] = {};
    float _peaks[kBands] = {};
    float _micAgc = 0.02f;
};
