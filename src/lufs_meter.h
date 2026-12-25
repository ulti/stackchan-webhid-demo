#pragma once
#include <cstdint>
#include <cstddef>
#include <cmath>

// Real-time ITU-R BS.1770-4 / EBU R128 K-weighted Momentary LUFS meter (400 ms sliding window).
// Uses exact analytical bilinear-transformed Stage 1 (pre-filter high-shelf) + Stage 2 (RLB high-pass)
// biquads at fs = 22,050 Hz (mic native rate; USB 48 kHz is 2x decimated to ~24 kHz).
class LufsMeter {
public:
    static constexpr size_t kWindowBlocks = 35; // 35 * 256 / 22050 = 406 ms (BS.1770 Momentary window)

    void begin() {
        reset();
    }

    void reset() {
        _s1z1 = _s1z2 = 0.0f;
        _s2z1 = _s2z2 = 0.0f;
        for (size_t i = 0; i < kWindowBlocks; ++i) _blockPower[i] = 0.0f;
        _ringPos = 0;
        _ringCount = 0;
        _powerSum = 0.0f;
        _lufs = -70.0f;
        _energy = 0.0f;
        _floorLufs = -48.0f;
        _ceilLufs = -22.0f;
        _usbAccPower = 0.0f;
        _usbAccCount = 0;
        _usbDecim = false;
    }

    // Push a 22,050 Hz mono block (typically 256 samples from M5.Mic)
    void pushBlock22k(const int16_t* samples, size_t count) {
        if (!samples || count == 0) return;
        float sumSq = 0.0f;
        for (size_t i = 0; i < count; ++i) {
            float x = static_cast<float>(samples[i]) * (1.0f / 32768.0f);
            float y = filterKWeight(x);
            sumSq += y * y;
        }
        commitBlockMeanSq(sumSq / static_cast<float>(count));
    }

    // Push 48 kHz mono USB speaker samples (2x decimated -> ~24 kHz)
    inline void pushSample48k(int16_t mono) {
        _usbDecim = !_usbDecim;
        if (_usbDecim) return;
        float x = static_cast<float>(mono) * (1.0f / 32768.0f);
        float y = filterKWeight(x);
        _usbAccPower += y * y;
        if (++_usbAccCount >= 256) {
            commitBlockMeanSq(_usbAccPower * (1.0f / 256.0f));
            _usbAccPower = 0.0f;
            _usbAccCount = 0;
        }
    }

    float lufs() const { return _lufs; }
    // Normalized perceptual loudness (0.0 = quiet room .. 1.0 = loud music/singing)
    float energy() const { return _energy; }

private:
    // ITU-R BS.1770-4 Stage 1 (High-shelf acoustic head model, +4 dB > 1682 Hz) @ 22,050 Hz
    static constexpr float kS1B0 =  1.47982535f;
    static constexpr float kS1B1 = -2.17072861f;
    static constexpr float kS1B2 =  0.86084248f;
    static constexpr float kS1A1 = -1.33830534f;
    static constexpr float kS1A2 =  0.50824456f;

    // ITU-R BS.1770-4 Stage 2 (RLB High-pass ~38.1 Hz) @ 22,050 Hz
    static constexpr float kS2B0 =  0.98922801f;
    static constexpr float kS2B1 = -1.97845601f;
    static constexpr float kS2B2 =  0.98922801f;
    static constexpr float kS2A1 = -1.97839760f;
    static constexpr float kS2A2 =  0.97851442f;

    // Direct Form II Transposed biquad state
    float _s1z1 = 0.0f, _s1z2 = 0.0f;
    float _s2z1 = 0.0f, _s2z2 = 0.0f;

    float _blockPower[kWindowBlocks] = {};
    size_t _ringPos = 0;
    size_t _ringCount = 0;
    float _powerSum = 0.0f;

    volatile float _lufs = -70.0f;
    volatile float _energy = 0.0f;
    float _floorLufs = -48.0f;
    float _ceilLufs  = -22.0f;

    float _usbAccPower = 0.0f;
    size_t _usbAccCount = 0;
    bool _usbDecim = false;

    inline float filterKWeight(float x) {
        // Stage 1
        float y1 = kS1B0 * x + _s1z1;
        _s1z1 = kS1B1 * x - kS1A1 * y1 + _s1z2;
        _s1z2 = kS1B2 * x - kS1A2 * y1;
        // Stage 2
        float y2 = kS2B0 * y1 + _s2z1;
        _s2z1 = kS2B1 * y1 - kS2A1 * y2 + _s2z2;
        _s2z2 = kS2B2 * y1 - kS2A2 * y2;
        return y2;
    }

    void commitBlockMeanSq(float meanSq) {
        _powerSum -= _blockPower[_ringPos];
        _blockPower[_ringPos] = meanSq;
        _powerSum += meanSq;
        if (_powerSum < 0.0f) _powerSum = 0.0f;

        _ringPos = (_ringPos + 1) % kWindowBlocks;
        if (_ringCount < kWindowBlocks) _ringCount++;

        float avgPower = _powerSum / static_cast<float>(_ringCount);
        float lufsVal = -0.691f + 10.0f * log10f(avgPower + 1e-10f);
        if (lufsVal < -70.0f) lufsVal = -70.0f;
        if (lufsVal > 0.0f)   lufsVal = 0.0f;
        _lufs = lufsVal;

        // Adaptive room floor/ceiling so quiet rooms still show calm twinkle and music pops dynamically
        if (lufsVal < _floorLufs) {
            _floorLufs = _floorLufs * 0.90f + lufsVal * 0.10f;
        } else {
            _floorLufs = _floorLufs * 0.9985f + lufsVal * 0.0015f;
        }
        if (_floorLufs < -62.0f) _floorLufs = -62.0f;
        if (_floorLufs > -28.0f) _floorLufs = -28.0f;

        float minCeil = _floorLufs + 18.0f;
        if (lufsVal > _ceilLufs) {
            _ceilLufs = _ceilLufs * 0.80f + lufsVal * 0.20f;
        } else {
            _ceilLufs = _ceilLufs * 0.995f + minCeil * 0.005f;
        }
        if (_ceilLufs < minCeil) _ceilLufs = minCeil;
        if (_ceilLufs > -6.0f)   _ceilLufs = -6.0f;

        float norm = (lufsVal - (_floorLufs + 2.0f)) / (_ceilLufs - (_floorLufs + 2.0f));
        if (norm < 0.0f) norm = 0.0f;
        if (norm > 1.0f) norm = 1.0f;

        // Smooth fast attack / gentle release for lively visual twinkle
        float cur = _energy;
        _energy = (norm > cur) ? (cur * 0.45f + norm * 0.55f) : (cur * 0.85f + norm * 0.15f);
    }
};
