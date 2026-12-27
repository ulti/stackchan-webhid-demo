#pragma once
#include <Arduino.h>
#include <cmath>
#include <cstdint>

// Synthesizes a fun, buzzy New Year's Party Horn / Kazoo-toot waveform (16 kHz mono int16)
// into a PSRAM buffer so StackChan can celebrate when you gently press its head down!
class PartyHornSynth {
public:
    static constexpr uint32_t kSampleRate = 16000;
    static constexpr size_t   kDurationMs = 620;
    static constexpr size_t   kNumSamples = (kSampleRate * kDurationMs) / 1000; // 9920 samples (~19.8 KB PSRAM)

    const int16_t* samples() {
        if (!_buf) {
            _buf = static_cast<int16_t*>(ps_malloc(kNumSamples * sizeof(int16_t)));
            if (_buf) generate(_buf);
        }
        return _buf;
    }

    size_t length() const { return kNumSamples; }

private:
    int16_t* _buf = nullptr;

    static void generate(int16_t* out) {
        float phase = 0.0f;
        for (size_t i = 0; i < kNumSamples; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            float u = t / (static_cast<float>(kDurationMs) * 0.001f); // 0..1

            // Classic party-horn pitch scoop: quick upward slide (340 -> 595 Hz), playful flutter, slight end lift
            float f0;
            if (u < 0.14f) {
                float k = u / 0.14f;
                f0 = 340.0f + 245.0f * (1.0f - (1.0f - k) * (1.0f - k));
            } else if (u < 0.82f) {
                f0 = 585.0f + 16.0f * sinf(t * 2.0f * 3.1415926f * 26.0f); // paper-reed flutter!
            } else {
                float k = (u - 0.82f) / 0.18f;
                f0 = 585.0f + 35.0f * k;
            }

            phase += 2.0f * 3.1415926f * f0 / static_cast<float>(kSampleRate);
            if (phase > 6.2831853f) phase -= 6.2831853f;

            // Buzzy brassy reed harmonics (bright kazoo/party-horn timbre)
            float sig = 0.42f * sinf(phase)
                      + 0.36f * sinf(2.0f * phase)
                      + 0.28f * sinf(3.0f * phase)
                      + 0.20f * sinf(4.0f * phase)
                      + 0.14f * sinf(5.0f * phase)
                      + 0.09f * sinf(6.0f * phase)
                      + 0.06f * sinf(7.0f * phase);

            // Soft brass clip + punchy envelope
            sig = tanhf(sig * 1.4f);
            float env = 1.0f;
            if (u < 0.04f) env = u / 0.04f;
            else if (u > 0.86f) env = (1.0f - u) / 0.14f;
            // Subtle flutter amplitude ripple
            env *= (0.88f + 0.12f * sinf(t * 2.0f * 3.1415926f * 26.0f));

            int32_t s = static_cast<int32_t>(lroundf(sig * env * 22000.0f));
            if (s > 32767) s = 32767;
            else if (s < -32768) s = -32768;
            out[i] = static_cast<int16_t>(s);
        }
    }
};
