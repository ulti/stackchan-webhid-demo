#pragma once
#include <cstdint>
#include <cstddef>

// Lightweight self-contained IMA-ADPCM 4-bit encoder for streaming 22,050 Hz mono mic audio
// over BLE NUS at 50 Hz (441 samples = 20.0 ms -> 227 bytes/packet = 11.35 KB/s).
// Each packet carries its own initial predictor & step index so a dropped BLE packet never drifts.
class ImaAdpcmEncoder {
public:
    static constexpr size_t kFrameSamples = 441;  // 20.0 ms @ 22,050 Hz (exact Beat This! Live hop)
    static constexpr size_t kHeaderBytes  = 7;    // [0x41, 0x55, seq(2), pred(2), stepIdx(1)]
    static constexpr size_t kPayloadBytes = 220;  // 440 samples * 4 bits
    static constexpr size_t kPacketBytes  = kHeaderBytes + kPayloadBytes; // 227 bytes (< 1 BLE DLE PDU)

    void reset() { _stepIdx = 0; }

    void encodePacket(const int16_t* samples, uint16_t seq, uint8_t* outPkt) {
        int32_t pred = samples[0];
        int32_t idx  = _stepIdx;

        outPkt[0] = 0x41; // 'A'
        outPkt[1] = 0x55; // 'U'
        outPkt[2] = static_cast<uint8_t>(seq & 0xFF);
        outPkt[3] = static_cast<uint8_t>((seq >> 8) & 0xFF);
        outPkt[4] = static_cast<uint8_t>(pred & 0xFF);
        outPkt[5] = static_cast<uint8_t>((pred >> 8) & 0xFF);
        outPkt[6] = static_cast<uint8_t>(idx);

        uint8_t* dst = outPkt + kHeaderBytes;
        for (size_t i = 1; i < kFrameSamples; i += 2) {
            uint8_t lo = encodeSample(samples[i], pred, idx);
            uint8_t hi = encodeSample(samples[i + 1], pred, idx);
            *dst++ = static_cast<uint8_t>(lo | (hi << 4));
        }
        _stepIdx = idx;
    }

private:
    int32_t _stepIdx = 0;

    static inline uint8_t encodeSample(int16_t sample, int32_t& pred, int32_t& idx) {
        static constexpr int8_t kIdxTab[16] = {
            -1, -1, -1, -1, 2, 4, 6, 8,
            -1, -1, -1, -1, 2, 4, 6, 8
        };
        static constexpr int16_t kStepTab[89] = {
            7, 8, 9, 10, 11, 12, 13, 14, 16, 17,
            19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
            50, 55, 60, 66, 73, 80, 88, 97, 107, 118,
            130, 143, 157, 173, 190, 209, 230, 253, 279, 307,
            337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
            876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066,
            2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358,
            5894, 6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899,
            15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767
        };

        int32_t step = kStepTab[idx];
        int32_t diff = static_cast<int32_t>(sample) - pred;
        uint8_t code = 0;
        if (diff < 0) {
            code = 8;
            diff = -diff;
        }
        int32_t vpdiff = step >> 3;
        if (diff >= step) {
            code |= 4;
            diff -= step;
            vpdiff += step;
        }
        step >>= 1;
        if (diff >= step) {
            code |= 2;
            diff -= step;
            vpdiff += step;
        }
        step >>= 1;
        if (diff >= step) {
            code |= 1;
            vpdiff += step;
        }
        if (code & 8) pred -= vpdiff;
        else          pred += vpdiff;

        if (pred > 32767)       pred = 32767;
        else if (pred < -32768) pred = -32768;

        idx += kIdxTab[code];
        if (idx < 0)       idx = 0;
        else if (idx > 88) idx = 88;
        return code;
    }
};
