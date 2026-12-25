#pragma once

#include <Arduino.h>
#include <M5StackChan.h>
#include <BLE.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <driver/i2s_std.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "ima_adpcm.h"

// ============================================================================
// Full-Duplex Video Call Mode (Mode 5) for M5Stack StackChan
//
// Runs ALL FOUR streams simultaneously over BLE 5.0 2M PHY:
//   1. StackChan Camera (GC0308 160x120 JPEG) -> Phone ('V','J' packets)
//   2. Phone Camera (160x120 JPEG)            -> StackChan 320x240 LCD ('P','V' packets)
//   3. StackChan Dual Mic (ES7210 8kHz ADPCM) -> Phone ('C','A' 167 B packets, 4.2 KB/s)
//   4. Phone Mic (8kHz ADPCM)                 -> StackChan Speaker (AW88298, 'C','A' 167 B)
//
// Hardware trick that makes full-duplex audio + camera coexist cleanly on CoreS3/StackChan:
//   - AW88298 (speaker, DOUT=GPIO13) and ES7210 (mics, DIN=GPIO14) share I2S_NUM_1 clocks
//     (MCLK=0, BCK=34, WS=33), so ESP-IDF i2s_std runs them simultaneously in full-duplex!
//   - Both audio codecs only need M5.In_I2C once at init; after that, we release M5.In_I2C
//     for the GC0308 camera while I2S DMA + SPI LCD + UART1 servos + BLE all run concurrently!
// ============================================================================
class VideoCallController {
public:
    // Video packet headers
    static constexpr uint8_t kOutVidMagic0 = 0x56; // 'V' (StackChan -> Phone, shared with SecurityCam)
    static constexpr uint8_t kOutVidMagic1 = 0x4A; // 'J'
    static constexpr uint8_t kInVidMagic0  = 0x50; // 'P' (Phone -> StackChan)
    static constexpr uint8_t kInVidMagic1  = 0x56; // 'V'
    static constexpr size_t  kVidHdrBytes  = 9;
    static constexpr size_t  kMaxOutChunk  = 216;  // 9 + 216 = 225 B (1 BLE 5.0 DLE PDU)

    // Bidirectional 8 kHz IMA-ADPCM voice packets ('C','A')
    static constexpr uint8_t  kAudioMagic0       = 0x43; // 'C'
    static constexpr uint8_t  kAudioMagic1       = 0x41; // 'A'
    static constexpr uint32_t kCallSampleRate    = 8000;
    static constexpr size_t   kAudioPayloadBytes = 160;  // 320 nibbles
    static constexpr size_t   kAudioSamples      = 321;  // 1 + 320 = 40.125 ms @ 8 kHz
    static constexpr size_t   kAudioPacketBytes  = ImaAdpcmEncoder::kHeaderBytes + kAudioPayloadBytes; // 167 B

    static constexpr size_t   kMaxRxJpgBytes     = 32768; // PSRAM buffer for incoming phone JPEG
    static constexpr size_t   kSpkRingMask       = 4095;  // 4096 mono samples (~512 ms @ 8 kHz)
    static constexpr size_t   kTxAudioSlots      = 8;     // Lock-free Core 0 -> Core 1 ADPCM packet ring

    void begin(lgfx::LovyanGFX& disp) {
        _disp = &disp;
    }

    bool isActive() const     { return _active; }
    bool isCamRunning() const { return _camRunning; }
    bool ownsI2c() const      { return _camRunning; }

    void setActive(bool active) {
        if (_active == active) return;
        _active = active;
        _hwDirty = true;
        _otaPaused = false;
        if (!active) {
            discardOutJpg();
        } else {
            _lastPhoneVidMs = 0;
            _rxFrameValid = false;
            _rxTotalLen = 0;
            _rxReceived = 0;
            _lastStatusMs = 0;
            _standbyDirty = true;
        }
    }

    void configure(bool camOn, bool micOn, uint8_t spkVolPct, bool ledsOn, uint8_t quality, uint8_t flags) {
        uint8_t newQ   = (quality >= 15 && quality <= 60) ? quality : _quality;
        uint8_t newOri = flags & 0x03;
        uint8_t newExp = (flags >> 2) & 0x03;
        bool newDuck   = ((flags & (1 << 4)) != 0);

        bool needHw = (camOn != _camEnabled) ||
                      (ledsOn != _ledsEnabled) ||
                      (newOri != _orientFlags) ||
                      (newExp != _expMode);

        _camEnabled  = camOn;
        _micEnabled  = micOn;
        _spkVolPct   = (spkVolPct > 100) ? 100 : spkVolPct;
        _ledsEnabled = ledsOn;
        _quality     = newQ;
        _orientFlags = newOri;
        _expMode     = newExp;
        _echoDuck    = newDuck;

        if (needHw) {
            _hwDirty = true;
            _standbyDirty = true;
        }
        _lastStatusMs = 0;
    }

    void setLedColor(uint8_t r, uint8_t g, uint8_t b, bool on) {
        _ledR = r; _ledG = g; _ledB = b;
        _ledsEnabled = on;
        if (_active) _hwDirty = true;
    }

    void pauseForOta() {
        if (_otaPaused) return;
        _otaPaused = true;
        teardownAll();
        M5.Display.setBrightness(200);
        _hwDirty = true;
        _standbyDirty = true;
    }

    // Core 1: feed an incoming 167-byte 'C','A' phone voice packet into speaker PCM ring
    void onRxAudioPacket(const uint8_t* pkt167) {
        if (!_active || !_i2sRunning || !pkt167 || !_spkRing) return;
        int16_t decoded[kAudioSamples];
        size_t n = ImaAdpcmEncoder::decodePacket(pkt167, kAudioPayloadBytes, decoded);

        uint32_t w = _spkWrite;
        uint32_t r = _spkRead;
        // Keep latency low (< ~200 ms): if ring is overly full, advance read slightly
        uint32_t avail = w - r;
        if (avail > 2000) {
            _spkRead = w - 1200;
        }
        for (size_t i = 0; i < n; ++i) {
            _spkRing[w & kSpkRingMask] = decoded[i];
            w++;
        }
        _spkWrite = w;
    }

    // Core 1: feed an incoming 'P','V' phone JPEG chunk; renders full-screen 320x240 when complete!
    void onRxVideoChunk(uint8_t frameId, uint16_t totalLen, uint16_t offset, const uint8_t* data, uint16_t chunkLen, uint32_t now) {
        if (!_active || !_disp || totalLen == 0 || totalLen > kMaxRxJpgBytes) return;
        if (static_cast<uint32_t>(offset) + chunkLen > totalLen) return;
        if (!_rxJpgBuf) {
            _rxJpgBuf = static_cast<uint8_t*>(ps_malloc(kMaxRxJpgBytes));
            if (!_rxJpgBuf) return;
        }

        if (frameId != _rxFrameId || totalLen != _rxTotalLen) {
            _rxFrameId = frameId;
            _rxTotalLen = totalLen;
            _rxReceived = 0;
            _rxFrameValid = true;
        }
        if (!_rxFrameValid) return;

        memcpy(_rxJpgBuf + offset, data, chunkLen);
        _rxReceived += chunkLen;

        if (_rxReceived >= _rxTotalLen) {
            _rxFrameValid = false;
            // Verify JPEG SOI (0xFF 0xD8) before decoding onto SPI LCD (zero I2C used!)
            if (_rxTotalLen > 4 && _rxJpgBuf[0] == 0xFF && _rxJpgBuf[1] == 0xD8) {
                // 160x120 JPEG scaled 2x -> full 320x240 screen
                _disp->drawJpg(_rxJpgBuf, _rxTotalLen, 0, 0, 320, 240, 0, 0, 2.0f, 2.0f);
                _lastPhoneVidMs = now;
            }
        }
    }

    // Called on Core 1 once M5.Mic & M5.Speaker are stopped
    void syncHardware(bool audioIdle) {
        _otaPaused = false;
        if (!_hwDirty) return;
        if (_active && !audioIdle) return;

        _hwDirty = false;
        teardownAll();

        if (!_active) {
            M5.Display.setBrightness(200);
            return;
        }

        // 1. M5.In_I2C is active right now: set LEDs, brightness, and init BOTH audio codecs!
        if (_ledsEnabled) {
            M5StackChan.showRgbColor(_ledR, _ledG, _ledB);
        } else {
            M5StackChan.showRgbColor(0, 0, 0);
        }
        M5.Display.setBrightness(200);
        _standbyDirty = true;

        // Allocate all large buffers in PSRAM (zero internal DMA DRAM consumed!)
        if (!_rxJpgBuf) {
            _rxJpgBuf = static_cast<uint8_t*>(ps_malloc(kMaxRxJpgBytes));
        }
        if (!_spkRing) {
            _spkRing = static_cast<int16_t*>(ps_malloc((kSpkRingMask + 1) * sizeof(int16_t)));
        }
        if (!_txAudioRing) {
            _txAudioRing = static_cast<uint8_t*>(ps_malloc(kTxAudioSlots * kAudioPacketBytes));
        }

        // 2. Configure AW88298 speaker + ES7210 dual mics over M5.In_I2C FIRST (tiny I2C writes, zero DMA allocated yet!)
        configureAudioCodecsOnI2c();

        // 3. Init GC0308 camera BEFORE creating I2S DMA channels so esp_camera gets maximum contiguous internal DMA RAM!
        if (_camEnabled) {
            M5.In_I2C.release();
            delay(15);

            camera_config_t cfg = buildCameraConfig();
            _lastInitErr = esp_camera_init(&cfg);
            if (_lastInitErr == ESP_OK) {
                _camRunning = true;
                sensor_t* s = esp_camera_sensor_get();
                if (s) {
                    s->set_hmirror(s, (_orientFlags & 1) ? 1 : 0);
                    s->set_vflip(s, (_orientFlags & 2) ? 1 : 0);
                    applyGc0308ExposureTuning(s, _expMode);
                }
                for (int i = 0; i < 2; ++i) {
                    camera_fb_t* f = esp_camera_fb_get();
                    if (f) esp_camera_fb_return(f);
                }
            } else {
                _camRunning = false;
                M5.In_I2C.begin();
                delay(10);
            }
        } else {
            _lastInitErr = ESP_OK;
        }

        // 4. Now start full-duplex I2S_NUM_1 DMA + Core 0 audio task (zero I2C used!)
        startFullDuplexI2s();
        _lastStatusMs = 0;
    }

    // Core 1 loop tick while in Video Call Mode
    void tick(BLEStream& ble, uint32_t now) {
        if (!_active) return;

        const bool bleConn = ble.isConnected();

        // 1. PRIORITY 1: Flush outgoing 8 kHz IMA-ADPCM mic packets from Core 0 -> BLE
        while (_txAudioRead != _txAudioWrite) {
            uint32_t slot = _txAudioRead % kTxAudioSlots;
            if (bleConn && _micEnabled && _txAudioRing) {
                ble.write(_txAudioRing + slot * kAudioPacketBytes, kAudioPacketBytes);
            }
            _txAudioRead = _txAudioRead + 1;
        }

        // 2. PRIORITY 2: Pump in-flight outgoing GC0308 JPEG chunks (paced ~5 ms per chunk to leave room for voice)
        if (_txJpgBuf) {
            if (!bleConn) {
                discardOutJpg();
            } else if (now - _lastChunkMs >= 5) {
                _lastChunkMs = now;
                size_t rem = _txJpgLen - _txOffset;
                size_t chunkLen = (rem > kMaxOutChunk) ? kMaxOutChunk : rem;
                uint8_t pkt[kVidHdrBytes + kMaxOutChunk];
                pkt[0] = kOutVidMagic0;
                pkt[1] = kOutVidMagic1;
                pkt[2] = _txFrameId;
                pkt[3] = static_cast<uint8_t>(_txJpgLen & 0xFF);
                pkt[4] = static_cast<uint8_t>((_txJpgLen >> 8) & 0xFF);
                pkt[5] = static_cast<uint8_t>(_txOffset & 0xFF);
                pkt[6] = static_cast<uint8_t>((_txOffset >> 8) & 0xFF);
                pkt[7] = static_cast<uint8_t>(chunkLen & 0xFF);
                pkt[8] = static_cast<uint8_t>((chunkLen >> 8) & 0xFF);
                memcpy(pkt + kVidHdrBytes, _txJpgBuf + _txOffset, chunkLen);
                ble.write(pkt, kVidHdrBytes + chunkLen);

                _txOffset += chunkLen;
                if (_txOffset >= _txJpgLen) {
                    discardOutJpg();
                }
            }
        }

        // 3. Status heartbeat when camera is off or idle
        if (bleConn && !_txJpgBuf && (now - _lastStatusMs >= 800)) {
            _lastStatusMs = now;
            sendStatusPacket(ble);
        }

        // 4. Standby banner if no phone video has arrived in the last 3 seconds
        bool hasPhoneVideo = (_lastPhoneVidMs != 0) && ((now - _lastPhoneVidMs) < 3000);
        if (!hasPhoneVideo && (_standbyDirty || (now - _lastStandbyDrawMs >= 900))) {
            _standbyDirty = false;
            _lastStandbyDrawMs = now;
            drawWaitingScreen(bleConn);
        }

        // 5. Capture next StackChan camera frame when previous outgoing JPEG finished
        if (!_camRunning || _txJpgBuf != nullptr || !bleConn) return;
        if (now - _lastCaptureMs < 20) return;
        _lastCaptureMs = now;

        camera_fb_t* fb = esp_camera_fb_get();
        if (!fb) return;

        uint8_t* jpgBuf = nullptr;
        size_t jpgLen = 0;
        if (frame2jpg(fb, _quality, &jpgBuf, &jpgLen)) {
            if (jpgBuf && jpgLen > 0 && jpgLen <= 65000) {
                _txJpgBuf = jpgBuf;
                _txJpgLen = jpgLen;
                _txOffset = 0;
                _txFrameId++;
                _lastChunkMs = 0;
            } else if (jpgBuf) {
                free(jpgBuf);
            }
        } else if (jpgBuf) {
            free(jpgBuf);
        }
        esp_camera_fb_return(fb);
    }

private:
    static constexpr uint8_t kAw9523Addr  = 0x58;
    static constexpr uint8_t kAw88298Addr = 0x36;
    static constexpr uint8_t kEs7210Addr  = 0x40;

    static void aw88298Write(uint8_t reg, uint16_t val) {
        uint16_t be = __builtin_bswap16(val);
        M5.In_I2C.writeRegister(kAw88298Addr, reg, reinterpret_cast<const uint8_t*>(&be), 2, 400000);
    }

    static void es7210Write(uint8_t reg, uint8_t val) {
        M5.In_I2C.writeRegister8(kEs7210Addr, reg, val, 400000);
    }

    void configureAudioCodecsOnI2c() {
        // 1. Configure AW88298 Speaker Amp @ 8,000 Hz over M5.In_I2C
        M5.In_I2C.bitOn(kAw9523Addr, 0x02, 0x04, 400000); // CoreS3 speaker amp enable
        aw88298Write(0x61, 0x0673); // boost disabled
        aw88298Write(0x04, 0x4040); // I2SEN=1 AMPPD=0 PWDN=0
        aw88298Write(0x05, 0x0008); // HMUTE=0
        aw88298Write(0x06, 0x14C0); // 8 kHz (rate index 0), I2SBCK=16*2
        aw88298Write(0x0C, 0x0064); // full hardware amp gain (scaled smoothly in software)

        // 2. Configure ES7210 Dual-Mic ADC over M5.In_I2C (matches M5Unified CoreS3 setup)
        es7210Write(0x00, 0xFF); // RESET_CTL
        struct RegVal { uint8_t r; uint8_t v; };
        static constexpr RegVal kEs7210Init[] = {
            { 0x00, 0x41 }, // RESET_CTL
            { 0x01, 0x1F }, // CLK_ON_OFF
            { 0x06, 0x00 }, // DIGITAL_PDN
            { 0x07, 0x20 }, // ADC_OSR
            { 0x08, 0x10 }, // MODE_CFG
            { 0x09, 0x30 }, // TCT0
            { 0x0A, 0x30 }, // TCT1
            { 0x20, 0x0A }, // ADC34_HPF2
            { 0x21, 0x2A }, // ADC34_HPF1
            { 0x22, 0x0A }, // ADC12_HPF2
            { 0x23, 0x2A }, // ADC12_HPF1
            { 0x02, 0xC1 }, // MCLK/LRCK divider (works with MCLK = 256 * fs)
            { 0x04, 0x01 },
            { 0x05, 0x00 },
            { 0x11, 0x60 },
            { 0x40, 0x42 }, // ANALOG_SYS
            { 0x41, 0x70 }, // MICBIAS12
            { 0x42, 0x70 }, // MICBIAS34
            { 0x43, 0x1B }, // MIC1_GAIN (+27 dB)
            { 0x44, 0x1B }, // MIC2_GAIN (+27 dB)
            { 0x45, 0x00 },
            { 0x46, 0x00 },
            { 0x47, 0x00 },
            { 0x48, 0x00 },
            { 0x49, 0x00 },
            { 0x4A, 0x00 },
            { 0x4B, 0x00 }, // MIC12_PDN on
            { 0x4C, 0xFF }, // MIC34_PDN off
            { 0x01, 0x14 }, // CLK_ON_OFF
        };
        for (const auto& rv : kEs7210Init) {
            es7210Write(rv.r, rv.v);
        }
    }

    void startFullDuplexI2s() {
        if (_i2sRunning || !_spkRing || !_txAudioRing) return;

        // Reset lock-free rings
        _spkWrite = 0; _spkRead = 0;
        _txAudioWrite = 0; _txAudioRead = 0;
        _txAudioSeq = 0;
        _adpcmEnc.reset();
        _dcPrevIn = 0.0f; _dcPrevOut = 0.0f;
        _spkEnv = 0.0f;

        // Create full-duplex I2S_NUM_1 TX (DOUT=13) + RX (DIN=14) channels at 8,000 Hz
        i2s_chan_config_t chanCfg = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_MASTER);
        chanCfg.dma_desc_num  = 4;
        chanCfg.dma_frame_num = 160; // 20 ms per DMA buffer @ 8 kHz (compact 5 KB total DMA)
        chanCfg.auto_clear_after_cb = true;

        if (i2s_new_channel(&chanCfg, &_i2sTx, &_i2sRx) != ESP_OK) {
            _i2sTx = nullptr;
            _i2sRx = nullptr;
            return;
        }

        i2s_std_config_t stdCfg{};
        stdCfg.clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(kCallSampleRate);
        stdCfg.slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
        stdCfg.gpio_cfg.mclk = GPIO_NUM_0;
        stdCfg.gpio_cfg.bclk = GPIO_NUM_34;
        stdCfg.gpio_cfg.ws   = GPIO_NUM_33;
        stdCfg.gpio_cfg.dout = GPIO_NUM_13;
        stdCfg.gpio_cfg.din  = GPIO_NUM_14;
        stdCfg.gpio_cfg.invert_flags.mclk_inv = false;
        stdCfg.gpio_cfg.invert_flags.bclk_inv = false;
        stdCfg.gpio_cfg.invert_flags.ws_inv   = false;

        bool ok = (i2s_channel_init_std_mode(_i2sTx, &stdCfg) == ESP_OK) &&
                  (i2s_channel_init_std_mode(_i2sRx, &stdCfg) == ESP_OK) &&
                  (i2s_channel_enable(_i2sTx) == ESP_OK) &&
                  (i2s_channel_enable(_i2sRx) == ESP_OK);
        if (!ok) {
            stopFullDuplexAudio(false);
            return;
        }

        _i2sRunning = true;
        _audioTaskStop = false;
        xTaskCreatePinnedToCore(audioTaskTrampoline, "vcall_audio", 3072, this, 3, &_audioTask, 0);
    }

    void stopFullDuplexAudio(bool muteCodecsOnI2c) {
        if (_audioTask) {
            _audioTaskStop = true;
            uint32_t t0 = millis();
            while (_audioTask && (millis() - t0 < 250)) {
                delay(5);
            }
        }
        _i2sRunning = false;
        if (_i2sTx) {
            i2s_channel_disable(_i2sTx);
            i2s_del_channel(_i2sTx);
            _i2sTx = nullptr;
        }
        if (_i2sRx) {
            i2s_channel_disable(_i2sRx);
            i2s_del_channel(_i2sRx);
            _i2sRx = nullptr;
        }
        if (muteCodecsOnI2c) {
            aw88298Write(0x04, 0x4000); // I2SEN=0
            M5.In_I2C.bitOff(kAw9523Addr, 0x02, 0x04, 400000);
            es7210Write(0x00, 0xFF);    // ES7210 reset/sleep
        }
    }

    void teardownAll() {
        discardOutJpg();
        // Stop audio task & I2S first (doesn't use I2C)
        stopFullDuplexAudio(false);
        // Stop camera & restore M5.In_I2C
        if (_camRunning) {
            esp_camera_deinit();
            _camRunning = false;
            M5.In_I2C.begin();
            delay(15);
        }
        // Now M5.In_I2C is guaranteed active: power down speaker amp & mic ADC cleanly
        aw88298Write(0x04, 0x4000);
        M5.In_I2C.bitOff(kAw9523Addr, 0x02, 0x04, 400000);
        es7210Write(0x00, 0xFF);
    }

    static void audioTaskTrampoline(void* arg) {
        static_cast<VideoCallController*>(arg)->audioTaskLoop();
    }

    void audioTaskLoop() {
        constexpr size_t kBlock = 160; // 20 ms @ 8 kHz
        // Keep audio task buffers compact in PSRAM so task stack stays tiny (< 1 KB used)
        int16_t* txStereo = static_cast<int16_t*>(ps_malloc(kBlock * 2 * sizeof(int16_t)));
        int16_t* rxStereo = static_cast<int16_t*>(ps_malloc(kBlock * 2 * sizeof(int16_t)));
        int16_t* micFifo  = static_cast<int16_t*>(ps_malloc(512 * sizeof(int16_t)));
        size_t  micFifoLen = 0;

        if (!txStereo || !rxStereo || !micFifo) {
            if (txStereo) free(txStereo);
            if (rxStereo) free(rxStereo);
            if (micFifo)  free(micFifo);
            _audioTask = nullptr;
            vTaskDelete(nullptr);
            return;
        }

        // Pre-prime 1 silent TX block (20 ms) so TX DMA stays 1 buffer ahead of RX with zero underrun
        memset(txStereo, 0, kBlock * 2 * sizeof(int16_t));
        size_t preW = 0;
        i2s_channel_write(_i2sTx, txStereo, kBlock * 2 * sizeof(int16_t), &preW, pdMS_TO_TICKS(25));

        while (!_audioTaskStop && _i2sRunning) {
            // 1. Pull up to 160 mono samples from incoming phone audio ring -> stereo I2S TX
            float volGain = static_cast<float>(_spkVolPct) * 0.01f;
            float spkSqSum = 0.0f;
            uint32_t r = _spkRead;
            uint32_t w = _spkWrite;
            for (size_t i = 0; i < kBlock; ++i) {
                int16_t s = 0;
                if (r != w && _spkRing) {
                    int32_t v = static_cast<int32_t>(lroundf(_spkRing[r & kSpkRingMask] * volGain));
                    if (v > 32767) v = 32767;
                    else if (v < -32768) v = -32768;
                    s = static_cast<int16_t>(v);
                    r++;
                }
                txStereo[i * 2]     = s;
                txStereo[i * 2 + 1] = s;
                float fs = static_cast<float>(s) * (1.0f / 32768.0f);
                spkSqSum += fs * fs;
            }
            _spkRead = r;

            float spkRms = sqrtf(spkSqSum * (1.0f / kBlock));
            // Fast attack, gentle 180 ms release for smooth echo suppression
            _spkEnv = (spkRms > _spkEnv) ? (0.65f * spkRms + 0.35f * _spkEnv)
                                         : (0.12f * spkRms + 0.88f * _spkEnv);

            size_t bytesWritten = 0;
            i2s_channel_write(_i2sTx, txStereo, kBlock * 2 * sizeof(int16_t), &bytesWritten, pdMS_TO_TICKS(35));

            // 2. Simultaneously read 160 stereo frames from ES7210 dual mics -> encode 8 kHz ADPCM
            size_t bytesRead = 0;
            if (i2s_channel_read(_i2sRx, rxStereo, kBlock * 2 * sizeof(int16_t), &bytesRead, pdMS_TO_TICKS(35)) == ESP_OK && bytesRead >= 4) {
                size_t frames = bytesRead / 4;
                // Gentle echo ducking when StackChan speaker is playing loud phone audio
                float duckGain = 1.0f;
                if (_echoDuck && _spkEnv > 0.018f) {
                    float excess = (_spkEnv - 0.018f) * 14.0f;
                    if (excess > 1.0f) excess = 1.0f;
                    duckGain = 1.0f - 0.84f * excess; // up to ~-16 dB duck while remote person speaks
                }
                const float micGain = 3.2f * duckGain;

                for (size_t i = 0; i < frames; ++i) {
                    float mono = 0.5f * (static_cast<float>(rxStereo[i * 2]) + static_cast<float>(rxStereo[i * 2 + 1]));
                    // 1st-order DC blocker (fc ~ 35 Hz @ 8 kHz)
                    float hp = mono - _dcPrevIn + 0.97f * _dcPrevOut;
                    _dcPrevIn = mono;
                    _dcPrevOut = hp;

                    int32_t boosted = static_cast<int32_t>(lroundf(hp * micGain));
                    if (boosted > 32767) boosted = 32767;
                    else if (boosted < -32768) boosted = -32768;

                    if (micFifoLen < 512) {
                        micFifo[micFifoLen++] = static_cast<int16_t>(boosted);
                    }
                }

                while (micFifoLen >= kAudioSamples) {
                    if (_micEnabled && _txAudioRing && (_txAudioWrite - _txAudioRead) < (kTxAudioSlots - 1)) {
                        uint32_t slot = _txAudioWrite % kTxAudioSlots;
                        _adpcmEnc.encodeCustomPacket(kAudioMagic0, kAudioMagic1, micFifo, kAudioPayloadBytes,
                                                     _txAudioSeq++, _txAudioRing + slot * kAudioPacketBytes);
                        _txAudioWrite = _txAudioWrite + 1;
                    }
                    size_t rem = micFifoLen - kAudioSamples;
                    if (rem > 0) memmove(micFifo, micFifo + kAudioSamples, rem * sizeof(int16_t));
                    micFifoLen = rem;
                }
            }
        }

        free(txStereo);
        free(rxStereo);
        free(micFifo);
        _audioTask = nullptr;
        vTaskDelete(nullptr);
    }

    static camera_config_t buildCameraConfig() {
        camera_config_t c{};
        c.pin_pwdn       = -1;
        c.pin_reset      = -1;
        c.pin_xclk       = -1;
        c.pin_sccb_sda   = 12;
        c.pin_sccb_scl   = 11;
        c.pin_d7         = 47;
        c.pin_d6         = 48;
        c.pin_d5         = 16;
        c.pin_d4         = 15;
        c.pin_d3         = 42;
        c.pin_d2         = 41;
        c.pin_d1         = 40;
        c.pin_d0         = 39;
        c.pin_vsync      = 46;
        c.pin_href       = 38;
        c.pin_pclk       = 45;
        c.xclk_freq_hz   = 20000000;
        c.ledc_timer     = LEDC_TIMER_0;
        c.ledc_channel   = LEDC_CHANNEL_0;
        c.pixel_format   = PIXFORMAT_RGB565;
        c.frame_size     = FRAMESIZE_QQVGA; // 160x120 for snappy 2-way BLE video
        c.jpeg_quality   = 12;
        c.fb_count       = 2;
        c.fb_location    = CAMERA_FB_IN_PSRAM;
        c.grab_mode      = CAMERA_GRAB_LATEST;
        c.sccb_i2c_port  = -1;
        return c;
    }

    static void applyGc0308ExposureTuning(sensor_t* s, uint8_t expMode) {
        if (!s || !s->set_reg) return;
        s->set_exposure_ctrl(s, 1);
        s->set_gain_ctrl(s, 1);
        s->set_whitebal(s, 1);
        s->set_reg(s, 0xFE, 0xFF, 0x00);

        uint8_t  targetY  = 0x70;
        uint16_t expLvl3  = 0x03C0;
        uint16_t expLvl4  = 0x05A0;
        uint8_t  maxPostG = 0xD8;
        uint8_t  maxPreG  = 0x60;
        if (expMode == 1) {
            targetY  = 0x84;
            expLvl3  = 0x05A0;
            expLvl4  = 0x0780;
            maxPostG = 0xF0;
            maxPreG  = 0x78;
        } else if (expMode == 2) {
            targetY  = 0x58;
            expLvl3  = 0x02D0;
            expLvl4  = 0x03C0;
            maxPostG = 0xC0;
            maxPreG  = 0x50;
        }

        s->set_reg(s, 0xD3, 0xFF, targetY);
        s->set_reg(s, 0xE6, 0xFF, 0x01);
        s->set_reg(s, 0xE7, 0xFF, 0xE0);
        s->set_reg(s, 0xE8, 0xFF, static_cast<uint8_t>((expLvl3 >> 8) & 0xFF));
        s->set_reg(s, 0xE9, 0xFF, static_cast<uint8_t>(expLvl3 & 0xFF));
        s->set_reg(s, 0xEA, 0xFF, static_cast<uint8_t>((expLvl4 >> 8) & 0xFF));
        s->set_reg(s, 0xEB, 0xFF, static_cast<uint8_t>(expLvl4 & 0xFF));
        s->set_reg(s, 0xEC, 0x30, 0x30);
        s->set_reg(s, 0xEE, 0xFF, maxPostG);
        s->set_reg(s, 0xEF, 0xFF, maxPreG);
    }

    void discardOutJpg() {
        if (_txJpgBuf) {
            free(_txJpgBuf);
            _txJpgBuf = nullptr;
        }
        _txJpgLen = 0;
        _txOffset = 0;
    }

    void sendStatusPacket(BLEStream& ble) {
        uint8_t flags = 0;
        if (_camRunning)        flags |= (1 << 0);
        if (_ledsEnabled)       flags |= (1 << 1);
        if (_micEnabled)        flags |= (1 << 2);
        if (_i2sRunning)        flags |= (1 << 6); // bit6 = full-duplex call audio active
        uint16_t err16 = static_cast<uint16_t>(_lastInitErr & 0xFFFF);
        uint8_t pkt[kVidHdrBytes] = {
            kOutVidMagic0, kOutVidMagic1, _txFrameId,
            0, 0, // totalLen=0 -> status packet
            flags,
            static_cast<uint8_t>(err16 & 0xFF),
            static_cast<uint8_t>((err16 >> 8) & 0xFF),
            _quality
        };
        ble.write(pkt, sizeof(pkt));
    }

    void drawWaitingScreen(bool bleConn) {
        if (!_disp) return;
        _disp->fillScreen(0x0842);
        _disp->drawRoundRect(16, 18, 288, 204, 14, 0x2B95);
        _disp->setTextDatum(lgfx::middle_center);

        _disp->setTextSize(2);
        _disp->setTextColor(0x5EFF, 0x0842);
        _disp->drawString("VIDEO CALL", 160, 66);

        _disp->setTextSize(1);
        _disp->setTextColor(0xDEFB, 0x0842);
        _disp->drawString(bleConn ? "Waiting for phone video..." : "Connect BLE to start call", 160, 114);

        char info[56];
        snprintf(info, sizeof(info), "Cam:%s  Mic:%s  Spk:%u%%",
                 _camRunning ? "ON" : "OFF",
                 (_i2sRunning && _micEnabled) ? "ON" : "OFF",
                 static_cast<unsigned>(_spkVolPct));
        _disp->setTextColor(0x8E7F, 0x0842);
        _disp->drawString(info, 160, 154);

        _disp->setTextColor(0x6B4D, 0x0842);
        _disp->drawString("Full-duplex 8kHz voice + 2-way video", 160, 188);
    }

    lgfx::LovyanGFX* _disp = nullptr;
    bool      _active = false;
    bool      _camEnabled = true;
    volatile bool _micEnabled = true;
    volatile uint8_t _spkVolPct = 75;
    bool      _ledsEnabled = false;
    uint8_t   _quality = 24;
    uint8_t   _orientFlags = 0;
    uint8_t   _expMode = 0;
    volatile bool _echoDuck = true;
    uint8_t   _ledR = 16, _ledG = 95, _ledB = 140;

    bool      _camRunning = false;
    volatile bool _i2sRunning = false;
    bool      _hwDirty = false;
    bool      _otaPaused = false;
    bool      _standbyDirty = true;
    esp_err_t _lastInitErr = ESP_OK;

    // Full-duplex I2S handles + Core 0 audio task
    i2s_chan_handle_t _i2sTx = nullptr;
    i2s_chan_handle_t _i2sRx = nullptr;
    TaskHandle_t      _audioTask = nullptr;
    volatile bool     _audioTaskStop = false;

    // Lock-free incoming speaker PCM ring in PSRAM (Core 1 writes, Core 0 reads)
    int16_t*          _spkRing = nullptr;
    volatile uint32_t _spkWrite = 0;
    volatile uint32_t _spkRead  = 0;

    // Lock-free outgoing mic ADPCM ring in PSRAM (Core 0 writes, Core 1 reads & sends over BLE)
    uint8_t*          _txAudioRing = nullptr;
    volatile uint32_t _txAudioWrite = 0;
    volatile uint32_t _txAudioRead  = 0;
    uint16_t          _txAudioSeq = 0;
    ImaAdpcmEncoder   _adpcmEnc;
    float             _dcPrevIn = 0.0f;
    float             _dcPrevOut = 0.0f;
    float             _spkEnv = 0.0f;

    // Outgoing GC0308 JPEG state
    uint8_t*  _txJpgBuf = nullptr;
    size_t    _txJpgLen = 0;
    size_t    _txOffset = 0;
    uint8_t   _txFrameId = 0;
    uint32_t  _lastChunkMs = 0;
    uint32_t  _lastCaptureMs = 0;
    uint32_t  _lastStatusMs = 0;
    uint32_t  _lastStandbyDrawMs = 0;

    // Incoming Phone JPEG reassembly (PSRAM)
    uint8_t*  _rxJpgBuf = nullptr;
    uint8_t   _rxFrameId = 0;
    uint16_t  _rxTotalLen = 0;
    uint16_t  _rxReceived = 0;
    bool      _rxFrameValid = false;
    uint32_t  _lastPhoneVidMs = 0;
};
