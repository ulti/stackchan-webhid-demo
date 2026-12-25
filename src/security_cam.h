#pragma once

#include <Arduino.h>
#include <M5StackChan.h>
#include <BLE.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <cstdio>
#include <cstring>

// ============================================================================
// Security Camera Mode Controller for M5Stack StackChan (CoreS3 GC0308 Sensor)
//
// - Captures RGB565 frames into PSRAM (160x120 Fast or 320x240 Sharp)
// - Encodes JPEG in software via frame2jpg() and streams non-blocking chunks
//   over BLE NUS ([0x56, 0x4A, frameId, totalLen(u16), off(u16), chunkLen(u16), data])
// - Cleanly manages shared GPIO 12/11 internal I2C bus handoff between M5.In_I2C
//   (PY32 RGB LEDs + AXP2101 backlight) and esp_camera SCCB so LEDs, camera,
//   and stealth screen toggles work 100% reliably over BLE with zero bus conflict.
// - Pan/tilt servos run on UART_NUM_1 (GPIO 6/7) and remain responsive at all times.
// ============================================================================
class SecurityCamController {
public:
    static constexpr uint8_t kMagic0 = 0x56; // 'V'
    static constexpr uint8_t kMagic1 = 0x4A; // 'J'
    static constexpr size_t  kHeaderBytes = 9;
    static constexpr size_t  kMaxChunkBytes = 224; // 9 + 224 = 233 B (1 BLE 5.0 DLE-251 PDU)

    void begin(lgfx::LovyanGFX& disp) {
        _disp = &disp;
    }

    bool isActive() const     { return _active; }
    bool isCamRunning() const { return _camRunning; }
    bool ownsI2c() const      { return _camRunning; }
    bool camEnabled() const   { return _camEnabled; }
    bool ledsEnabled() const  { return _ledsEnabled; }
    bool screenEnabled() const{ return _screenEnabled; }
    uint8_t resMode() const   { return _resMode; }
    uint8_t quality() const   { return _quality; }
    uint8_t orient() const    { return _orientFlags; }

    void setActive(bool active) {
        if (_active == active) return;
        _active = active;
        _hwDirty = true;
        _standbyDirty = true;
        if (!active) {
            discardTxBuf();
        } else {
            _fpsCount = 0;
            _fpsWindowMs = millis();
            _measuredFps = 0.0f;
            _lastStatusMs = 0;
        }
    }

    void configure(bool camOn, bool ledsOn, bool screenOn, uint8_t resMode, uint8_t quality, uint8_t orientFlags) {
        uint8_t newRes = (resMode != 0) ? 1 : 0;
        uint8_t newQ = (quality >= 10 && quality <= 80) ? quality : _quality;
        uint8_t newOri = orientFlags & 0x03;

        bool changed = (camOn != _camEnabled) ||
                       (ledsOn != _ledsEnabled) ||
                       (screenOn != _screenEnabled) ||
                       (newRes != _resMode) ||
                       (newOri != _orientFlags);
        _camEnabled = camOn;
        _ledsEnabled = ledsOn;
        _screenEnabled = screenOn;
        _resMode = newRes;
        _quality = newQ;
        _orientFlags = newOri;
        if (changed) {
            _hwDirty = true;
            _standbyDirty = true;
        }
        _lastStatusMs = 0; // Push updated status immediately
    }

    void setLedColor(uint8_t r, uint8_t g, uint8_t b, bool on) {
        _ledR = r;
        _ledG = g;
        _ledB = b;
        _ledsEnabled = on;
        if (_active) {
            _hwDirty = true;
        }
    }

    // Immediate safe teardown for BLE OTA so M5.In_I2C & display brightness are restored
    void pauseForOta() {
        if (_otaPaused) return;
        _otaPaused = true;
        discardTxBuf();
        if (_camRunning) {
            esp_camera_deinit();
            _camRunning = false;
            M5.In_I2C.begin();
            delay(10);
        }
        M5.Display.setBrightness(200);
        _hwDirty = true;
        _standbyDirty = true;
    }

    // Must be called on Core 1 once audio (M5.Mic / M5.Speaker) is stopped when _active==true
    void syncHardware(bool audioIdle) {
        _otaPaused = false;
        if (!_hwDirty) return;
        // Wait until I2S audio codecs are fully stopped before touching M5.In_I2C for camera init
        if (_active && _camEnabled && !audioIdle) return;

        _hwDirty = false;
        discardTxBuf();

        // 1. If camera is currently running, cleanly stop it and restore M5.In_I2C
        if (_camRunning) {
            esp_camera_deinit();
            _camRunning = false;
            M5.In_I2C.begin();
            delay(15);
        }

        // 2. While M5.In_I2C is active, apply LEDs & display backlight cleanly
        if (_active) {
            if (_ledsEnabled) {
                uint8_t r = (_ledR == 0 && _ledG == 0 && _ledB == 0) ? 16 : _ledR;
                uint8_t g = (_ledR == 0 && _ledG == 0 && _ledB == 0) ? 68 : _ledG;
                uint8_t b = (_ledR == 0 && _ledG == 0 && _ledB == 0) ? 28 : _ledB;
                M5StackChan.showRgbColor(r, g, b);
            } else {
                M5StackChan.showRgbColor(0, 0, 0);
            }

            if (!_screenEnabled) {
                if (_disp) _disp->fillScreen(0);
                M5.Display.setBrightness(0);
            } else {
                M5.Display.setBrightness(200);
                _standbyDirty = true;
            }
        } else {
            // Leaving Security Camera Mode: ensure screen backlight is restored
            M5.Display.setBrightness(200);
            return;
        }

        // 3. If camera should be ON, hand GPIO 12/11 I2C bus over to esp_camera
        if (_camEnabled) {
            if (_screenEnabled && _disp) {
                drawStatusBanner("Starting GC0308...", 0xFFE0);
            }
            M5.In_I2C.release();
            delay(15);

            camera_config_t cfg = buildCameraConfig(_resMode);
            _lastInitErr = esp_camera_init(&cfg);
            if (_lastInitErr == ESP_OK) {
                _camRunning = true;
                sensor_t* s = esp_camera_sensor_get();
                if (s) {
                    s->set_hmirror(s, (_orientFlags & 1) ? 1 : 0);
                    s->set_vflip(s, (_orientFlags & 2) ? 1 : 0);
                }
                // Warm up 1 frame so exposure settles
                camera_fb_t* f = esp_camera_fb_get();
                if (f) esp_camera_fb_return(f);
            } else {
                _camRunning = false;
                M5.In_I2C.begin();
                delay(10);
                M5.Display.setBrightness(200);
                _standbyDirty = true;
            }
        } else {
            _lastInitErr = ESP_OK;
        }
        _lastStatusMs = 0;
    }

    // Called every Core 1 loop() iteration while in Security Camera Mode
    void tick(BLEStream& ble, uint32_t now) {
        if (!_active) return;

        const bool bleConn = ble.isConnected();

        // 1. Pump in-flight BLE JPEG chunks (1 DLE PDU per ~4 ms -> ~55 KB/s without blocking servos!)
        if (_txJpgBuf) {
            if (!bleConn) {
                discardTxBuf();
            } else if (now - _lastChunkMs >= 4) {
                _lastChunkMs = now;
                size_t rem = _txJpgLen - _txOffset;
                size_t chunkLen = (rem > kMaxChunkBytes) ? kMaxChunkBytes : rem;
                uint8_t pkt[kHeaderBytes + kMaxChunkBytes];
                pkt[0] = kMagic0;
                pkt[1] = kMagic1;
                pkt[2] = _txFrameId;
                pkt[3] = static_cast<uint8_t>(_txJpgLen & 0xFF);
                pkt[4] = static_cast<uint8_t>((_txJpgLen >> 8) & 0xFF);
                pkt[5] = static_cast<uint8_t>(_txOffset & 0xFF);
                pkt[6] = static_cast<uint8_t>((_txOffset >> 8) & 0xFF);
                pkt[7] = static_cast<uint8_t>(chunkLen & 0xFF);
                pkt[8] = static_cast<uint8_t>((chunkLen >> 8) & 0xFF);
                memcpy(pkt + kHeaderBytes, _txJpgBuf + _txOffset, chunkLen);
                ble.write(pkt, kHeaderBytes + chunkLen);

                _txOffset += chunkLen;
                if (_txOffset >= _txJpgLen) {
                    discardTxBuf();
                }
            }
        }

        // 2. Send periodic 9-byte status heartbeat (totalLen == 0) when idle / cam OFF
        if (bleConn && !_txJpgBuf && (now - _lastStatusMs >= 650)) {
            _lastStatusMs = now;
            sendStatusPacket(ble);
        }

        // 3. Standby UI when camera is OFF or failed to initialize
        if (!_camRunning) {
            if (_screenEnabled && (_standbyDirty || (now - _lastStandbyDrawMs >= 800))) {
                _standbyDirty = false;
                _lastStandbyDrawMs = now;
                drawStandbyScreen(bleConn);
            }
            return;
        }

        // 4. Capture next frame when previous BLE JPEG finished transmitting
        //    (or ~12 fps for local viewfinder when BLE is disconnected)
        if (_txJpgBuf != nullptr) return;
        uint32_t minGapMs = bleConn ? 10 : 75;
        if (now - _lastCaptureMs < minGapMs) return;
        _lastCaptureMs = now;

        camera_fb_t* fb = esp_camera_fb_get();
        if (!fb) return;

        // Render local viewfinder on StackChan's SPI display (zero I2C used!)
        if (_screenEnabled && _disp) {
            renderLocalViewfinder(fb, bleConn);
        }

        // Software-encode JPEG & queue for chunked BLE streaming when connected
        if (bleConn) {
            uint8_t* jpgBuf = nullptr;
            size_t jpgLen = 0;
            if (frame2jpg(fb, _quality, &jpgBuf, &jpgLen)) {
                if (jpgBuf && jpgLen > 0 && jpgLen <= 65000) {
                    _txJpgBuf = jpgBuf;
                    _txJpgLen = jpgLen;
                    _txOffset = 0;
                    _txFrameId++;
                    _lastChunkMs = 0; // Send first chunk immediately next tick
                } else if (jpgBuf) {
                    free(jpgBuf);
                }
            } else if (jpgBuf) {
                free(jpgBuf);
            }
        }

        esp_camera_fb_return(fb);

        _fpsCount++;
        if (now - _fpsWindowMs >= 1000) {
            _measuredFps = (_fpsCount * 1000.0f) / static_cast<float>(now - _fpsWindowMs);
            _fpsCount = 0;
            _fpsWindowMs = now;
        }
    }

private:
    static camera_config_t buildCameraConfig(uint8_t resMode) {
        camera_config_t c{};
        c.pin_pwdn       = -1;
        c.pin_reset      = -1;
        c.pin_xclk       = -1; // CoreS3/StackChan GC0308 has onboard oscillator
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
        c.frame_size     = (resMode == 1) ? FRAMESIZE_QVGA : FRAMESIZE_QQVGA;
        c.jpeg_quality   = 12;
        c.fb_count       = 2;
        c.fb_location    = CAMERA_FB_IN_PSRAM;
        c.grab_mode      = CAMERA_GRAB_LATEST;
        c.sccb_i2c_port  = -1;
        return c;
    }

    void discardTxBuf() {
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
        if (_screenEnabled)     flags |= (1 << 2);
        if (_resMode == 1)      flags |= (1 << 3);
        if (_orientFlags & 1)   flags |= (1 << 4);
        if (_orientFlags & 2)   flags |= (1 << 5);
        uint16_t err16 = static_cast<uint16_t>(_lastInitErr & 0xFFFF);
        uint8_t pkt[kHeaderBytes] = {
            kMagic0, kMagic1, _txFrameId,
            0, 0, // totalLen = 0 -> status heartbeat
            flags,
            static_cast<uint8_t>(err16 & 0xFF),
            static_cast<uint8_t>((err16 >> 8) & 0xFF),
            _quality
        };
        ble.write(pkt, sizeof(pkt));
    }

    void drawStatusBanner(const char* msg, uint16_t color) {
        if (!_disp) return;
        _disp->fillScreen(0x0000);
        _disp->setTextDatum(lgfx::middle_center);
        _disp->setTextColor(color, 0x0000);
        _disp->setTextSize(2);
        _disp->drawString(msg, 160, 120);
    }

    void drawStandbyScreen(bool bleConn) {
        if (!_disp) return;
        _disp->fillScreen(0x0841); // Deep slate
        _disp->drawRoundRect(16, 18, 288, 204, 12, 0x2965);
        _disp->setTextDatum(lgfx::middle_center);

        _disp->setTextSize(2);
        _disp->setTextColor(0x5DFF, 0x0841);
        _disp->drawString("SECURITY CAM", 160, 56);

        _disp->setTextSize(2);
        if (_camEnabled && _lastInitErr != ESP_OK) {
            char errBuf[32];
            snprintf(errBuf, sizeof(errBuf), "CAM ERR 0x%X", static_cast<unsigned>(_lastInitErr & 0xFFFF));
            _disp->setTextColor(0xF8A4, 0x0841);
            _disp->drawString(errBuf, 160, 108);
        } else {
            _disp->setTextColor(0xAD55, 0x0841);
            _disp->drawString("CAMERA OFF", 160, 108);
        }

        _disp->setTextSize(1);
        char info[48];
        snprintf(info, sizeof(info), "LEDs: %s   BLE: %s",
                 _ledsEnabled ? "ON" : "OFF",
                 bleConn ? "LINKED" : "WAIT");
        _disp->setTextColor(0x9CF3, 0x0841);
        _disp->drawString(info, 160, 152);

        _disp->setTextColor(0x6B4D, 0x0841);
        _disp->drawString("Manual pan/tilt only · Control via BLE", 160, 188);
    }

    void renderLocalViewfinder(const camera_fb_t* fb, bool bleConn) {
        if (!_disp || !fb || !fb->buf) return;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(fb->buf);

        if (fb->width == 320 && fb->height == 240) {
            _disp->pushImage(0, 0, 320, 240, reinterpret_cast<const lgfx::swap565_t*>(src));
        } else if (fb->width == 160 && fb->height == 120) {
            // Fast 2x upscale to full 320x240 display using a tiny stack line buffer
            uint16_t line[320];
            _disp->startWrite();
            _disp->setAddrWindow(0, 0, 320, 240);
            for (int y = 0; y < 120; ++y) {
                const uint16_t* row = src + y * 160;
                for (int x = 0; x < 160; ++x) {
                    uint16_t px = row[x];
                    line[x * 2]     = px;
                    line[x * 2 + 1] = px;
                }
                _disp->writePixels(reinterpret_cast<const lgfx::swap565_t*>(line), 320);
                _disp->writePixels(reinterpret_cast<const lgfx::swap565_t*>(line), 320);
            }
            _disp->endWrite();
        }

        // Crisp minimal HUD overlay in top corners
        _disp->fillRoundRect(6, 6, 98, 20, 5, 0x1082);
        _disp->fillCircle(16, 16, 4, 0xF800); // Red REC dot
        _disp->setTextDatum(lgfx::middle_left);
        _disp->setTextSize(1);
        _disp->setTextColor(0xFFFF, 0x1082);
        char badge[24];
        snprintf(badge, sizeof(badge), "CAM %.0ffps", _measuredFps);
        _disp->drawString(badge, 26, 16);

        _disp->fillRoundRect(240, 6, 74, 20, 5, 0x1082);
        _disp->setTextDatum(lgfx::middle_right);
        _disp->setTextColor(bleConn ? 0x37E6 : 0xAD55, 0x1082);
        _disp->drawString(bleConn ? "BLE LIVE" : "LOCAL", 308, 16);
    }

    lgfx::LovyanGFX* _disp = nullptr;
    bool      _active = false;
    bool      _camEnabled = true;
    bool      _ledsEnabled = false;  // Stealth: LEDs OFF by default in Security Cam mode
    bool      _screenEnabled = true; // Local viewfinder ON by default; user can toggle Stealth Dark
    uint8_t   _resMode = 0;          // 0=160x120 Fast, 1=320x240 Sharp
    uint8_t   _quality = 30;         // fmt2jpg 1..100 (higher = sharper)
    uint8_t   _orientFlags = 0;      // bit0=hmirror, bit1=vflip
    uint8_t   _ledR = 16, _ledG = 68, _ledB = 28;

    bool      _camRunning = false;
    bool      _hwDirty = false;
    bool      _otaPaused = false;
    bool      _standbyDirty = true;
    esp_err_t _lastInitErr = ESP_OK;

    uint8_t*  _txJpgBuf = nullptr;
    size_t    _txJpgLen = 0;
    size_t    _txOffset = 0;
    uint8_t   _txFrameId = 0;
    uint32_t  _lastChunkMs = 0;
    uint32_t  _lastCaptureMs = 0;
    uint32_t  _lastStatusMs = 0;
    uint32_t  _lastStandbyDrawMs = 0;
    uint32_t  _fpsCount = 0;
    uint32_t  _fpsWindowMs = 0;
    float     _measuredFps = 0.0f;
};
