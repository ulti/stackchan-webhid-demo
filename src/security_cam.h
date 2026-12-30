#pragma once

#include <Arduino.h>
#include <M5StackChan.h>
#include <BLE.h>
#include <esp_camera.h>
#include <img_converters.h>
#include <cstdio>
#include <cstring>
#include <cmath>

extern "C" int SCCB_Deinit(void);

// ============================================================================
// Security Camera Mode Controller for M5Stack StackChan (CoreS3 GC0308 Sensor)
//
// - Captures RGB565 frames into PSRAM (160x120 Fast, 320x240 Sharp, or 640x480 Full VGA)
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
    static constexpr uint8_t kMetaMagic1 = 0x4D; // 'M' -> 13-byte photo metadata [V, M, fid, yaw(i16), pitch(i16), ax(i16), ay(i16), az(i16)]
    static constexpr size_t  kHeaderBytes = 9;
    static constexpr size_t  kMaxChunkBytes = 224; // 9 + 224 = 233 B (1 BLE 5.0 DLE-251 PDU)

    void begin(lgfx::LovyanGFX& disp) {
        _disp = &disp;
    }

    bool isActive() const     { return _active; }
    bool isCamRunning() const { return _camRunning; }
    bool ownsI2c() const      { return _camRunning && !_sccbReleased; }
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
            _triggerMode = false;
            _capturePending = false;
            _aeLocked = false;
            _sphereLockAeOnInit = false;
            _imuSteadySinceMs = 0;
            discardTxBuf();
        } else {
            _fpsCount = 0;
            _fpsWindowMs = millis();
            _measuredFps = 0.0f;
            _lastStatusMs = 0;
        }
    }

    void configure(bool camOn, bool ledsOn, bool screenOn, uint8_t resMode, uint8_t quality, uint8_t orientFlags) {
        uint8_t newRes = (resMode <= 2) ? resMode : 2;
        uint8_t newQ = (quality >= 10 && quality <= 95) ? quality : _quality;
        uint8_t newOri = orientFlags & 0x03;
        uint8_t newExp = (orientFlags >> 2) & 0x03; // 0=Indoor Bright, 1=Night Boost, 2=Normal

        bool changed = (camOn != _camEnabled) ||
                       (ledsOn != _ledsEnabled) ||
                       (screenOn != _screenEnabled) ||
                       (newRes != _resMode) ||
                       (newOri != _orientFlags) ||
                       (newExp != _expMode);
        _camEnabled = camOn;
        _ledsEnabled = ledsOn;
        _screenEnabled = screenOn;
        _resMode = newRes;
        _quality = newQ;
        _orientFlags = newOri;
        _expMode = newExp;
        _triggerMode = false;
        _capturePending = false;
        _aeLocked = false;
        if (changed) {
            _hwDirty = true;
            _standbyDirty = true;
        }
        _lastStatusMs = 0; // Push updated status immediately
    }

    // Photosphere triggered-capture control (captures full 640x480 high-Q JPEGs on demand with real servo angles + IMU stability gate!)
    void setSphereTriggerMode(bool enable, uint8_t quality, uint8_t expMode, bool lockAeOnInit = true) {
        if (!enable) {
            _triggerMode = false;
            _capturePending = false;
            _sphereLockAeOnInit = false;
            _imuSteadySinceMs = 0;
            if (_aeLocked && _camRunning && !_sccbReleased) {
                sensor_t* s = esp_camera_sensor_get();
                if (s) {
                    s->set_exposure_ctrl(s, 1);
                    s->set_gain_ctrl(s, 1);
                    s->set_whitebal(s, 1);
                }
            }
            _aeLocked = false;
            return;
        }
        uint8_t newQ = (quality >= 10 && quality <= 95) ? quality : 88;
        uint8_t newExp = expMode & 0x03;
        bool needReinit = !_camRunning || !_camEnabled || (_resMode != 2) || (_expMode != newExp) ||
                          (_aeLocked != lockAeOnInit) || !_sccbReleased;
        _camEnabled = true;
        _resMode = 2; // Full native 640x480 VGA
        _quality = newQ;
        _expMode = newExp;
        _orientFlags = 0; // Always unmirrored, right-side up for photosphere geometry
        _triggerMode = true;
        _sphereLockAeOnInit = lockAeOnInit;
        _capturePending = false;
        _imuSteadySinceMs = 0;
        discardTxBuf();
        if (needReinit) {
            _hwDirty = true;
            _standbyDirty = true;
        }
        _lastStatusMs = 0;
    }

    void notifyServoMoved(uint32_t now) {
        _lastServoMoveMs = now;
        _imuSteadySinceMs = 0;
    }

    void requestSphereShot(uint8_t quality, uint8_t aeLockAction, int16_t yawTenths, int16_t pitchTenths,
                           int16_t axMg, int16_t ayMg, int16_t azMg) {
        if (quality >= 10 && quality <= 95) _quality = quality;
        _triggerMode = true;
        _shotAeAction = aeLockAction;
        _shotYaw = yawTenths;
        _shotPitch = pitchTenths;
        _shotAx = axMg;
        _shotAy = ayMg;
        _shotAz = azMg;
        _captureReqMs = millis();
        _imuSteadySinceMs = 0;
        _imuPrevValid = false;
        _lastSettlePollMs = 0;
        _capturePending = true;
        if (!_camRunning) {
            _camEnabled = true;
            _resMode = 2;
            _hwDirty = true;
        }
    }

    bool isTriggerMode() const { return _triggerMode; }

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
            if (_sccbReleased) {
                M5.In_I2C.release();
                delay(5);
                _sccbReleased = false;
            }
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
            if (_sccbReleased) {
                M5.In_I2C.release();
                delay(5);
                _sccbReleased = false;
            }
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
                    applyGc0308ExposureTuning(s, _expMode);
                }
                // Warm up frames so GC0308 auto-exposure & AWB settle cleanly
                const int warmFrames = _triggerMode ? 6 : 2;
                for (int i = 0; i < warmFrames; ++i) {
                    camera_fb_t* f = esp_camera_fb_get();
                    if (f) esp_camera_fb_return(f);
                }
                // In Photosphere Trigger Mode: lock AE/AGC/AWB (if requested), then release SCCB I2C back to
                // M5.In_I2C so the BMI270 6-axis IMU runs concurrently with DVP DMA for zero-blur steadiness gating!
                if (_triggerMode) {
                    if (_sphereLockAeOnInit && s) {
                        s->set_exposure_ctrl(s, 0);
                        s->set_gain_ctrl(s, 0);
                        s->set_whitebal(s, 0);
                        _aeLocked = true;
                    } else {
                        _aeLocked = false;
                    }
                    SCCB_Deinit();
                    delay(5);
                    M5.In_I2C.begin();
                    delay(10);
                    _sccbReleased = true;
                } else {
                    _sccbReleased = false;
                }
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

        // 1. Pump in-flight BLE JPEG chunks (1 DLE PDU per ~3 ms -> ~74 KB/s without blocking servos!)
        if (_txJpgBuf) {
            if (!bleConn) {
                discardTxBuf();
            } else if (now - _lastChunkMs >= 3) {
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
        //    In Photosphere Trigger Mode, wait for servos to stop + post-move delay + BMI270 IMU steadiness!
        if (_txJpgBuf != nullptr) return;
        if (_triggerMode) {
            if (!_capturePending) return;

            const bool timedOut = (now - _captureReqMs) >= 2400;
            if (!timedOut) {
                // Poll servo & IMU stability at 50 Hz (20 ms) without blocking BLE or motion_task
                if (now - _lastSettlePollMs < 20) return;
                _lastSettlePollMs = now;

                // 1) Wait until both M5StackChan spring & physical SCSCL servos report stopped
                if (M5StackChan.Motion.isMoving()) {
                    _lastServoMoveMs = now;
                    _imuSteadySinceMs = 0;
                    _imuPrevValid = false;
                    return;
                }

                // 2) Enforce post-servo-movement settling delay (260 ms) for mechanical ringing to decay
                if ((now - _lastServoMoveMs) < 260) {
                    _imuSteadySinceMs = 0;
                    return;
                }

                // 3) Check live BMI270 accelerometer + gyroscope for rock-solid platform steadiness
                if (_sccbReleased) {
                    float ax = 0, ay = 0, az = 1.0f;
                    float gx = 0, gy = 0, gz = 0;
                    if (M5.Imu.getAccel(&ax, &ay, &az)) {
                        M5.Imu.getGyro(&gx, &gy, &gz);
                        _shotAx = static_cast<int16_t>(ax * 1000.0f);
                        _shotAy = static_cast<int16_t>(ay * 1000.0f);
                        _shotAz = static_cast<int16_t>(az * 1000.0f);

                        float accDelta = 0.0f;
                        if (_imuPrevValid) {
                            float dax = ax - _imuPrevAx;
                            float day = ay - _imuPrevAy;
                            float daz = az - _imuPrevAz;
                            accDelta = sqrtf(dax * dax + day * day + daz * daz);
                        }
                        _imuPrevAx = ax; _imuPrevAy = ay; _imuPrevAz = az;
                        _imuPrevValid = true;

                        float gravDev = fabsf(sqrtf(ax * ax + ay * ay + az * az) - 1.0f);
                        float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);

                        // Steady: accel jitter < 0.035g, gravity deviation < 0.06g, angular rate < 2.2 deg/s
                        const bool steadyNow = (accDelta < 0.035f) && (gravDev < 0.06f) && (gyroMag < 2.2f);
                        if (!steadyNow) {
                            _imuSteadySinceMs = 0;
                            return;
                        }
                        if (_imuSteadySinceMs == 0) {
                            _imuSteadySinceMs = now;
                            return;
                        }
                        // Require 200 ms of continuous IMU steadiness before firing the shutter!
                        if ((now - _imuSteadySinceMs) < 200) {
                            return;
                        }
                    }
                }
            }

            _capturePending = false;

            // Flush 3 buffered DMA frames so we ONLY keep a crisp frame exposed completely after settling!
            for (int i = 0; i < 3; ++i) {
                camera_fb_t* stale = esp_camera_fb_get();
                if (stale) esp_camera_fb_return(stale);
            }
            camera_fb_t* fb = esp_camera_fb_get();
            if (!fb) return;

            // Snapshot exact settled hardware servo angles at shutter instant!
            auto ang = M5StackChan.Motion.getCurrentAngles();
            _shotYaw = static_cast<int16_t>(ang.x);
            _shotPitch = static_cast<int16_t>(ang.y);

            if (_screenEnabled && _disp) {
                renderLocalViewfinder(fb);
                _disp->drawRect(0, 0, 320, 240, 0x07FF); // Crisp cyan shutter-confirm border
                _disp->drawRect(1, 1, 318, 238, 0x07FF);
            }

            if (bleConn) {
                uint8_t* jpgBuf = nullptr;
                size_t jpgLen = 0;
                uint8_t qTry = _quality;
                bool ok = frame2jpg(fb, qTry, &jpgBuf, &jpgLen);
                if (ok && jpgBuf && jpgLen > 65000) {
                    free(jpgBuf); jpgBuf = nullptr; jpgLen = 0;
                    qTry = (qTry > 78) ? 78 : ((qTry > 62) ? 62 : 48);
                    ok = frame2jpg(fb, qTry, &jpgBuf, &jpgLen);
                }
                if (ok && jpgBuf && jpgLen > 0 && jpgLen <= 65000) {
                    _txJpgBuf = jpgBuf;
                    _txJpgLen = jpgLen;
                    _txOffset = 0;
                    _txFrameId++;
                    _lastChunkMs = 0;
                    // Send 13-byte Photo Metadata packet ['V','M', frameId, yaw, pitch, ax, ay, az] right before JPEG chunks
                    uint8_t meta[13];
                    meta[0] = kMagic0;
                    meta[1] = kMetaMagic1;
                    meta[2] = _txFrameId;
                    meta[3] = static_cast<uint8_t>(_shotYaw & 0xFF);
                    meta[4] = static_cast<uint8_t>((_shotYaw >> 8) & 0xFF);
                    meta[5] = static_cast<uint8_t>(_shotPitch & 0xFF);
                    meta[6] = static_cast<uint8_t>((_shotPitch >> 8) & 0xFF);
                    meta[7] = static_cast<uint8_t>(_shotAx & 0xFF);
                    meta[8] = static_cast<uint8_t>((_shotAx >> 8) & 0xFF);
                    meta[9] = static_cast<uint8_t>(_shotAy & 0xFF);
                    meta[10] = static_cast<uint8_t>((_shotAy >> 8) & 0xFF);
                    meta[11] = static_cast<uint8_t>(_shotAz & 0xFF);
                    meta[12] = static_cast<uint8_t>((_shotAz >> 8) & 0xFF);
                    ble.write(meta, sizeof(meta));
                } else if (jpgBuf) {
                    free(jpgBuf);
                }
            }
            esp_camera_fb_return(fb);
            return;
        }

        uint32_t minGapMs = bleConn ? 10 : 75;
        if (now - _lastCaptureMs < minGapMs) return;
        _lastCaptureMs = now;

        camera_fb_t* fb = esp_camera_fb_get();
        if (!fb) return;

        // Render local viewfinder on StackChan's SPI display (zero I2C used!)
        if (_screenEnabled && _disp) {
            renderLocalViewfinder(fb);
        }

        // Software-encode JPEG & queue for chunked BLE streaming when connected
        // (Auto-fallback quality if a super-detailed 640x480 Q95 frame exceeds the 65 KB 16-bit packet limit)
        if (bleConn) {
            uint8_t* jpgBuf = nullptr;
            size_t jpgLen = 0;
            uint8_t qTry = _quality;
            bool ok = frame2jpg(fb, qTry, &jpgBuf, &jpgLen);
            if (ok && jpgBuf && jpgLen > 65000) {
                free(jpgBuf);
                jpgBuf = nullptr;
                jpgLen = 0;
                qTry = (qTry > 78) ? 78 : ((qTry > 60) ? 60 : 45);
                ok = frame2jpg(fb, qTry, &jpgBuf, &jpgLen);
            }
            if (ok && jpgBuf && jpgLen > 0 && jpgLen <= 65000) {
                _txJpgBuf = jpgBuf;
                _txJpgLen = jpgLen;
                _txOffset = 0;
                _txFrameId++;
                _lastChunkMs = 0; // Send first chunk immediately next tick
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
        c.frame_size     = (resMode == 2) ? FRAMESIZE_VGA
                         : (resMode == 1) ? FRAMESIZE_QVGA
                                          : FRAMESIZE_QQVGA;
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
        if (_resMode == 2)      flags |= (1 << 6);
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

    // Tune GC0308 auto-exposure target (0xD3), max exposure lines (0xE6..0xEB, 0xEC),
    // and digital/analog gain caps (0xEE/0xEF) so indoor scenes are bright instead of dim!
    static void applyGc0308ExposureTuning(sensor_t* s, uint8_t expMode) {
        if (!s || !s->set_reg) return;
        s->set_exposure_ctrl(s, 1);
        s->set_gain_ctrl(s, 1);
        s->set_whitebal(s, 1);
        s->set_reg(s, 0xFE, 0xFF, 0x00); // Select Page 0

        // Multiples of 120-line anti-flicker step (stock caps exp_level_3/4 at 0x01E0 = 480 lines!)
        uint8_t  targetY  = 0x70; // 112/255 (stock 0x48 = 72)
        uint16_t expLvl3  = 0x03C0; // 960 lines (2x light)
        uint16_t expLvl4  = 0x05A0; // 1440 lines (3x light)
        uint8_t  maxPostG = 0xD8; // stock 0xA0
        uint8_t  maxPreG  = 0x60; // stock 0x40

        if (expMode == 1) {
            // Night Boost: up to 4x exposure + high gain ceiling
            targetY  = 0x84; // 132/255
            expLvl3  = 0x05A0; // 1440 lines (3x)
            expLvl4  = 0x0780; // 1920 lines (4x)
            maxPostG = 0xF0;
            maxPreG  = 0x78;
        } else if (expMode == 2) {
            // Normal / Daylight-friendly
            targetY  = 0x58; // 88/255
            expLvl3  = 0x02D0; // 720 lines (1.5x)
            expLvl4  = 0x03C0; // 960 lines (2x)
            maxPostG = 0xC0;
            maxPreG  = 0x50;
        }

        s->set_reg(s, 0xD3, 0xFF, targetY);
        s->set_reg(s, 0xE6, 0xFF, 0x01); // exp_level_2 = 480 lines
        s->set_reg(s, 0xE7, 0xFF, 0xE0);
        s->set_reg(s, 0xE8, 0xFF, static_cast<uint8_t>((expLvl3 >> 8) & 0xFF));
        s->set_reg(s, 0xE9, 0xFF, static_cast<uint8_t>(expLvl3 & 0xFF));
        s->set_reg(s, 0xEA, 0xFF, static_cast<uint8_t>((expLvl4 >> 8) & 0xFF));
        s->set_reg(s, 0xEB, 0xFF, static_cast<uint8_t>(expLvl4 & 0xFF));
        s->set_reg(s, 0xEC, 0x30, 0x30); // Enable AEC stepping up to exp_level_4
        s->set_reg(s, 0xEE, 0xFF, maxPostG);
        s->set_reg(s, 0xEF, 0xFF, maxPreG);
    }

    void renderLocalViewfinder(const camera_fb_t* fb) {
        if (!_disp || !fb || !fb->buf) return;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(fb->buf);

        if (fb->width == 640 && fb->height == 480) {
            // Fast 2x2 downscale from full 640x480 VGA -> 320x240 display
            uint16_t line[320];
            _disp->startWrite();
            _disp->setAddrWindow(0, 0, 320, 240);
            for (int y = 0; y < 240; ++y) {
                const uint16_t* row = src + (y * 2) * 640;
                for (int x = 0; x < 320; ++x) {
                    line[x] = row[x * 2];
                }
                _disp->writePixels(reinterpret_cast<const lgfx::swap565_t*>(line), 320);
            }
            _disp->endWrite();
        } else if (fb->width == 320 && fb->height == 240) {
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
    }

    lgfx::LovyanGFX* _disp = nullptr;
    bool      _active = false;
    bool      _camEnabled = true;
    bool      _ledsEnabled = false;  // Stealth: LEDs OFF by default in Security Cam mode
    bool      _screenEnabled = true; // Local viewfinder ON by default; user can toggle Stealth Dark
    uint8_t   _resMode = 0;          // 0=160x120 Fast, 1=320x240 Sharp, 2=640x480 Full VGA
    uint8_t   _quality = 35;         // fmt2jpg 10..95 (higher = sharper)
    uint8_t   _orientFlags = 0;      // bit0=hmirror, bit1=vflip
    uint8_t   _expMode = 0;          // 0=Indoor Bright (default), 1=Night Boost, 2=Normal
    uint8_t   _ledR = 16, _ledG = 68, _ledB = 28;

    bool      _camRunning = false;
    bool      _sccbReleased = false;
    bool      _hwDirty = false;
    bool      _otaPaused = false;
    bool      _standbyDirty = true;
    bool      _triggerMode = false;
    bool      _sphereLockAeOnInit = true;
    bool      _capturePending = false;
    bool      _aeLocked = false;
    uint8_t   _shotAeAction = 0;
    int16_t   _shotYaw = 0;
    int16_t   _shotPitch = 0;
    int16_t   _shotAx = 0, _shotAy = 0, _shotAz = 0;
    uint32_t  _lastServoMoveMs = 0;
    uint32_t  _captureReqMs = 0;
    uint32_t  _imuSteadySinceMs = 0;
    uint32_t  _lastSettlePollMs = 0;
    bool      _imuPrevValid = false;
    float     _imuPrevAx = 0.0f, _imuPrevAy = 0.0f, _imuPrevAz = 1.0f;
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
