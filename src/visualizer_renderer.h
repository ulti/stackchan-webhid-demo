#pragma once
#include <M5GFX.h>
#include <cmath>
#include <cstdint>
#include "audio_fft.h"

// High-speed 60 Hz Visualizer Renderer using compact dirty-rectangle sub-sprites
// so total SPI push stays under ~14 ms at stock 40 MHz SPI.
class StackChanVisualizer {
public:
    static constexpr int kImuX = 8,   kImuY = 48,  kImuW = 136, kImuH = 136;
    static constexpr int kSpecX = 156, kSpecY = 64, kSpecW = 156, kSpecH = 120;
    static constexpr int kTrailLen = 14;

    void begin(LGFX_Device& display) {
        _display = &display;
        _imuSpr.setPsram(true);
        _imuSpr.setColorDepth(16);
        _imuSpr.createSprite(kImuW, kImuH);
        _specSpr.setPsram(true);
        _specSpr.setColorDepth(16);
        _specSpr.createSprite(kSpecW, kSpecH);
        _hudSpr.setPsram(true);
        _hudSpr.setColorDepth(16);
        _hudSpr.createSprite(320, 26);
        _footSpr.setPsram(true);
        _footSpr.setColorDepth(16);
        _footSpr.createSprite(304, 24);
    }

    // Draws static chrome once when entering Mode 1 (60 Hz Visualizer)
    void enterVisualizerMode() {
        if (!_display) return;
        uint16_t bg = _display->color565(8, 12, 22);
        uint16_t border = _display->color565(34, 52, 82);
        _display->fillScreen(bg);

        // Card frames
        _display->drawRoundRect(kImuX - 2, kImuY - 2, kImuW + 4, kImuH + 4, 6, border);
        _display->drawRoundRect(kSpecX - 2, kSpecY - 2, kSpecW + 4, kSpecH + 4, 6, border);

        // Static section labels
        _display->setTextSize(1);
        _display->setTextColor(_display->color565(140, 165, 200));
        _display->setCursor(kImuX, kImuY - 14);
        _display->print("3D ACCEL (");
        _display->setTextColor(_display->color565(255, 80, 90));
        _display->print("X");
        _display->setTextColor(_display->color565(80, 240, 120));
        _display->print("Y");
        _display->setTextColor(_display->color565(80, 160, 255));
        _display->print("Z");
        _display->setTextColor(_display->color565(140, 165, 200));
        _display->print(")");

        _display->setCursor(kSpecX, kSpecY - 14);
        _display->print("60Hz MIC FFT");

        _trailCount = 0;
        _trailHead = 0;
        _lastHudMs = 0;
        _lastFootMs = 0;
        _lastSpecMic = -1;
    }

    // Called at 60 Hz in Visualizer Mode
    void drawVisualizerFrame(float ax, float ay, float az,
                             const AudioSpectrum256& spec,
                             float fps, bool bleConnected, bool usbMounted,
                             bool micActive, bool bleAudioStreaming,
                             uint16_t micPeak, uint32_t micFrames,
                             uint32_t nowMs) {
        if (!_display) return;

        // Record 3D tip in trail ring
        _trailX[_trailHead] = ax;
        _trailY[_trailHead] = ay;
        _trailZ[_trailHead] = az;
        _trailHead = (_trailHead + 1) % kTrailLen;
        if (_trailCount < kTrailLen) _trailCount++;

        renderImu3D(ax, ay, az, nowMs);
        renderSpectrum(spec);

        // Push the two 60 Hz sub-sprites inside a single SPI transaction
        _display->startWrite();
        _imuSpr.pushSprite(_display, kImuX, kImuY);
        _specSpr.pushSprite(_display, kSpecX, kSpecY);

        // Refresh top FPS/HUD bar + live spectrum source/peak label at 4 Hz (minimal SPI cost)
        if (nowMs - _lastHudMs >= 250) {
            _lastHudMs = nowMs;
            renderHud(fps, bleConnected, usbMounted, "VIZ");
            _hudSpr.pushSprite(_display, 0, 0);

            _display->fillRect(kSpecX, kSpecY - 16, kSpecW, 12, _display->color565(8, 12, 22));
            _display->setTextSize(1);
            _display->setCursor(kSpecX, kSpecY - 14);
            if (micActive) {
                _display->setTextColor(bleAudioStreaming ? _display->color565(90, 210, 255) : _display->color565(80, 240, 175));
                if (micFrames > 0) {
                    _display->printf(bleAudioStreaming ? "MIC->BLE pk:%u" : "MIC FFT pk:%u", static_cast<unsigned>(micPeak));
                } else {
                    _display->print("MIC FFT (wait...)");
                }
            } else if (micPeak == 0xFFFF) {
                _display->setTextColor(_display->color565(255, 80, 90));
                _display->print("MIC BEGIN FAIL");
            } else {
                _display->setTextColor(_display->color565(255, 130, 210));
                _display->print("USB SPK FFT");
            }
        }

        // Refresh numeric XYZ readout at 10 Hz
        if (nowMs - _lastFootMs >= 100) {
            _lastFootMs = nowMs;
            renderFooter(ax, ay, az);
            _footSpr.pushSprite(_display, 8, 204);
        }
        _display->endWrite();
    }

    // Draws compact 3D XYZ gizmo + bottom spectrum directly onto an existing 320x240 avatar canvas (Combo Mode)
    void drawComboOverlay(LGFX_Sprite& canvas, float ax, float ay, float az,
                          const AudioSpectrum256& spec, float fps) {
        // Mini 3D Accel widget in top-right (58x58)
        int cx = 286, cy = 48;
        canvas.fillRoundRect(256, 18, 60, 60, 8, canvas.color565(10, 15, 28));
        canvas.drawRoundRect(256, 18, 60, 60, 8, canvas.color565(40, 60, 95));
        drawAccelAxes(canvas, cx, cy, 18.0f, ax, ay, az, 0.55f, 0.35f, false);

        // Live FPS tiny label in top-center
        canvas.setTextSize(1);
        canvas.setTextColor(canvas.color565(110, 210, 255));
        canvas.setCursor(138, 10);
        canvas.printf("%2.0f FPS", fps);

        // Compact 20-band spectrum bar across bottom (y=194..234)
        const float* bars = spec.bars();
        const float* peaks = spec.peaks();
        const int baseX = 10, baseY = 234, maxH = 38, barW = 12, gap = 3;
        for (size_t i = 0; i < AudioSpectrum256::kBands; ++i) {
            int x = baseX + static_cast<int>(i) * (barW + gap);
            int h = static_cast<int>(bars[i] * maxH);
            if (h > 0) {
                uint16_t col = bandColor(canvas, i, bars[i]);
                canvas.fillRect(x, baseY - h, barW, h, col);
            }
            int py = baseY - static_cast<int>(peaks[i] * maxH);
            if (peaks[i] > 0.03f) {
                canvas.fillRect(x, py - 2, barW, 2, TFT_WHITE);
            }
        }
    }

private:
    LGFX_Device* _display = nullptr;
    LGFX_Sprite _imuSpr;
    LGFX_Sprite _specSpr;
    LGFX_Sprite _hudSpr;
    LGFX_Sprite _footSpr;

    float _trailX[kTrailLen] = {};
    float _trailY[kTrailLen] = {};
    float _trailZ[kTrailLen] = {};
    int _trailHead = 0;
    int _trailCount = 0;
    uint32_t _lastHudMs = 0;
    uint32_t _lastFootMs = 0;
    int _lastSpecMic = -1;

    struct Pt2 { int x, y; float z; };

    static Pt2 project3D(float x, float y, float z, int cx, int cy, float scale, float yawRad, float pitchRad) {
        // Rotate around Y (yaw), then around X (pitch)
        float cyaw = cosf(yawRad), syaw = sinf(yawRad);
        float cp = cosf(pitchRad), sp = sinf(pitchRad);

        float x1 = x * cyaw + z * syaw;
        float z1 = -x * syaw + z * cyaw;
        float y2 = y * cp - z1 * sp;
        float z2 = y * sp + z1 * cp;

        // Gentle perspective projection
        float persp = 3.8f / (3.8f + z2 * 0.45f);
        return {
            cx + static_cast<int>(x1 * scale * persp),
            cy - static_cast<int>(y2 * scale * persp),
            z2
        };
    }

    void drawAccelAxes(LGFX_Sprite& spr, int cx, int cy, float scale,
                       float ax, float ay, float az, float yawRad, float pitchRad, bool withCubeAndTrail) {
        // Clamp visual vector to ±1.6g so big shakes stay inside viewport
        auto clampG = [](float v) { return v > 1.6f ? 1.6f : (v < -1.6f ? -1.6f : v); };
        float vx = clampG(ax);
        float vy = clampG(ay);
        float vz = clampG(az);

        // Optional subtle 3D reference wireframe cube (±1.0 g)
        if (withCubeAndTrail) {
            uint16_t gridCol = spr.color565(28, 42, 68);
            static const int8_t corners[8][3] = {
                {-1,-1,-1},{1,-1,-1},{1,1,-1},{-1,1,-1},
                {-1,-1, 1},{1,-1, 1},{1,1, 1},{-1,1, 1}
            };
            static const uint8_t edges[12][2] = {
                {0,1},{1,2},{2,3},{3,0},
                {4,5},{5,6},{6,7},{7,4},
                {0,4},{1,5},{2,6},{3,7}
            };
            Pt2 c2[8];
            for (int i = 0; i < 8; ++i) {
                c2[i] = project3D(corners[i][0], corners[i][1], corners[i][2], cx, cy, scale, yawRad, pitchRad);
            }
            for (int e = 0; e < 12; ++e) {
                spr.drawLine(c2[edges[e][0]].x, c2[edges[e][0]].y, c2[edges[e][1]].x, c2[edges[e][1]].y, gridCol);
            }

            // Faint reference unit axes
            Pt2 o = project3D(0, 0, 0, cx, cy, scale, yawRad, pitchRad);
            Pt2 rx = project3D(1.0f, 0, 0, cx, cy, scale, yawRad, pitchRad);
            Pt2 ry = project3D(0, 1.0f, 0, cx, cy, scale, yawRad, pitchRad);
            Pt2 rz = project3D(0, 0, 1.0f, cx, cy, scale, yawRad, pitchRad);
            spr.drawLine(o.x, o.y, rx.x, rx.y, spr.color565(65, 22, 26));
            spr.drawLine(o.x, o.y, ry.x, ry.y, spr.color565(20, 65, 32));
            spr.drawLine(o.x, o.y, rz.x, rz.y, spr.color565(22, 42, 80));

            // Fading 3D point trail of resultant acceleration tip
            for (int i = 0; i < _trailCount; ++i) {
                int idx = (_trailHead - _trailCount + i + kTrailLen) % kTrailLen;
                float age = static_cast<float>(i + 1) / static_cast<float>(_trailCount);
                Pt2 tp = project3D(clampG(_trailX[idx]), clampG(_trailY[idx]), clampG(_trailZ[idx]),
                                   cx, cy, scale, yawRad, pitchRad);
                uint8_t br = static_cast<uint8_t>(45 + age * 195);
                spr.fillCircle(tp.x, tp.y, (i == _trailCount - 1) ? 3 : 1, spr.color565(br, br, 255));
            }
        }

        Pt2 orig = project3D(0, 0, 0, cx, cy, scale, yawRad, pitchRad);
        Pt2 px   = project3D(vx, 0, 0, cx, cy, scale, yawRad, pitchRad);
        Pt2 py   = project3D(0, vy, 0, cx, cy, scale, yawRad, pitchRad);
        Pt2 pz   = project3D(0, 0, vz, cx, cy, scale, yawRad, pitchRad);
        Pt2 psum = project3D(vx, vy, vz, cx, cy, scale, yawRad, pitchRad);

        uint16_t colX = spr.color565(255, 65, 80);   // Red = X
        uint16_t colY = spr.color565(60, 240, 115);  // Green = Y
        uint16_t colZ = spr.color565(75, 155, 255);  // Blue = Z

        // Draw X (Red), Y (Green), Z (Blue) component vectors + endpoint dots
        spr.drawWideLine(orig.x, orig.y, px.x, px.y, withCubeAndTrail ? 3 : 2, colX);
        spr.fillCircle(px.x, px.y, withCubeAndTrail ? 4 : 2, colX);

        spr.drawWideLine(orig.x, orig.y, py.x, py.y, withCubeAndTrail ? 3 : 2, colY);
        spr.fillCircle(py.x, py.y, withCubeAndTrail ? 4 : 2, colY);

        spr.drawWideLine(orig.x, orig.y, pz.x, pz.y, withCubeAndTrail ? 3 : 2, colZ);
        spr.fillCircle(pz.x, pz.y, withCubeAndTrail ? 4 : 2, colZ);

        // Resultant 3D vector (bright white line + tip dot)
        spr.drawLine(orig.x, orig.y, psum.x, psum.y, TFT_WHITE);
        spr.fillCircle(psum.x, psum.y, withCubeAndTrail ? 4 : 2, TFT_WHITE);

        // Origin dot
        spr.fillCircle(orig.x, orig.y, 2, TFT_LIGHTGREY);
    }

    void renderImu3D(float ax, float ay, float az, uint32_t nowMs) {
        _imuSpr.fillSprite(_imuSpr.color565(10, 15, 28));
        // Gentle slow camera orbit so 3D depth is always unmistakable
        float yawRad = 0.62f + 0.25f * sinf(nowMs * 0.0007f);
        float pitchRad = 0.42f;
        drawAccelAxes(_imuSpr, kImuW / 2, kImuH / 2, 38.0f, ax, ay, az, yawRad, pitchRad, true);
    }

    static uint16_t bandColor(LGFX_Sprite& spr, size_t idx, float val) {
        // Smooth cyan -> violet -> hot pink across frequency + intensity boost
        float t = static_cast<float>(idx) / static_cast<float>(AudioSpectrum256::kBands - 1);
        uint8_t r = static_cast<uint8_t>(40 + t * 215);
        uint8_t g = static_cast<uint8_t>(220 * (1.0f - t * 0.68f) + val * 30);
        uint8_t b = static_cast<uint8_t>(255 - t * 65);
        return spr.color565(r, g, b);
    }

    void renderSpectrum(const AudioSpectrum256& spec) {
        _specSpr.fillSprite(_specSpr.color565(10, 15, 28));
        // Subtle horizontal dB gridlines
        uint16_t grid = _specSpr.color565(22, 32, 54);
        for (int y = 24; y < kSpecH; y += 24) {
            _specSpr.drawFastHLine(0, y, kSpecW, grid);
        }

        const float* bars = spec.bars();
        const float* peaks = spec.peaks();
        const int barW = 6;
        const int step = 7; // 20 * 7 = 140 px inside 156 px
        const int x0 = (kSpecW - AudioSpectrum256::kBands * step) / 2;
        const int maxH = kSpecH - 8;

        for (size_t i = 0; i < AudioSpectrum256::kBands; ++i) {
            int x = x0 + static_cast<int>(i) * step;
            int h = static_cast<int>(bars[i] * maxH);
            if (h > 0) {
                uint16_t col = bandColor(_specSpr, i, bars[i]);
                _specSpr.fillRect(x, kSpecH - 2 - h, barW, h, col);
            }
            if (peaks[i] > 0.02f) {
                int py = kSpecH - 2 - static_cast<int>(peaks[i] * maxH);
                _specSpr.fillRect(x, py - 2, barW, 2, TFT_WHITE);
            }
        }
    }

    void renderHud(float fps, bool bleConnected, bool usbMounted, const char* label) {
        _hudSpr.fillSprite(_hudSpr.color565(8, 12, 22));
        bool anyConn = bleConnected || usbMounted;
        uint16_t col = bleConnected ? _hudSpr.color565(90, 210, 255)
                     : (usbMounted ? _hudSpr.color565(60, 230, 140)
                                   : _hudSpr.color565(130, 145, 170));
        _hudSpr.fillCircle(12, 13, 5, col);
        _hudSpr.setTextSize(1);
        _hudSpr.setTextColor(col);
        _hudSpr.setCursor(22, 9);
        _hudSpr.print(bleConnected ? "BLE OK" : (usbMounted ? "USB OK" : "IDLE"));
        (void)anyConn;

        _hudSpr.setTextColor(_hudSpr.color565(76, 201, 240));
        _hudSpr.setCursor(116, 9);
        _hudSpr.print(label);
        _hudSpr.print(" (tap top)");

        _hudSpr.setTextColor(_hudSpr.color565(120, 255, 170));
        _hudSpr.setCursor(264, 9);
        _hudSpr.printf("%4.1f fps", fps);
    }

    void renderFooter(float ax, float ay, float az) {
        _footSpr.fillSprite(_footSpr.color565(8, 12, 22));
        _footSpr.setTextSize(2);
        _footSpr.setCursor(0, 4);
        _footSpr.setTextColor(_footSpr.color565(255, 75, 90));
        _footSpr.printf("X%+.2f ", ax);
        _footSpr.setTextColor(_footSpr.color565(65, 240, 120));
        _footSpr.printf("Y%+.2f ", ay);
        _footSpr.setTextColor(_footSpr.color565(80, 165, 255));
        _footSpr.printf("Z%+.2f", az);
    }
};
