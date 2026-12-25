#pragma once
#include <M5GFX.h>
#include <cmath>
#include <cstdint>

// 55-60 Hz Christmas Eve Tree Renderer with LUFS-reactive fairy-light twinkling
// and automatic Beat-Chase Color Cycling (Red -> Green -> Yellow -> Blue -> Red).
// Uses a compact centered 200x214 PSRAM sprite so SPI pushes stay ~16.5 ms (55-60 fps).
class XmasTreeRenderer {
public:
    static constexpr int kTreeX = 60, kTreeY = 24, kTreeW = 200, kTreeH = 214;
    static constexpr int kNumLights = 28;
    static constexpr int kNumSnow   = 22;

    // Classic 4-color Christmas light palette: Red -> Green -> Yellow -> Blue
    struct Rgb { uint8_t r, g, b; };
    static constexpr Rgb kPalette[4] = {
        {255,  38,  52}, // 0: Warm Red
        { 30, 238,  88}, // 1: Emerald Green
        {255, 212,  36}, // 2: Warm Gold / Yellow
        { 46, 168, 255}, // 3: Icicle Blue
    };

    void begin(LGFX_Device& display) {
        _display = &display;
        _treeSpr.setPsram(true);
        _treeSpr.setColorDepth(16);
        _treeSpr.createSprite(kTreeW, kTreeH);

        _hudSpr.setPsram(true);
        _hudSpr.setColorDepth(16);
        _hudSpr.createSprite(320, 24);

        _lufsSpr.setPsram(true);
        _lufsSpr.setColorDepth(16);
        _lufsSpr.createSprite(54, 196);

        _beatSpr.setPsram(true);
        _beatSpr.setColorDepth(16);
        _beatSpr.createSprite(54, 196);

        // Initialize snow particles with deterministic spread
        uint32_t seed = 0xC0DE2026u;
        for (int i = 0; i < kNumSnow; ++i) {
            seed = seed * 1664525u + 1013904223u;
            _snowX[i] = static_cast<float>(seed % kTreeW);
            seed = seed * 1664525u + 1013904223u;
            _snowY[i] = static_cast<float>(seed % kTreeH);
            seed = seed * 1664525u + 1013904223u;
            _snowSpd[i] = 0.25f + static_cast<float>(seed % 100) * 0.0055f;
            _snowPhase[i] = static_cast<float>(i) * 0.7f;
        }
    }

    void enterXmasMode() {
        if (!_display) return;
        uint16_t sky = _display->color565(6, 11, 26);
        _display->fillScreen(sky);
        // Subtle distant stars in side margins
        uint16_t dimStar = _display->color565(90, 115, 165);
        _display->drawPixel(14, 38, dimStar);
        _display->drawPixel(42, 62, dimStar);
        _display->drawPixel(278, 44, dimStar);
        _display->drawPixel(304, 72, dimStar);
        _lastHudMs = 0;
        _lastSideMs = 0;
    }

    // Called whenever a beat pulse arrives from Beat This! Live Zero
    void onBeat(bool isDownbeat, uint8_t beatInBar, uint8_t beatsPerBar, uint32_t nowMs) {
        _lastBeatMs = nowMs;
        _beatFlash = isDownbeat ? 1.0f : 0.85f;
        _starPulse = isDownbeat ? 1.0f : 0.65f;

        // Classic 4-color Christmas light sequence: Red -> Green -> Yellow -> Blue -> Red
        if (beatsPerBar == 4) {
            _activeColor = beatInBar & 3;
        } else if (isDownbeat && !_beatChaseActive) {
            _activeColor = 0; // Start on Red when entering chase
        } else {
            _activeColor = (_activeColor + 1) & 3;
        }
        _beatChaseActive = true;
    }

    bool beatChaseActive(uint32_t nowMs) const {
        return _beatChaseActive && (nowMs - _lastBeatMs < 4000u);
    }

    uint8_t activeColorIndex() const { return _activeColor; }

    Rgb currentBeatRgb() const { return kPalette[_activeColor & 3]; }

    void drawFrame(float lufsDb, float lufsEnergy, float fps,
                   bool bleConnected, bool usbMounted, bool bleAudioStreaming,
                   uint32_t nowMs) {
        if (!_display) return;

        // Auto-return to LUFS twinkle mode 4 seconds after beats stop
        if (_beatChaseActive && (nowMs - _lastBeatMs >= 4000u)) {
            _beatChaseActive = false;
        }

        // Advance twinkle clock faster when sound is louder (LUFS energy 0..1)
        uint32_t dtMs = (_lastFrameMs == 0) ? 16 : (nowMs - _lastFrameMs);
        if (dtMs > 80) dtMs = 80;
        _lastFrameMs = nowMs;
        float dtSec = dtMs * 0.001f;

        // Twinkle speed scales smoothly from calm (1.4 rad/s) to sparkling (11.5 rad/s)
        _twinklePhase += dtSec * (1.4f + lufsEnergy * 10.1f);
        if (_twinklePhase > 6283.18f) _twinklePhase -= 6283.18f;

        _beatFlash *= 0.88f;
        _starPulse *= 0.90f;

        renderTreeSprite(lufsEnergy, dtSec, nowMs);

        _display->startWrite();
        _treeSpr.pushSprite(_display, kTreeX, kTreeY);

        // Side widgets (LUFS meter + Beat color chase card) at ~15 Hz
        if (nowMs - _lastSideMs >= 66) {
            _lastSideMs = nowMs;
            renderLufsMeter(lufsDb, lufsEnergy);
            renderBeatPanel(nowMs, bleAudioStreaming);
            _lufsSpr.pushSprite(_display, 3, 36);
            _beatSpr.pushSprite(_display, 263, 36);
        }

        // Top HUD bar at 4 Hz
        if (nowMs - _lastHudMs >= 250) {
            _lastHudMs = nowMs;
            renderHud(fps, bleConnected, usbMounted);
            _hudSpr.pushSprite(_display, 0, 0);
        }
        _display->endWrite();
    }

private:
    LGFX_Device* _display = nullptr;
    LGFX_Sprite _treeSpr;
    LGFX_Sprite _hudSpr;
    LGFX_Sprite _lufsSpr;
    LGFX_Sprite _beatSpr;

    float _snowX[kNumSnow] = {};
    float _snowY[kNumSnow] = {};
    float _snowSpd[kNumSnow] = {};
    float _snowPhase[kNumSnow] = {};

    float _twinklePhase = 0.0f;
    float _beatFlash = 0.0f;
    float _starPulse = 0.0f;
    uint32_t _lastFrameMs = 0;
    uint32_t _lastHudMs = 0;
    uint32_t _lastSideMs = 0;
    uint32_t _lastBeatMs = 0;
    uint8_t  _activeColor = 0;
    bool     _beatChaseActive = false;

    struct Bulb { int16_t x, y; uint8_t colorIdx; uint8_t phaseOff; };
    // 28 handcrafted fairy light positions across the 4 pine tiers (centered at x=100)
    static constexpr Bulb kBulbs[kNumLights] = {
        // Tier 1 (top)
        { 93,  54, 0,  1}, {107,  58, 1,  9}, { 86,  67, 2, 17}, {100,  69, 3, 25}, {114,  68, 0,  5},
        // Tier 2
        { 76,  84, 1, 13}, { 91,  88, 2, 21}, {108,  86, 3,  3}, {124,  85, 0, 11},
        { 70, 100, 2, 19}, { 85, 103, 3, 27}, {101, 101, 0,  7}, {117, 104, 1, 15}, {131, 100, 2, 23},
        // Tier 3
        { 60, 119, 3,  2}, { 77, 123, 0, 10}, { 95, 121, 1, 18}, {113, 124, 2, 26}, {132, 120, 3,  6},
        { 52, 137, 0, 14}, { 72, 140, 1, 22}, { 92, 138, 2,  4}, {111, 141, 3, 12}, {131, 139, 0, 20}, {148, 136, 1, 28},
        // Tier 4 (bottom skirt)
        { 46, 160, 2,  8}, { 82, 163, 3, 16}, {122, 162, 0, 24},
    };

    static inline uint16_t rgbScaled(LGFX_Sprite& spr, Rgb c, float br) {
        if (br < 0.0f) br = 0.0f;
        if (br > 1.0f) br = 1.0f;
        return spr.color565(
            static_cast<uint8_t>(c.r * br),
            static_cast<uint8_t>(c.g * br),
            static_cast<uint8_t>(c.b * br));
    }

    void drawStar(LGFX_Sprite& spr, int cx, int cy, float outerR, float innerR, float glow) {
        // Radiating golden halo rays when loud or on beat
        if (glow > 0.15f) {
            int rayR = static_cast<int>(outerR + 4 + glow * 10);
            uint16_t rayCol = spr.color565(
                static_cast<uint8_t>(110 + glow * 145),
                static_cast<uint8_t>(85 + glow * 130),
                static_cast<uint8_t>(20 + glow * 50));
            for (int a = 0; a < 8; ++a) {
                float ang = a * (3.14159265f / 4.0f) + _twinklePhase * 0.08f;
                int x2 = cx + static_cast<int>(cosf(ang) * rayR);
                int y2 = cy + static_cast<int>(sinf(ang) * rayR);
                spr.drawLine(cx, cy, x2, y2, rayCol);
            }
            spr.drawCircle(cx, cy, static_cast<int>(outerR + 2 + glow * 4),
                           spr.color565(90 + static_cast<uint8_t>(glow * 120),
                                        70 + static_cast<uint8_t>(glow * 90), 15));
        }

        // 5-point filled star via 10 triangles from center
        int px[10], py[10];
        for (int i = 0; i < 10; ++i) {
            float ang = -1.5707963f + i * (3.14159265f / 5.0f);
            float r = (i & 1) ? innerR : outerR;
            px[i] = cx + static_cast<int>(cosf(ang) * r);
            py[i] = cy + static_cast<int>(sinf(ang) * r);
        }
        uint16_t gold = spr.color565(255, static_cast<uint8_t>(205 + glow * 48), static_cast<uint8_t>(50 + glow * 130));
        for (int i = 0; i < 10; ++i) {
            int j = (i + 1) % 10;
            spr.fillTriangle(cx, cy, px[i], py[i], px[j], py[j], gold);
        }
        spr.fillCircle(cx, cy, 3, TFT_WHITE);
    }

    void renderTreeSprite(float lufsEnergy, float dtSec, uint32_t nowMs) {
        auto& s = _treeSpr;
        uint16_t sky = s.color565(6, 11, 26);
        s.fillSprite(sky);

        // Snowy ground hill
        s.fillEllipse(100, 212, 112, 22, s.color565(205, 222, 245));
        s.fillEllipse(100, 216, 108, 18, s.color565(232, 242, 255));

        // Falling background snow (behind tree)
        uint16_t snowDim = s.color565(135, 165, 210);
        for (int i = 0; i < kNumSnow / 2; ++i) {
            _snowY[i] += _snowSpd[i] * (32.0f * dtSec) * (1.0f + lufsEnergy * 0.6f);
            if (_snowY[i] >= kTreeH - 16) {
                _snowY[i] = 2.0f;
                _snowX[i] = static_cast<float>((static_cast<int>(_snowX[i]) * 37 + 53) % kTreeW);
            }
            int sx = static_cast<int>(_snowX[i] + sinf(nowMs * 0.0015f + _snowPhase[i]) * 5.0f);
            int sy = static_cast<int>(_snowY[i]);
            if (sx >= 0 && sx < kTreeW && sy >= 0 && sy < kTreeH) {
                s.fillCircle(sx, sy, 1, snowDim);
            }
        }

        // Wooden trunk
        s.fillRect(88, 174, 24, 24, s.color565(105, 62, 34));
        s.fillRect(96, 174, 8, 24, s.color565(128, 78, 44));

        // 4 Layered evergreen pine boughs (bottom -> top)
        struct Tier { int topY, botY, halfW; };
        static constexpr Tier kTiers[4] = {
            {122, 178, 80},
            { 90, 146, 66},
            { 60, 112, 50},
            { 30,  78, 34},
        };
        uint16_t pineDark  = s.color565(10, 66, 36);
        uint16_t pineMid   = s.color565(18, 98, 52);
        uint16_t pineLight = s.color565(34, 128, 68);
        uint16_t frost     = s.color565(195, 224, 245);

        for (int t = 0; t < 4; ++t) {
            int ty = kTiers[t].topY;
            int by = kTiers[t].botY;
            int hw = kTiers[t].halfW;
            // Base deep pine triangle
            s.fillTriangle(100, ty, 100 - hw, by, 100 + hw, by, pineDark);
            // Mid spruce inner highlight
            s.fillTriangle(100, ty + 4, 100 - (hw * 7) / 9, by - 2, 100 + (hw * 5) / 9, by - 2, pineMid);
            // Left moonlit bough sheen
            s.fillTriangle(100, ty + 5, 100 - (hw * 3) / 5, by - 6, 100 - 4, by - 6, pineLight);
            // Subtle snow frosting along lower outer tips
            s.drawLine(100 - hw, by, 100 - hw + 10, by - 2, frost);
            s.drawLine(100 + hw, by, 100 + hw - 10, by - 2, frost);
        }

        // Draped warm golden garlands
        uint16_t garland = s.color565(190, 152, 52);
        s.drawLine(74, 70, 122, 62, garland);
        s.drawLine(62, 102, 134, 92, garland);
        s.drawLine(46, 134, 148, 122, garland);
        s.drawLine(34, 166, 160, 152, garland);

        // Wrapped Christmas presents under the tree
        // Left red gift with gold ribbon
        s.fillRect(46, 184, 26, 18, s.color565(205, 34, 48));
        s.fillRect(57, 184, 4, 18, s.color565(255, 212, 60));
        s.fillRect(46, 191, 26, 3, s.color565(255, 212, 60));
        // Right blue gift with silver ribbon
        s.fillRect(126, 182, 28, 20, s.color565(36, 122, 220));
        s.fillRect(138, 182, 4, 20, s.color565(235, 242, 255));
        s.fillRect(126, 190, 28, 3, s.color565(235, 242, 255));
        // Small front green gift with red ribbon
        s.fillRect(104, 189, 18, 14, s.color565(28, 170, 78));
        s.fillRect(111, 189, 4, 14, s.color565(255, 58, 70));

        // 28 Christmas Fairy Lights (LUFS Twinkle Mode vs Beat-Chase Color Cycle Mode!)
        bool chasing = beatChaseActive(nowMs);
        for (int i = 0; i < kNumLights; ++i) {
            const Bulb& b = kBulbs[i];
            const Rgb& col = kPalette[b.colorIdx];

            // Individual organic twinkle wave (faster + deeper sparkle with more LUFS!)
            float wave = 0.5f + 0.5f * sinf(_twinklePhase + static_cast<float>(b.phaseOff) * 0.43f);
            // Secondary fast shimmer harmonic driven by loudness
            float spark = 0.5f + 0.5f * sinf(_twinklePhase * 2.35f + static_cast<float>(i) * 1.17f);
            float twinkle = (1.0f - lufsEnergy * 0.55f) * (0.45f + 0.55f * wave) +
                            (lufsEnergy * 0.55f) * (spark * spark);

            float br = 0.0f;
            float halo = 0.0f;
            if (chasing) {
                if (b.colorIdx == _activeColor) {
                    // Active beat color blazes brightly + sparkles with LUFS loudness!
                    br = 0.65f + 0.35f * (0.5f * _beatFlash + 0.5f * twinkle);
                    halo = 0.45f + 0.55f * (_beatFlash * 0.6f + lufsEnergy * 0.4f);
                } else {
                    // Inactive colors dim to a warm cozy ember glow
                    br = 0.14f + 0.08f * wave;
                    halo = 0.0f;
                }
            } else {
                // Sound-reactive LUFS Twinkle Mode: all 4 colors twinkle more as sound increases!
                br = 0.28f + 0.42f * wave + lufsEnergy * 0.30f * spark;
                if (br > 1.0f) br = 1.0f;
                halo = (wave > 0.55f ? (wave - 0.55f) : 0.0f) * (0.35f + lufsEnergy * 1.35f);
                if (halo > 1.0f) halo = 1.0f;
            }

            // Soft outer halo glow
            if (halo > 0.12f) {
                int hr = 4 + static_cast<int>(halo * 4.5f);
                s.drawCircle(b.x, b.y, hr, rgbScaled(s, col, halo * 0.45f));
                if (halo > 0.55f) {
                    // Tiny crisp twinkle cross-sparkle on bright peaks!
                    int arm = 4 + static_cast<int>(halo * 4.0f);
                    uint16_t spCol = rgbScaled(s, col, halo * 0.75f);
                    s.drawFastHLine(b.x - arm, b.y, arm * 2 + 1, spCol);
                    s.drawFastVLine(b.x, b.y - arm, arm * 2 + 1, spCol);
                }
            }

            // Bulb body + white hot filament core
            s.fillCircle(b.x, b.y, 3, rgbScaled(s, col, br));
            if (br > 0.68f) {
                s.fillCircle(b.x, b.y, 1, TFT_WHITE);
            }
        }

        // Glowing Golden Star Topper
        float starGlow = lufsEnergy * 0.75f + _starPulse * 0.55f;
        if (starGlow > 1.0f) starGlow = 1.0f;
        drawStar(s, 100, 20, 12.0f, 5.2f, starGlow);

        // Foreground snowflakes drifting in front of tree
        uint16_t snowBright = s.color565(225, 240, 255);
        for (int i = kNumSnow / 2; i < kNumSnow; ++i) {
            _snowY[i] += _snowSpd[i] * (44.0f * dtSec) * (1.0f + lufsEnergy * 0.7f);
            if (_snowY[i] >= kTreeH - 10) {
                _snowY[i] = 2.0f;
                _snowX[i] = static_cast<float>((static_cast<int>(_snowX[i]) * 53 + 29) % kTreeW);
            }
            int sx = static_cast<int>(_snowX[i] + sinf(nowMs * 0.0021f + _snowPhase[i]) * 7.0f);
            int sy = static_cast<int>(_snowY[i]);
            if (sx >= 1 && sx < kTreeW - 1 && sy >= 1 && sy < kTreeH - 1) {
                s.fillCircle(sx, sy, (i & 1) ? 1 : 2, snowBright);
            }
        }
    }

    void renderLufsMeter(float lufsDb, float energy) {
        auto& s = _lufsSpr;
        uint16_t bg = s.color565(6, 11, 26);
        s.fillSprite(bg);
        s.setTextSize(1);
        s.setTextColor(s.color565(135, 175, 225));
        s.setCursor(10, 2);
        s.print("LUFS");

        // Vertical rounded bar frame
        int bx = 17, by = 16, bw = 18, bh = 148;
        s.drawRoundRect(bx, by, bw, bh, 4, s.color565(42, 64, 100));
        int fillH = static_cast<int>(energy * (bh - 4));
        if (fillH > 0) {
            for (int y = 0; y < fillH; y += 2) {
                float frac = static_cast<float>(y) / static_cast<float>(bh - 4);
                uint16_t c = (frac < 0.55f) ? s.color565(40, 225, 130)
                           : (frac < 0.82f) ? s.color565(255, 210, 45)
                                            : s.color565(255, 65, 80);
                s.fillRect(bx + 2, by + bh - 2 - y - 2, bw - 4, 2, c);
            }
        }
        s.setTextColor(TFT_WHITE);
        s.setCursor(4, 170);
        s.printf("%5.1f", lufsDb);
        s.setTextColor(s.color565(115, 145, 185));
        s.setCursor(10, 182);
        s.print("LUFS");
    }

    void renderBeatPanel(uint32_t nowMs, bool bleAudioStreaming) {
        auto& s = _beatSpr;
        uint16_t bg = s.color565(6, 11, 26);
        s.fillSprite(bg);
        bool chasing = beatChaseActive(nowMs);

        s.setTextSize(1);
        s.setTextColor(chasing ? s.color565(255, 220, 90) : s.color565(135, 195, 240));
        s.setCursor(8, 2);
        s.print(chasing ? "CHASE!" : "TWINKLE");

        // 4 vertical Christmas light color indicator bulbs (R -> G -> Y -> B)
        static const char* kNames[4] = {"RED", "GRN", "YEL", "BLU"};
        for (int i = 0; i < 4; ++i) {
            int cy = 36 + i * 36;
            bool lit = !chasing || (i == _activeColor);
            float br = lit ? (chasing ? 1.0f : 0.72f) : 0.16f;
            if (lit && chasing) {
                s.drawCircle(27, cy, 11, rgbScaled(s, kPalette[i], 0.55f));
            }
            s.fillCircle(27, cy, 7, rgbScaled(s, kPalette[i], br));
            if (lit) s.fillCircle(27, cy, 2, TFT_WHITE);
            s.setTextColor(lit ? TFT_WHITE : s.color565(70, 85, 110));
            s.setCursor(18, cy + 12);
            s.print(kNames[i]);
        }

        s.setTextColor(bleAudioStreaming ? s.color565(90, 210, 255) : s.color565(100, 130, 165));
        s.setCursor(6, 180);
        s.print(bleAudioStreaming ? "BLE MIC" : "XMAS!");
    }

    void renderHud(float fps, bool bleConnected, bool usbMounted) {
        auto& s = _hudSpr;
        s.fillSprite(s.color565(6, 11, 26));
        uint16_t col = bleConnected ? s.color565(90, 210, 255)
                     : (usbMounted  ? s.color565(60, 230, 140)
                                    : s.color565(130, 145, 170));
        s.fillCircle(12, 12, 4, col);
        s.setTextSize(1);
        s.setTextColor(col);
        s.setCursor(22, 8);
        s.print(bleConnected ? "BLE OK" : (usbMounted ? "USB OK" : "IDLE"));

        s.setTextColor(s.color565(255, 220, 95));
        s.setCursor(102, 8);
        s.print("XMAS TREE (tap top)");

        s.setTextColor(s.color565(120, 255, 170));
        s.setCursor(264, 8);
        s.printf("%4.1f fps", fps);
    }
};
