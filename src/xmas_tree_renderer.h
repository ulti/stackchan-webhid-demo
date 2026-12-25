#pragma once
#include <M5GFX.h>
#include <cmath>
#include <cstdint>

// Full-screen 320x240 Snowglobe Christmas Eve Tree Renderer:
// - Seamless edge-to-edge snowfall across all 320x240 pixels (54 calm flakes -> 170 in a flurry!)
// - ITU-R BS.1770 LUFS-reactive twinkling fairy lights + automatic Beat-Chase (R -> G -> Y -> B)
// - Full snowglobe physics: sudden acceleration after stillness triggers a swirling flurry burst,
//   and turning/tilting StackChan's head moves all snow with true 2D parallax momentum!
class XmasTreeRenderer {
public:
    static constexpr int kW = 320, kH = 240;
    static constexpr int kOx = 60, kOy = 24; // Tree center offset inside 320x240 canvas (cx=160)
    static constexpr int kNumLights = 28;
    static constexpr int kBaseSnow  = 54;
    static constexpr int kMaxSnow   = 170;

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
        _spr.setPsram(true);
        _spr.setColorDepth(16);
        _spr.createSprite(kW, kH);

        _rng = 0xC0DE2026u;
        for (int i = 0; i < kMaxSnow; ++i) {
            initFlake(i, i < kBaseSnow, true);
        }
    }

    void enterXmasMode() {
        _imuPrimed = false;
    }

    // Called whenever a beat pulse arrives from Beat This! Live Zero
    void onBeat(bool isDownbeat, uint8_t beatInBar, uint8_t beatsPerBar, uint32_t nowMs) {
        _lastBeatMs = nowMs;
        _beatFlash = isDownbeat ? 1.0f : 0.85f;
        _starPulse = isDownbeat ? 1.0f : 0.65f;

        if (beatsPerBar == 4) {
            _activeColor = beatInBar & 3;
        } else if (isDownbeat && !_beatChaseActive) {
            _activeColor = 0;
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

    float starGlow() const { return _starGlow; }

    void drawFrame(float lufsDb, float lufsEnergy, float fps,
                   float ax, float ay, float az,
                   float gx, float gy, float gz,
                   uint32_t nowMs) {
        (void)lufsDb; (void)gz;
        if (!_display) return;

        if (_beatChaseActive && (nowMs - _lastBeatMs >= 4000u)) {
            _beatChaseActive = false;
        }

        uint32_t dtMs = (_lastFrameMs == 0) ? 30 : (nowMs - _lastFrameMs);
        if (dtMs > 80) dtMs = 80;
        _lastFrameMs = nowMs;
        float dtSec = dtMs * 0.001f;

        // Twinkle speed scales smoothly with LUFS loudness
        _twinklePhase += dtSec * (1.4f + lufsEnergy * 10.1f);
        if (_twinklePhase > 6283.18f) _twinklePhase -= 6283.18f;

        _beatFlash *= 0.84f;
        _starPulse *= 0.86f;

        updateSnowPhysics(ax, ay, az, gx, gy, lufsEnergy, dtSec, nowMs);
        renderFullScene(lufsEnergy, fps, nowMs);

        _spr.pushSprite(_display, 0, 0);
    }

private:
    LGFX_Device* _display = nullptr;
    LGFX_Sprite _spr;

    struct SnowFlake {
        float x, y;
        float vx, vy;
        float baseFall;
        float mass;      // 0.7..1.45 -> parallax & inertia variation
        float phase;
        uint8_t radius;  // 1 or 2 px
        bool fg;         // true = in front of tree, false = behind
        bool active;
    };
    SnowFlake _flakes[kMaxSnow] = {};
    uint32_t _rng = 0xC0DE2026u;

    // Motion / snowglobe state
    bool  _imuPrimed = false;
    float _gravX = 0.0f, _gravY = 1.0f, _gravZ = 0.0f;
    float _stillness = 1.0f;
    float _blizzard  = 0.0f;
    float _windX     = 0.0f;
    float _windY     = 0.0f;
    float _prevGx    = 0.0f;
    float _prevGy    = 0.0f;

    float _twinklePhase = 0.0f;
    float _beatFlash = 0.0f;
    float _starPulse = 0.0f;
    float _starGlow = 0.0f;
    uint32_t _lastFrameMs = 0;
    uint32_t _lastBeatMs = 0;
    uint8_t  _activeColor = 0;
    bool     _beatChaseActive = false;

    struct Bulb { int16_t x, y; uint8_t colorIdx; uint8_t phaseOff; };
    // Local coordinates relative to (kOx, kOy) -> tree centered at x=160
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

    inline uint32_t nextRand() {
        _rng = _rng * 1664525u + 1013904223u;
        return _rng;
    }

    inline float rand01() {
        return static_cast<float>(nextRand() & 0xFFFFu) * (1.0f / 65536.0f);
    }

    void initFlake(int idx, bool activeNow, bool randomY) {
        auto& f = _flakes[idx];
        f.x = rand01() * static_cast<float>(kW);
        f.y = randomY ? (rand01() * static_cast<float>(kH - 16)) : (1.0f + rand01() * 14.0f);
        f.vx = 0.0f;
        f.baseFall = 13.0f + rand01() * 24.0f;
        f.vy = f.baseFall;
        f.mass = 0.70f + rand01() * 0.78f;
        f.phase = rand01() * 6.28318f;
        f.fg = (idx & 1) != 0;
        f.radius = (f.fg && (idx % 3 == 0)) ? 2 : 1;
        f.active = activeNow;
    }

    void updateSnowPhysics(float ax, float ay, float az, float gx, float gy,
                           float lufsEnergy, float dtSec, uint32_t nowMs) {
        if (!_imuPrimed) {
            _gravX = ax; _gravY = ay; _gravZ = az;
            _prevGx = gx; _prevGy = gy;
            _imuPrimed = true;
        }

        // Low-pass filter gravity vector (~1.5 Hz) to isolate dynamic linear acceleration
        float lp = 1.0f - expf(-5.5f * dtSec);
        _gravX += (ax - _gravX) * lp;
        _gravY += (ay - _gravY) * lp;
        _gravZ += (az - _gravZ) * lp;

        float linX = ax - _gravX;
        float linY = ay - _gravY;
        float linZ = az - _gravZ;
        float linMag = sqrtf(linX * linX + linY * linY + linZ * linZ);
        float gyroMag = sqrtf(gx * gx + gy * gy);

        // Build stillness while calm; sudden acceleration after being still triggers a big snow flurry!
        if (linMag < 0.075f && gyroMag < 16.0f) {
            _stillness += dtSec * 1.15f;
            if (_stillness > 1.0f) _stillness = 1.0f;
        } else {
            if (linMag > 0.22f) {
                float jolt = (linMag - 0.16f) * 1.45f;
                if (jolt > 1.0f) jolt = 1.0f;
                float burstBoost = jolt * (0.30f + 0.85f * _stillness);
                _blizzard += burstBoost;
                if (_blizzard > 1.0f) _blizzard = 1.0f;

                if (_stillness > 0.35f) {
                    for (int i = 0; i < kMaxSnow; ++i) {
                        if (!_flakes[i].active) continue;
                        _flakes[i].vx += (-linX * 105.0f + (rand01() - 0.5f) * 85.0f) * _flakes[i].mass;
                        _flakes[i].vy += (-60.0f - rand01() * 70.0f) * burstBoost;
                    }
                }
                _stillness *= 0.20f;
            } else if (gyroMag > 85.0f && _stillness > 0.45f) {
                _blizzard = fminf(1.0f, _blizzard + 0.38f * _stillness);
                _stillness *= 0.40f;
            } else {
                _stillness = fmaxf(0.0f, _stillness - dtSec * 0.4f);
            }
        }

        // Smoothly decay snowglobe flurry back to calm snow over ~8-10 seconds
        _blizzard *= expf(-0.14f * dtSec);
        if (_blizzard < 0.01f) _blizzard = 0.0f;

        // Active flake count: 54 calm across full 320px -> up to 170 in full snowglobe blizzard
        int targetActive = kBaseSnow + static_cast<int>(_blizzard * static_cast<float>(kMaxSnow - kBaseSnow));
        int currentActive = 0;
        for (int i = 0; i < kMaxSnow; ++i) {
            if (_flakes[i].active) currentActive++;
        }
        int toSpawn = targetActive - currentActive;
        if (toSpawn > 0) {
            int maxPerFrame = 7;
            for (int i = kBaseSnow; i < kMaxSnow && toSpawn > 0 && maxPerFrame > 0; ++i) {
                if (!_flakes[i].active) {
                    initFlake(i, true, false);
                    _flakes[i].vy = _flakes[i].baseFall * (1.2f + _blizzard * 1.4f);
                    _flakes[i].vx = _windX * 0.6f + (rand01() - 0.5f) * 40.0f;
                    toSpawn--;
                    maxPerFrame--;
                }
            }
        }

        // Head turn/tilt momentum across full 320x240 sky
        float dGx = (gx - _prevGx);
        float dGy = (gy - _prevGy);
        _prevGx = gx;
        _prevGy = gy;

        float impulseX = (-gy * 2.0f) - (dGy * 1.15f) - (linX * 165.0f);
        float impulseY = (-gx * 1.75f) - (dGx * 0.95f) + (linY * 150.0f);

        if (impulseX >  280.0f) impulseX =  280.0f;
        if (impulseX < -280.0f) impulseX = -280.0f;
        if (impulseY >  250.0f) impulseY =  250.0f;
        if (impulseY < -250.0f) impulseY = -250.0f;

        float blend = 1.0f - expf(-9.0f * dtSec);
        _windX += (impulseX - _windX) * blend;
        _windY += (impulseY - _windY) * blend;

        float dragX = expf(-2.1f * dtSec);
        float dragY = expf(-2.4f * dtSec);

        for (int i = 0; i < kMaxSnow; ++i) {
            auto& f = _flakes[i];
            if (!f.active) continue;

            float targetVx = _windX * f.mass + sinf(nowMs * 0.0018f + f.phase) * (9.0f + _blizzard * 20.0f);
            float targetVy = f.baseFall * (1.0f + lufsEnergy * 0.45f + _blizzard * 0.85f) + _windY * f.mass;

            f.vx = targetVx + (f.vx - targetVx) * dragX;
            f.vy = targetVy + (f.vy - targetVy) * dragY;

            f.x += f.vx * dtSec;
            f.y += f.vy * dtSec;

            // Wrap seamlessly across full 320px width
            if (f.x < -2.0f) f.x += static_cast<float>(kW + 4);
            else if (f.x >= static_cast<float>(kW + 2)) f.x -= static_cast<float>(kW + 4);

            float floorY = static_cast<float>(f.fg ? (kH - 6) : (kH - 14));
            if (f.y >= floorY) {
                if (i >= kBaseSnow && currentActive > targetActive) {
                    f.active = false;
                    currentActive--;
                } else {
                    f.y = 1.0f;
                    f.x = rand01() * static_cast<float>(kW);
                }
            } else if (f.y < -4.0f) {
                f.y = floorY - 2.0f;
                f.x = rand01() * static_cast<float>(kW);
            }
        }
    }

    static inline uint16_t rgbScaled(LGFX_Sprite& spr, Rgb c, float br) {
        if (br < 0.0f) br = 0.0f;
        if (br > 1.0f) br = 1.0f;
        return spr.color565(
            static_cast<uint8_t>(c.r * br),
            static_cast<uint8_t>(c.g * br),
            static_cast<uint8_t>(c.b * br));
    }

    void drawStar(LGFX_Sprite& spr, int cx, int cy, float outerR, float innerR, float glow) {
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

    void renderFullScene(float lufsEnergy, float fps, uint32_t nowMs) {
        auto& s = _spr;
        uint16_t sky = s.color565(6, 11, 26);
        s.fillSprite(sky);

        // Subtle twinkling distant stars across the entire winter night sky
        static const int16_t kStars[][3] = {
            {16, 26, 0}, {48, 48, 2}, {26, 84, 5}, {58, 122, 8}, {18, 150, 11}, {42, 178, 14},
            {92, 34, 4}, {228, 30, 7},
            {272, 42, 1}, {302, 64, 6}, {282, 98, 9}, {306, 134, 12}, {270, 160, 3}, {296, 184, 15},
        };
        for (const auto& st : kStars) {
            float tw = 0.45f + 0.55f * sinf(nowMs * 0.0022f + st[2] * 0.9f);
            uint8_t br = static_cast<uint8_t>(65 + tw * 125);
            s.drawPixel(st[0], st[1], s.color565(br, static_cast<uint8_t>(br + 20), static_cast<uint8_t>(br + 55)));
        }

        // Full-width snowy ground hill
        s.fillEllipse(160, 236, 195, 24, s.color565(205, 222, 245));
        s.fillEllipse(160, 240, 190, 20, s.color565(232, 242, 255));

        // Background snowflakes across full 320px width (behind tree)
        uint16_t snowDim = s.color565(135, 165, 210);
        for (int i = 0; i < kMaxSnow; ++i) {
            const auto& f = _flakes[i];
            if (!f.active || f.fg) continue;
            int sx = static_cast<int>(f.x);
            int sy = static_cast<int>(f.y);
            if (sx >= 0 && sx < kW && sy >= 0 && sy < kH) {
                s.fillCircle(sx, sy, 1, snowDim);
            }
        }

        // Wooden trunk (centered at x = 160)
        s.fillRect(kOx + 88, kOy + 174, 24, 24, s.color565(105, 62, 34));
        s.fillRect(kOx + 96, kOy + 174, 8, 24, s.color565(128, 78, 44));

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

        const int cx = kOx + 100; // 160
        for (int t = 0; t < 4; ++t) {
            int ty = kOy + kTiers[t].topY;
            int by = kOy + kTiers[t].botY;
            int hw = kTiers[t].halfW;
            s.fillTriangle(cx, ty, cx - hw, by, cx + hw, by, pineDark);
            s.fillTriangle(cx, ty + 4, cx - (hw * 7) / 9, by - 2, cx + (hw * 5) / 9, by - 2, pineMid);
            s.fillTriangle(cx, ty + 5, cx - (hw * 3) / 5, by - 6, cx - 4, by - 6, pineLight);
            s.drawLine(cx - hw, by, cx - hw + 10, by - 2, frost);
            s.drawLine(cx + hw, by, cx + hw - 10, by - 2, frost);
        }

        // Draped warm golden garlands
        uint16_t garland = s.color565(190, 152, 52);
        s.drawLine(kOx + 74, kOy + 70,  kOx + 122, kOy + 62,  garland);
        s.drawLine(kOx + 62, kOy + 102, kOx + 134, kOy + 92,  garland);
        s.drawLine(kOx + 46, kOy + 134, kOx + 148, kOy + 122, garland);
        s.drawLine(kOx + 34, kOy + 166, kOx + 160, kOy + 152, garland);

        // Wrapped Christmas presents under the tree
        s.fillRect(kOx + 46, kOy + 184, 26, 18, s.color565(205, 34, 48));
        s.fillRect(kOx + 57, kOy + 184, 4, 18, s.color565(255, 212, 60));
        s.fillRect(kOx + 46, kOy + 191, 26, 3, s.color565(255, 212, 60));

        s.fillRect(kOx + 126, kOy + 182, 28, 20, s.color565(36, 122, 220));
        s.fillRect(kOx + 138, kOy + 182, 4, 20, s.color565(235, 242, 255));
        s.fillRect(kOx + 126, kOy + 190, 28, 3, s.color565(235, 242, 255));

        s.fillRect(kOx + 104, kOy + 189, 18, 14, s.color565(28, 170, 78));
        s.fillRect(kOx + 111, kOy + 189, 4, 14, s.color565(255, 58, 70));

        // 28 Christmas Fairy Lights
        bool chasing = beatChaseActive(nowMs);
        for (int i = 0; i < kNumLights; ++i) {
            const Bulb& b = kBulbs[i];
            int bx = kOx + b.x;
            int by = kOy + b.y;
            const Rgb& col = kPalette[b.colorIdx];

            float wave = 0.5f + 0.5f * sinf(_twinklePhase + static_cast<float>(b.phaseOff) * 0.43f);
            float spark = 0.5f + 0.5f * sinf(_twinklePhase * 2.35f + static_cast<float>(i) * 1.17f);
            float twinkle = (1.0f - lufsEnergy * 0.55f) * (0.45f + 0.55f * wave) +
                            (lufsEnergy * 0.55f) * (spark * spark);

            float br = 0.0f;
            float halo = 0.0f;
            if (chasing) {
                if (b.colorIdx == _activeColor) {
                    br = 0.65f + 0.35f * (0.5f * _beatFlash + 0.5f * twinkle);
                    halo = 0.45f + 0.55f * (_beatFlash * 0.6f + lufsEnergy * 0.4f);
                } else {
                    br = 0.14f + 0.08f * wave;
                    halo = 0.0f;
                }
            } else {
                br = 0.28f + 0.42f * wave + lufsEnergy * 0.30f * spark;
                if (br > 1.0f) br = 1.0f;
                halo = (wave > 0.55f ? (wave - 0.55f) : 0.0f) * (0.35f + lufsEnergy * 1.35f);
                if (halo > 1.0f) halo = 1.0f;
            }

            if (halo > 0.12f) {
                int hr = 4 + static_cast<int>(halo * 4.5f);
                s.drawCircle(bx, by, hr, rgbScaled(s, col, halo * 0.45f));
                if (halo > 0.55f) {
                    int arm = 4 + static_cast<int>(halo * 4.0f);
                    uint16_t spCol = rgbScaled(s, col, halo * 0.75f);
                    s.drawFastHLine(bx - arm, by, arm * 2 + 1, spCol);
                    s.drawFastVLine(bx, by - arm, arm * 2 + 1, spCol);
                }
            }

            s.fillCircle(bx, by, 3, rgbScaled(s, col, br));
            if (br > 0.68f) {
                s.fillCircle(bx, by, 1, TFT_WHITE);
            }
        }

        // Glowing Golden Star Topper
        float targetStarGlow = lufsEnergy * 0.75f + _starPulse * 0.55f;
        if (targetStarGlow > 1.0f) targetStarGlow = 1.0f;
        _starGlow = (targetStarGlow > _starGlow)
            ? (_starGlow * 0.55f + targetStarGlow * 0.45f)
            : (_starGlow * 0.88f + targetStarGlow * 0.12f);
        drawStar(s, cx, kOy + 20, 12.0f, 5.2f, _starGlow);

        // Foreground snowflakes drifting across full 320x240 screen with momentum
        uint16_t snowBright = s.color565(225, 240, 255);
        for (int i = 0; i < kMaxSnow; ++i) {
            const auto& f = _flakes[i];
            if (!f.active || !f.fg) continue;
            int sx = static_cast<int>(f.x);
            int sy = static_cast<int>(f.y);
            if (sx >= 1 && sx < kW - 1 && sy >= 1 && sy < kH - 1) {
                s.fillCircle(sx, sy, f.radius, snowBright);
            }
        }

        // Minimal top-right FPS readout only
        s.setTextSize(1);
        s.setTextColor(s.color565(120, 255, 170));
        s.setCursor(264, 8);
        s.printf("%4.1f fps", fps);
    }
};
