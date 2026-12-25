#pragma once
#include <M5GFX.h>
#include <cmath>
#include <cstdint>

// 55-60 Hz Snowglobe Christmas Eve Tree Renderer:
// - ITU-R BS.1770 LUFS-reactive twinkling fairy lights + automatic Beat-Chase (R -> G -> Y -> B)
// - Full snowglobe physics: sudden acceleration after stillness triggers a swirling flurry burst
//   (22 -> 96 flakes), and turning/tilting StackChan's head moves the snow with true 2D momentum!
class XmasTreeRenderer {
public:
    static constexpr int kTreeX = 60, kTreeY = 24, kTreeW = 200, kTreeH = 214;
    static constexpr int kNumLights    = 28;
    static constexpr int kBaseSnow     = 22;
    static constexpr int kMaxSnow      = 96;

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

        _fpsSpr.setPsram(true);
        _fpsSpr.setColorDepth(16);
        _fpsSpr.createSprite(56, 14);

        // Initialize snow particle pool
        _rng = 0xC0DE2026u;
        for (int i = 0; i < kMaxSnow; ++i) {
            initFlake(i, i < kBaseSnow, true);
        }
    }

    void enterXmasMode() {
        if (!_display) return;
        uint16_t sky = _display->color565(6, 11, 26);
        _display->fillScreen(sky);
        // Full-width snowy ground hill matching the centered tree sprite seamlessly
        _display->fillEllipse(160, 236, 185, 24, _display->color565(205, 222, 245));
        _display->fillEllipse(160, 240, 180, 20, _display->color565(232, 242, 255));
        // Subtle distant stars across the open winter night sky
        uint16_t dimStar  = _display->color565(95, 120, 175);
        uint16_t paleStar = _display->color565(170, 195, 240);
        static const int16_t kStars[][3] = {
            {14, 28, 1}, {44, 52, 0}, {26, 86, 0}, {48, 124, 1}, {18, 152, 0}, {38, 178, 0},
            {276, 38, 1}, {302, 64, 0}, {284, 98, 0}, {306, 134, 1}, {274, 162, 0}, {296, 184, 0},
        };
        for (const auto& st : kStars) {
            if (st[2]) _display->fillCircle(st[0], st[1], 1, paleStar);
            else       _display->drawPixel(st[0], st[1], dimStar);
        }
        _lastHudMs = 0;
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

        uint32_t dtMs = (_lastFrameMs == 0) ? 16 : (nowMs - _lastFrameMs);
        if (dtMs > 80) dtMs = 80;
        _lastFrameMs = nowMs;
        float dtSec = dtMs * 0.001f;

        // Twinkle speed scales smoothly with LUFS loudness
        _twinklePhase += dtSec * (1.4f + lufsEnergy * 10.1f);
        if (_twinklePhase > 6283.18f) _twinklePhase -= 6283.18f;

        _beatFlash *= 0.88f;
        _starPulse *= 0.90f;

        updateSnowPhysics(ax, ay, az, gx, gy, lufsEnergy, dtSec, nowMs);
        renderTreeSprite(lufsEnergy, nowMs);

        _display->startWrite();
        _treeSpr.pushSprite(_display, kTreeX, kTreeY);

        // Minimal top-right FPS readout only (4 Hz)
        if (nowMs - _lastHudMs >= 250) {
            _lastHudMs = nowMs;
            renderFpsOnly(fps);
            _fpsSpr.pushSprite(_display, 262, 6);
        }
        _display->endWrite();
    }

private:
    LGFX_Device* _display = nullptr;
    LGFX_Sprite _treeSpr;
    LGFX_Sprite _fpsSpr;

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
    float _stillness = 1.0f;     // Builds up while robot is still (0..1)
    float _blizzard  = 0.0f;     // Burst intensity after sudden accel (0..1), decays smoothly
    float _windX     = 0.0f;     // Smoothed momentum velocity (px/s) from head pan/accel
    float _windY     = 0.0f;     // Smoothed momentum velocity (px/s) from head tilt/accel
    float _prevGx    = 0.0f;
    float _prevGy    = 0.0f;

    float _twinklePhase = 0.0f;
    float _beatFlash = 0.0f;
    float _starPulse = 0.0f;
    float _starGlow = 0.0f;
    uint32_t _lastFrameMs = 0;
    uint32_t _lastHudMs = 0;
    uint32_t _lastBeatMs = 0;
    uint8_t  _activeColor = 0;
    bool     _beatChaseActive = false;

    struct Bulb { int16_t x, y; uint8_t colorIdx; uint8_t phaseOff; };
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
        f.x = rand01() * static_cast<float>(kTreeW);
        f.y = randomY ? (rand01() * static_cast<float>(kTreeH - 14)) : (1.0f + rand01() * 14.0f);
        f.vx = 0.0f;
        f.baseFall = 11.0f + rand01() * 20.0f; // px/s gentle natural snow fall
        f.vy = f.baseFall;
        f.mass = 0.72f + rand01() * 0.73f;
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

        // Build stillness while calm; sudden acceleration after being still triggers a snow flurry!
        if (linMag < 0.075f && gyroMag < 16.0f) {
            _stillness += dtSec * 1.15f;
            if (_stillness > 1.0f) _stillness = 1.0f;
        } else {
            // Sudden acceleration jolt! Stronger burst the longer it was still
            if (linMag > 0.22f) {
                float jolt = (linMag - 0.16f) * 1.45f;
                if (jolt > 1.0f) jolt = 1.0f;
                float burstBoost = jolt * (0.30f + 0.85f * _stillness);
                _blizzard += burstBoost;
                if (_blizzard > 1.0f) _blizzard = 1.0f;

                // Kick active flakes with immediate upward/sideways snowglobe swirl!
                if (_stillness > 0.35f) {
                    for (int i = 0; i < kMaxSnow; ++i) {
                        if (!_flakes[i].active) continue;
                        _flakes[i].vx += (-linX * 95.0f + (rand01() - 0.5f) * 75.0f) * _flakes[i].mass;
                        _flakes[i].vy += (-55.0f - rand01() * 65.0f) * burstBoost;
                    }
                }
                _stillness *= 0.20f; // Consume stillness so burst fires cleanly on sudden motion
            } else if (gyroMag > 85.0f && _stillness > 0.45f) {
                // Quick brisk head snap after being still also shakes loose extra snow!
                _blizzard = fminf(1.0f, _blizzard + 0.35f * _stillness);
                _stillness *= 0.40f;
            } else {
                _stillness = fmaxf(0.0f, _stillness - dtSec * 0.4f);
            }
        }

        // Smoothly decay snowglobe flurry back to calm snow over ~8-10 seconds
        _blizzard *= expf(-0.14f * dtSec);
        if (_blizzard < 0.01f) _blizzard = 0.0f;

        // Target active flake count: 22 calm -> up to 96 in full blizzard
        int targetActive = kBaseSnow + static_cast<int>(_blizzard * static_cast<float>(kMaxSnow - kBaseSnow));
        int currentActive = 0;
        for (int i = 0; i < kMaxSnow; ++i) {
            if (_flakes[i].active) currentActive++;
        }
        // Spawn new flakes from the top (or scattered slightly when shaken hard)
        int toSpawn = targetActive - currentActive;
        if (toSpawn > 0) {
            int maxPerFrame = 4; // Smooth organic pour-in instead of single-frame pop
            for (int i = kBaseSnow; i < kMaxSnow && toSpawn > 0 && maxPerFrame > 0; ++i) {
                if (!_flakes[i].active) {
                    initFlake(i, true, false);
                    _flakes[i].vy = _flakes[i].baseFall * (1.2f + _blizzard * 1.4f);
                    _flakes[i].vx = _windX * 0.6f + (rand01() - 0.5f) * 35.0f;
                    toSpawn--;
                    maxPerFrame--;
                }
            }
        }

        // Head turn/tilt momentum:
        // - Turning head right (+gy) -> snow lags left (-vx)
        // - Turning head left  (-gy) -> snow lags right (+vx)
        // - Tilting head up    (-gx) -> snow lags down (+vy, screen +y is down)
        // - Tilting head down  (+gx) -> snow lags up (-vy, flakes float upward!)
        // Combine gyro angular velocity + angular acceleration + linear accel for silky inertial feel
        float dGx = (gx - _prevGx);
        float dGy = (gy - _prevGy);
        _prevGx = gx;
        _prevGy = gy;

        float impulseX = (-gy * 1.85f) - (dGy * 1.1f) - (linX * 150.0f);
        float impulseY = (-gx * 1.65f) - (dGx * 0.9f) + (linY * 140.0f);

        // Clamp extreme spikes so snow always remains readable and graceful
        if (impulseX >  260.0f) impulseX =  260.0f;
        if (impulseX < -260.0f) impulseX = -260.0f;
        if (impulseY >  240.0f) impulseY =  240.0f;
        if (impulseY < -240.0f) impulseY = -240.0f;

        // Momentum reservoir: responds fast to head motion, coasts smoothly with fluid drag!
        float blend = 1.0f - expf(-9.0f * dtSec);
        _windX += (impulseX - _windX) * blend;
        _windY += (impulseY - _windY) * blend;

        // Air drag decays individual flake velocities gracefully toward terminal velocity + wind
        float dragX = expf(-2.1f * dtSec);
        float dragY = expf(-2.4f * dtSec);

        for (int i = 0; i < kMaxSnow; ++i) {
            auto& f = _flakes[i];
            if (!f.active) continue;

            // Push each flake with parallax-weighted head momentum
            float targetVx = _windX * f.mass + sinf(nowMs * 0.0018f + f.phase) * (8.0f + _blizzard * 18.0f);
            float targetVy = f.baseFall * (1.0f + lufsEnergy * 0.45f + _blizzard * 0.85f) + _windY * f.mass;

            f.vx = targetVx + (f.vx - targetVx) * dragX;
            f.vy = targetVy + (f.vy - targetVy) * dragY;

            f.x += f.vx * dtSec;
            f.y += f.vy * dtSec;

            // Wrap horizontally so head-pan momentum streams snow continuously across the scene
            if (f.x < -2.0f) f.x += static_cast<float>(kTreeW + 4);
            else if (f.x >= static_cast<float>(kTreeW + 2)) f.x -= static_cast<float>(kTreeW + 4);

            // Bottom/top wrap or settle out extra blizzard flakes cleanly
            float floorY = static_cast<float>(f.fg ? (kTreeH - 8) : (kTreeH - 14));
            if (f.y >= floorY) {
                if (i >= kBaseSnow && currentActive > targetActive) {
                    f.active = false;
                    currentActive--;
                } else {
                    f.y = 1.0f;
                    f.x = rand01() * static_cast<float>(kTreeW);
                }
            } else if (f.y < -4.0f) {
                // Floated off the top during a sharp downward head nod -> wrap softly from bottom/top
                f.y = floorY - 2.0f;
                f.x = rand01() * static_cast<float>(kTreeW);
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

    void renderTreeSprite(float lufsEnergy, uint32_t nowMs) {
        auto& s = _treeSpr;
        uint16_t sky = s.color565(6, 11, 26);
        s.fillSprite(sky);

        // Snowy ground hill (aligned with full-screen hillside: screen y=236 -> sprite y=212)
        s.fillEllipse(100, 212, 185, 24, s.color565(205, 222, 245));
        s.fillEllipse(100, 216, 180, 20, s.color565(232, 242, 255));

        // Background snowflakes (behind tree)
        uint16_t snowDim = s.color565(135, 165, 210);
        for (int i = 0; i < kMaxSnow; ++i) {
            const auto& f = _flakes[i];
            if (!f.active || f.fg) continue;
            int sx = static_cast<int>(f.x);
            int sy = static_cast<int>(f.y);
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
            s.fillTriangle(100, ty, 100 - hw, by, 100 + hw, by, pineDark);
            s.fillTriangle(100, ty + 4, 100 - (hw * 7) / 9, by - 2, 100 + (hw * 5) / 9, by - 2, pineMid);
            s.fillTriangle(100, ty + 5, 100 - (hw * 3) / 5, by - 6, 100 - 4, by - 6, pineLight);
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
        s.fillRect(46, 184, 26, 18, s.color565(205, 34, 48));
        s.fillRect(57, 184, 4, 18, s.color565(255, 212, 60));
        s.fillRect(46, 191, 26, 3, s.color565(255, 212, 60));

        s.fillRect(126, 182, 28, 20, s.color565(36, 122, 220));
        s.fillRect(138, 182, 4, 20, s.color565(235, 242, 255));
        s.fillRect(126, 190, 28, 3, s.color565(235, 242, 255));

        s.fillRect(104, 189, 18, 14, s.color565(28, 170, 78));
        s.fillRect(111, 189, 4, 14, s.color565(255, 58, 70));

        // 28 Christmas Fairy Lights
        bool chasing = beatChaseActive(nowMs);
        for (int i = 0; i < kNumLights; ++i) {
            const Bulb& b = kBulbs[i];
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
                s.drawCircle(b.x, b.y, hr, rgbScaled(s, col, halo * 0.45f));
                if (halo > 0.55f) {
                    int arm = 4 + static_cast<int>(halo * 4.0f);
                    uint16_t spCol = rgbScaled(s, col, halo * 0.75f);
                    s.drawFastHLine(b.x - arm, b.y, arm * 2 + 1, spCol);
                    s.drawFastVLine(b.x, b.y - arm, arm * 2 + 1, spCol);
                }
            }

            s.fillCircle(b.x, b.y, 3, rgbScaled(s, col, br));
            if (br > 0.68f) {
                s.fillCircle(b.x, b.y, 1, TFT_WHITE);
            }
        }

        // Glowing Golden Star Topper
        float targetStarGlow = lufsEnergy * 0.75f + _starPulse * 0.55f;
        if (targetStarGlow > 1.0f) targetStarGlow = 1.0f;
        _starGlow = (targetStarGlow > _starGlow)
            ? (_starGlow * 0.55f + targetStarGlow * 0.45f)
            : (_starGlow * 0.88f + targetStarGlow * 0.12f);
        drawStar(s, 100, 20, 12.0f, 5.2f, _starGlow);

        // Foreground snowflakes drifting in front of tree with momentum
        uint16_t snowBright = s.color565(225, 240, 255);
        for (int i = 0; i < kMaxSnow; ++i) {
            const auto& f = _flakes[i];
            if (!f.active || !f.fg) continue;
            int sx = static_cast<int>(f.x);
            int sy = static_cast<int>(f.y);
            if (sx >= 1 && sx < kTreeW - 1 && sy >= 1 && sy < kTreeH - 1) {
                s.fillCircle(sx, sy, f.radius, snowBright);
            }
        }
    }

    void renderFpsOnly(float fps) {
        auto& s = _fpsSpr;
        s.fillSprite(s.color565(6, 11, 26));
        s.setTextSize(1);
        s.setTextColor(s.color565(120, 255, 170));
        s.setCursor(2, 3);
        s.printf("%4.1f fps", fps);
    }
};
