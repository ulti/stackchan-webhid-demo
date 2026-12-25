#pragma once
#include <M5GFX.h>
#include <cmath>
#include <cstring>
#include "hid_protocol.h"

class StackChanAvatar {
public:
    void begin(LGFX_Device& display) {
        _display = &display;
        _canvas.setPsram(true);
        _canvas.setColorDepth(16);
        _canvas.createSprite(320, 240);
    }

    struct State {
        sc_hid::Expression expr = sc_hid::EXPR_NEUTRAL;
        float mouthOpen = 0.0f;    // 0.0 .. 1.0
        float gazeX = 0.0f;        // -1.0 .. 1.0
        float gazeY = 0.0f;        // -1.0 .. 1.0
        float blinkOpen = 1.0f;    // 0.0 (closed) .. 1.0 (open)
        float breath = 0.0f;       // -1.0 .. 1.0
        uint8_t affection = 50;    // 0 .. 100
        bool hidConnected = false;
        bool usbBeginOk = false;
        bool hidDescReq = false;
        bool petMode = true;
        char speech[32] = {0};
        uint32_t nowMs = 0;
    };

    void draw(const State& s, bool pushNow = true) {
        if (!_display) return;

        // Background color subtly tints with mood
        uint16_t bg = TFT_BLACK;
        uint16_t fg = TFT_WHITE;
        uint16_t blushCol = _canvas.color565(255, 110, 150);

        if (s.expr == sc_hid::EXPR_LOVE) {
            bg = _canvas.color565(24, 6, 16);
        } else if (s.expr == sc_hid::EXPR_ANGRY) {
            bg = _canvas.color565(28, 6, 6);
        } else if (s.expr == sc_hid::EXPR_SLEEPY) {
            bg = _canvas.color565(6, 10, 24);
        } else if (s.expr == sc_hid::EXPR_DIZZY) {
            bg = _canvas.color565(12, 8, 28);
        }

        _canvas.fillSprite(bg);

        // Breathing & gaze offset
        int breathY = static_cast<int>(s.breath * 4.0f);
        int gx = static_cast<int>(s.gazeX * 14.0f);
        int gy = static_cast<int>(s.gazeY * 10.0f);

        int leftEyeX  = 96 + gx;
        int rightEyeX = 224 + gx;
        int eyeY      = 98 + gy + breathY;
        int mouthX    = 160 + gx / 3;
        int mouthY    = 156 + gy / 3 + breathY;

        // Blush cheeks for Happy & Love
        if (s.expr == sc_hid::EXPR_LOVE || s.expr == sc_hid::EXPR_HAPPY) {
            uint16_t c = (s.expr == sc_hid::EXPR_LOVE)
                             ? _canvas.color565(255, 95, 145)
                             : _canvas.color565(190, 70, 105);
            _canvas.fillEllipse(leftEyeX - 24, eyeY + 34, 18, 9, c);
            _canvas.fillEllipse(rightEyeX + 24, eyeY + 34, 18, 9, c);
        }

        // Draw eyes by expression
        drawEye(leftEyeX, eyeY, true, s, fg, bg, blushCol);
        drawEye(rightEyeX, eyeY, false, s, fg, bg, blushCol);

        // Draw mouth by expression
        drawMouth(mouthX, mouthY, s, fg, bg);

        // Subtle status bar at top
        drawTopHud(s);

        // Speech bubble at bottom if text is set
        if (s.speech[0] != '\0') {
            drawSpeechBubble(s.speech);
        }

        if (pushNow) {
            _canvas.pushSprite(_display, 0, 0);
        }
    }

    LGFX_Sprite& canvas() { return _canvas; }
    void push() { if (_display) _canvas.pushSprite(_display, 0, 0); }

private:
    LGFX_Device* _display = nullptr;
    LGFX_Sprite _canvas;

    void drawEye(int x, int y, bool isLeft, const State& s, uint16_t fg, uint16_t bg, uint16_t pink) {
        if (s.expr == sc_hid::EXPR_LOVE) {
            // Cute smiling arc + floating heart sparkle
            _canvas.fillCircle(x, y + 4, 18, fg);
            _canvas.fillCircle(x, y + 12, 18, bg);
            // Tiny heart next to eye
            int hx = isLeft ? (x - 30) : (x + 30);
            int hy = y - 16 + static_cast<int>(sinf(s.nowMs * 0.008f) * 3.0f);
            _canvas.fillCircle(hx - 4, hy, 5, pink);
            _canvas.fillCircle(hx + 4, hy, 5, pink);
            _canvas.fillTriangle(hx - 9, hy + 2, hx + 9, hy + 2, hx, hy + 12, pink);
            return;
        }

        if (s.expr == sc_hid::EXPR_HAPPY) {
            // Happy closed-arc eyes (^ ^)
            _canvas.fillCircle(x, y + 4, 18, fg);
            _canvas.fillCircle(x, y + 11, 18, bg);
            return;
        }

        if (s.expr == sc_hid::EXPR_DIZZY) {
            // Spinning spiral / X eyes
            float ang = (s.nowMs * 0.012f) * (isLeft ? 1.0f : -1.0f);
            uint16_t col = _canvas.color565(130, 230, 255);
            for (int k = 0; k < 2; ++k) {
                float a = ang + k * 1.570796f;
                int dx = static_cast<int>(cosf(a) * 16.0f);
                int dy = static_cast<int>(sinf(a) * 16.0f);
                _canvas.drawWideLine(x - dx, y - dy, x + dx, y + dy, 5, col);
            }
            return;
        }

        if (s.expr == sc_hid::EXPR_SLEEPY) {
            // Droopy half-closed eyes + Zzz
            _canvas.fillRoundRect(x - 18, y + 2, 36, 7, 3, fg);
            if (!isLeft) {
                int zOff = static_cast<int>((s.nowMs / 40) % 24);
                _canvas.setTextColor(_canvas.color565(130, 170, 255));
                _canvas.setTextSize(2);
                _canvas.setCursor(268, 56 - zOff / 2);
                _canvas.print("z");
                _canvas.setTextSize(1);
                _canvas.setCursor(286, 42 - zOff / 2);
                _canvas.print("z");
            }
            return;
        }

        // Standard round StackChan eye with blink scaling
        int r = (s.expr == sc_hid::EXPR_SURPRISED) ? 16 : 12;
        int ry = static_cast<int>(r * s.blinkOpen);
        if (ry < 2) {
            _canvas.fillRoundRect(x - r, y - 2, r * 2, 4, 2, fg);
        } else {
            _canvas.fillEllipse(x, y, r, ry, fg);
            if (s.expr == sc_hid::EXPR_SURPRISED && ry > 8) {
                _canvas.fillCircle(x, y, 5, bg);
                _canvas.fillCircle(x + 2, y - 2, 2, fg);
            }
        }

        // Eyebrow masks for Angry / Sad
        if (s.expr == sc_hid::EXPR_ANGRY) {
            if (isLeft) {
                _canvas.fillTriangle(x - 18, y - 18, x + 18, y - 18, x + 18, y - 2, bg);
                _canvas.drawWideLine(x - 16, y - 18, x + 16, y - 6, 4, fg);
            } else {
                _canvas.fillTriangle(x - 18, y - 18, x + 18, y - 18, x - 18, y - 2, bg);
                _canvas.drawWideLine(x - 16, y - 6, x + 16, y - 18, 4, fg);
            }
        } else if (s.expr == sc_hid::EXPR_SAD) {
            if (isLeft) {
                _canvas.fillTriangle(x - 18, y - 18, x + 18, y - 18, x - 18, y - 2, bg);
            } else {
                _canvas.fillTriangle(x - 18, y - 18, x + 18, y - 18, x + 18, y - 2, bg);
            }
        }
    }

    void drawMouth(int x, int y, const State& s, uint16_t fg, uint16_t bg) {
        if (s.mouthOpen > 0.08f) {
            int w = 22 + static_cast<int>(s.mouthOpen * 18.0f);
            int h = 6 + static_cast<int>(s.mouthOpen * 22.0f);
            _canvas.fillRoundRect(x - w / 2, y - h / 2, w, h, h / 2, fg);
            if (h > 12) {
                _canvas.fillRoundRect(x - w / 2 + 4, y - h / 2 + 4, w - 8, h - 8, (h - 8) / 2, bg);
            }
            return;
        }

        switch (s.expr) {
            case sc_hid::EXPR_HAPPY:
            case sc_hid::EXPR_LOVE:
                // Cute 'w' cat smile
                _canvas.fillCircle(x - 10, y - 2, 10, fg);
                _canvas.fillCircle(x + 10, y - 2, 10, fg);
                _canvas.fillCircle(x - 10, y - 6, 10, bg);
                _canvas.fillCircle(x + 10, y - 6, 10, bg);
                _canvas.fillRect(x - 22, y - 16, 44, 12, bg);
                break;
            case sc_hid::EXPR_SAD:
                _canvas.fillCircle(x, y + 10, 14, fg);
                _canvas.fillCircle(x, y + 15, 14, bg);
                break;
            case sc_hid::EXPR_ANGRY:
                _canvas.drawWideLine(x - 18, y + 4, x, y - 3, 4, fg);
                _canvas.drawWideLine(x, y - 3, x + 18, y + 4, 4, fg);
                break;
            case sc_hid::EXPR_SURPRISED:
                _canvas.fillCircle(x, y, 10, fg);
                _canvas.fillCircle(x, y, 6, bg);
                break;
            case sc_hid::EXPR_DIZZY:
                for (int i = -18; i <= 18; i += 3) {
                    int wy = static_cast<int>(sinf((i + static_cast<int>(s.nowMs / 25)) * 0.35f) * 4.0f);
                    _canvas.fillCircle(x + i, y + wy, 2, fg);
                }
                break;
            case sc_hid::EXPR_SLEEPY:
                _canvas.fillEllipse(x, y + 2, 7, 5, fg);
                break;
            default:
                _canvas.fillRoundRect(x - 26, y - 3, 52, 6, 3, fg);
                break;
        }
    }

    void drawTopHud(const State& s) {
        // Left: USB HID status pill (B=begin, M=mounted, D=HID descriptor fetched)
        uint16_t hidCol = s.hidConnected
                              ? _canvas.color565(60, 230, 140)
                              : _canvas.color565(130, 145, 170);
        _canvas.fillCircle(12, 14, 5, hidCol);
        _canvas.setTextSize(1);
        _canvas.setTextColor(hidCol);
        _canvas.setCursor(21, 10);
        _canvas.printf("%s B%d M%d D%d",
                       s.hidConnected ? "HID" : "USB",
                       s.usbBeginOk ? 1 : 0,
                       s.hidConnected ? 1 : 0,
                       s.hidDescReq ? 1 : 0);

        // Center: PET badge
        if (s.petMode) {
            _canvas.setTextColor(_canvas.color565(255, 150, 200));
            _canvas.setCursor(140, 10);
            _canvas.print("PET");
        }

        // Right: Affection heart + score
        uint16_t heartCol = _canvas.color565(255, 95, 145);
        _canvas.fillCircle(276, 12, 3, heartCol);
        _canvas.fillCircle(281, 12, 3, heartCol);
        _canvas.fillTriangle(273, 13, 284, 13, 278, 19, heartCol);
        _canvas.setTextColor(TFT_LIGHTGREY);
        _canvas.setCursor(288, 10);
        _canvas.printf("%3u", s.affection);
    }

    void drawSpeechBubble(const char* text) {
        _canvas.fillRoundRect(16, 198, 288, 34, 10, TFT_WHITE);
        _canvas.setTextColor(TFT_BLACK);
        _canvas.setTextSize(2);
        int textLen = static_cast<int>(strlen(text));
        int textW = textLen * 12;
        int tx = 160 - textW / 2;
        if (tx < 24) tx = 24;
        _canvas.setCursor(tx, 207);
        _canvas.print(text);
    }
};
