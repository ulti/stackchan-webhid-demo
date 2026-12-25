#pragma once
#include <Arduino.h>
#include <Update.h>
#include <M5GFX.h>
#include <BLE.h>
#include <cstring>

// Framed BLE OTA receiver over BLEStream (Nordic UART Service).
// Protocol magic: 0x4F ('O')
//   Host -> Device:
//     [0x4F, 0x01, u32 totalSize, u32 expectedCrc32]         OTA_BEGIN
//     [0x4F, 0x02, u16 seq, u16 len, u8 data[len]]           OTA_DATA (len <= 512)
//     [0x4F, 0x03, u32 expectedBytes]                        OTA_SYNC
//     [0x4F, 0x04, u32 expectedCrc32]                        OTA_END
//     [0x4F, 0x05]                                           OTA_ABORT
//   Device -> Host (always 7 bytes):
//     [0x4F, respType(0x81/0x82/0x83), status(0=OK), u32 bytesWritten]
class BleOtaReceiver {
public:
    static constexpr uint8_t kMagic = 0x4F;

    void begin(LGFX_Device& display, BLEStream& ble) {
        _display = &display;
        _ble = &ble;
        initCrcTable();
    }

    bool active() const { return _active; }
    bool wantsBytes(uint32_t nowMs) {
        if (!_active && _state != ST_IDLE && (nowMs - _lastRxMs > 1000)) {
            _state = ST_IDLE;
        }
        return _active || (_state != ST_IDLE);
    }

    // Feed a single byte starting at 0x4F (or subsequent bytes while parsing an OTA frame).
    // Returns true if the byte was consumed by OTA.
    bool feedByte(uint8_t b, uint32_t nowMs) {
        if (_state == ST_IDLE) {
            if (b != kMagic) return false;
            _state = ST_CMD;
            _lastRxMs = nowMs;
            return true;
        }

        _lastRxMs = nowMs;
        switch (_state) {
            case ST_CMD:
                _cmd = b;
                _pos = 0;
                if (_cmd == 0x01) { _need = 8; _state = ST_HDR; }       // BEGIN: u32 size + u32 crc
                else if (_cmd == 0x02) { _need = 4; _state = ST_HDR; }  // DATA: u16 seq + u16 len
                else if (_cmd == 0x03) { _need = 4; _state = ST_HDR; }  // SYNC: u32 expectedBytes
                else if (_cmd == 0x04) { _need = 4; _state = ST_HDR; }  // END: u32 expectedCrc
                else if (_cmd == 0x05) { abortOta("Aborted"); _state = ST_IDLE; }
                else { _state = ST_IDLE; }
                return true;

            case ST_HDR:
                _hdr[_pos++] = b;
                if (_pos >= _need) {
                    if (_cmd == 0x01) {
                        uint32_t total = rdU32(_hdr);
                        uint32_t crc   = rdU32(_hdr + 4);
                        handleBegin(total, crc, nowMs);
                        _state = ST_IDLE;
                    } else if (_cmd == 0x02) {
                        _dataLen = rdU16(_hdr + 2);
                        _pos = 0;
                        if (_dataLen == 0 || _dataLen > sizeof(_dataBuf)) {
                            sendAck(0x82, 2, _written);
                            _state = ST_IDLE;
                        } else {
                            _state = ST_DATA;
                        }
                    } else if (_cmd == 0x03) {
                        uint32_t expected = rdU32(_hdr);
                        uint8_t status = (_active && _written == expected) ? 0 : 3;
                        sendAck(0x82, status, _written);
                        _state = ST_IDLE;
                    } else if (_cmd == 0x04) {
                        uint32_t expectedCrc = rdU32(_hdr);
                        handleEnd(expectedCrc);
                        _state = ST_IDLE;
                    }
                }
                return true;

            case ST_DATA:
                _dataBuf[_pos++] = b;
                if (_pos >= _dataLen) {
                    handleData(_dataBuf, _dataLen, nowMs);
                    _state = ST_IDLE;
                }
                return true;

            default:
                _state = ST_IDLE;
                return false;
        }
    }

    // Call periodically from loop() to enforce timeout/disconnect cleanup and refresh UI
    bool tick(uint32_t nowMs) {
        if (!_active) return false;
        if (!_ble || !_ble->isConnected() || (nowMs - _lastRxMs > 15000)) {
            abortOta("BLE OTA timeout");
            return true; // Caller should repaint normal screen
        }
        if (nowMs - _lastUiMs >= 200) {
            _lastUiMs = nowMs;
            drawProgress("Receiving firmware...");
        }
        return false;
    }

private:
    enum ParseState : uint8_t { ST_IDLE, ST_CMD, ST_HDR, ST_DATA };

    LGFX_Device* _display = nullptr;
    BLEStream* _ble = nullptr;
    ParseState _state = ST_IDLE;
    uint8_t _cmd = 0;
    uint8_t _hdr[8] = {};
    uint8_t _dataBuf[512] = {};
    uint16_t _pos = 0;
    uint16_t _need = 0;
    uint16_t _dataLen = 0;

    bool _active = false;
    uint32_t _total = 0;
    uint32_t _written = 0;
    uint32_t _expectedCrc = 0;
    uint32_t _runningCrc = 0xFFFFFFFFu;
    uint32_t _lastRxMs = 0;
    uint32_t _lastUiMs = 0;
    uint32_t _crcTable[256] = {};

    static uint16_t rdU16(const uint8_t* p) {
        return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
    }
    static uint32_t rdU32(const uint8_t* p) {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8) |
               (static_cast<uint32_t>(p[2]) << 16) |
               (static_cast<uint32_t>(p[3]) << 24);
    }

    void initCrcTable() {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            _crcTable[i] = c;
        }
    }

    void updateCrc(const uint8_t* data, size_t len) {
        uint32_t c = _runningCrc;
        for (size_t i = 0; i < len; ++i) {
            c = _crcTable[(c ^ data[i]) & 0xFF] ^ (c >> 8);
        }
        _runningCrc = c;
    }

    void sendAck(uint8_t respType, uint8_t status, uint32_t bytesWritten) {
        if (!_ble || !_ble->isConnected()) return;
        uint8_t pkt[7] = {
            kMagic, respType, status,
            static_cast<uint8_t>(bytesWritten & 0xFF),
            static_cast<uint8_t>((bytesWritten >> 8) & 0xFF),
            static_cast<uint8_t>((bytesWritten >> 16) & 0xFF),
            static_cast<uint8_t>((bytesWritten >> 24) & 0xFF)
        };
        _ble->write(pkt, sizeof(pkt));
    }

    void handleBegin(uint32_t totalSize, uint32_t expectedCrc, uint32_t nowMs) {
        if (_active) Update.abort();
        _total = totalSize;
        _written = 0;
        _expectedCrc = expectedCrc;
        _runningCrc = 0xFFFFFFFFu;
        _lastRxMs = nowMs;
        _lastUiMs = 0;

        if (totalSize < 65536 || !Update.begin(totalSize, U_FLASH)) {
            _active = false;
            sendAck(0x81, 1, 0);
            return;
        }
        _active = true;
        drawProgress("Starting BLE OTA...");
        sendAck(0x81, 0, 0);
    }

    void handleData(const uint8_t* data, uint16_t len, uint32_t nowMs) {
        if (!_active) return;
        size_t w = Update.write(const_cast<uint8_t*>(data), len);
        if (w != len) {
            abortOta("Flash write error");
            sendAck(0x82, 4, _written);
            return;
        }
        updateCrc(data, len);
        _written += w;
        _lastRxMs = nowMs;
    }

    void handleEnd(uint32_t expectedCrc) {
        if (!_active) {
            sendAck(0x83, 1, _written);
            return;
        }
        uint32_t finalCrc = _runningCrc ^ 0xFFFFFFFFu;
        if (_written != _total || finalCrc != expectedCrc) {
            abortOta("CRC/size mismatch");
            sendAck(0x83, 5, _written);
            return;
        }
        if (!Update.end(true)) {
            abortOta("Update.end failed");
            sendAck(0x83, 6, _written);
            return;
        }
        drawProgress("OTA OK! Rebooting...");
        sendAck(0x83, 0, _written);
        delay(500);
        ESP.restart();
    }

    void abortOta(const char* msg) {
        if (_active) {
            Update.abort();
            _active = false;
        }
        _state = ST_IDLE;
        drawProgress(msg);
        delay(600);
    }

    void drawProgress(const char* statusText) {
        if (!_display) return;
        _display->fillScreen(_display->color565(10, 14, 26));
        _display->setTextColor(_display->color565(76, 201, 240));
        _display->setTextSize(2);
        _display->setCursor(28, 36);
        _display->print("BLE OTA UPDATE");

        int pct = (_total > 0) ? static_cast<int>((static_cast<uint64_t>(_written) * 100ULL) / _total) : 0;
        if (pct > 100) pct = 100;

        _display->setTextColor(TFT_WHITE);
        _display->setTextSize(3);
        _display->setCursor(116, 86);
        _display->printf("%3d%%", pct);

        // Progress bar
        _display->drawRoundRect(24, 134, 272, 24, 6, _display->color565(60, 90, 140));
        int fillW = (268 * pct) / 100;
        if (fillW > 0) {
            _display->fillRoundRect(26, 136, fillW, 20, 4, _display->color565(56, 229, 154));
        }

        _display->setTextSize(1);
        _display->setTextColor(TFT_LIGHTGREY);
        _display->setCursor(24, 174);
        _display->printf("%lu / %lu bytes", static_cast<unsigned long>(_written), static_cast<unsigned long>(_total));
        _display->setCursor(24, 194);
        _display->print(statusText);
    }
};
