#pragma once
#include <Arduino.h>
#include <Update.h>
#include <M5GFX.h>
#include <BLE.h>
#include <miniz.h>
#include <cstring>

// High-speed framed BLE OTA receiver over BLEStream (Nordic UART Service).
// Supports BOTH:
//   - Compressed PSRAM-buffered OTA (0x06): receives zlib stream straight into 8 MB PSRAM
//     with ZERO flash-erase stalls during BLE RX, then decompresses via ESP32-S3 ROM miniz
//     and writes flash in ~2 seconds!
//   - Classic streaming flash OTA (0x01): backward-compatible fallback.
//
// Protocol magic: 0x4F ('O')
//   Host -> Device:
//     [0x4F, 0x01, u32 totalSize, u32 expectedCrc32]                    OTA_BEGIN (raw)
//     [0x4F, 0x06, u32 rawSize, u32 rawCrc32, u32 compSize]             OTA_BEGIN_ZLIB (PSRAM)
//     [0x4F, 0x02, u16 seq, u16 len, u8 data[len]]                      OTA_DATA (len <= 512)
//     [0x4F, 0x03, u32 expectedBytes]                                   OTA_SYNC
//     [0x4F, 0x04, u32 expectedRawCrc32]                                OTA_END
//     [0x4F, 0x05]                                                      OTA_ABORT
//   Device -> Host (always 7 bytes):
//     [0x4F, respType(0x81/0x86/0x82/0x83), status(0=OK), u32 value]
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
                if (_cmd == 0x01)      { _need = 8;  _state = ST_HDR; } // BEGIN (raw)
                else if (_cmd == 0x06) { _need = 12; _state = ST_HDR; } // BEGIN_ZLIB (PSRAM)
                else if (_cmd == 0x02) { _need = 4;  _state = ST_HDR; } // DATA: u16 seq + u16 len
                else if (_cmd == 0x03) { _need = 4;  _state = ST_HDR; } // SYNC: u32 expectedBytes
                else if (_cmd == 0x04) { _need = 4;  _state = ST_HDR; } // END: u32 expectedRawCrc
                else if (_cmd == 0x05) { abortOta("Aborted"); _state = ST_IDLE; }
                else                   { _state = ST_IDLE; }
                return true;

            case ST_HDR:
                _hdr[_pos++] = b;
                if (_pos >= _need) {
                    if (_cmd == 0x01) {
                        uint32_t total = rdU32(_hdr);
                        uint32_t crc   = rdU32(_hdr + 4);
                        handleBeginRaw(total, crc, nowMs);
                        _state = ST_IDLE;
                    } else if (_cmd == 0x06) {
                        uint32_t rawSize  = rdU32(_hdr);
                        uint32_t rawCrc   = rdU32(_hdr + 4);
                        uint32_t compSize = rdU32(_hdr + 8);
                        handleBeginZlib(rawSize, rawCrc, compSize, nowMs);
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
            return true;
        }
        if (nowMs - _lastUiMs >= 400) {
            _lastUiMs = nowMs;
            drawProgress(_zlibMode ? "Receiving zlib -> PSRAM..." : "Receiving firmware...");
        }
        return false;
    }

private:
    enum ParseState : uint8_t { ST_IDLE, ST_CMD, ST_HDR, ST_DATA };

    LGFX_Device* _display = nullptr;
    BLEStream* _ble = nullptr;
    ParseState _state = ST_IDLE;
    uint8_t _cmd = 0;
    uint8_t _hdr[12] = {};
    uint8_t _dataBuf[512] = {};
    uint16_t _pos = 0;
    uint16_t _need = 0;
    uint16_t _dataLen = 0;

    bool _active = false;
    bool _zlibMode = false;
    bool _uiDrawn = false;
    uint8_t* _compBuf = nullptr;
    uint32_t _total = 0;     // Bytes expected over BLE (rawSize or compSize)
    uint32_t _rawTotal = 0;  // Uncompressed firmware image size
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

    uint32_t computeCrc32(const uint8_t* data, size_t len) const {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < len; ++i) {
            c = _crcTable[(c ^ data[i]) & 0xFF] ^ (c >> 8);
        }
        return c ^ 0xFFFFFFFFu;
    }

    void updateCrc(const uint8_t* data, size_t len) {
        uint32_t c = _runningCrc;
        for (size_t i = 0; i < len; ++i) {
            c = _crcTable[(c ^ data[i]) & 0xFF] ^ (c >> 8);
        }
        _runningCrc = c;
    }

    void sendAck(uint8_t respType, uint8_t status, uint32_t val) {
        if (!_ble || !_ble->isConnected()) return;
        uint8_t pkt[7] = {
            kMagic, respType, status,
            static_cast<uint8_t>(val & 0xFF),
            static_cast<uint8_t>((val >> 8) & 0xFF),
            static_cast<uint8_t>((val >> 16) & 0xFF),
            static_cast<uint8_t>((val >> 24) & 0xFF)
        };
        _ble->write(pkt, sizeof(pkt));
    }

    void releaseBuffers() {
        if (_compBuf) {
            free(_compBuf);
            _compBuf = nullptr;
        }
    }

    void handleBeginRaw(uint32_t totalSize, uint32_t expectedCrc, uint32_t nowMs) {
        if (_active) {
            if (!_zlibMode) Update.abort();
            releaseBuffers();
        }
        _zlibMode = false;
        _uiDrawn = false;
        _total = totalSize;
        _rawTotal = totalSize;
        _written = 0;
        _expectedCrc = expectedCrc;
        _runningCrc = 0xFFFFFFFFu;
        _lastRxMs = nowMs;
        _lastUiMs = nowMs;

        if (totalSize < 65536 || !Update.begin(totalSize, U_FLASH)) {
            _active = false;
            sendAck(0x81, 1, 0);
            return;
        }
        _active = true;
        drawProgress("Starting BLE OTA...");
        sendAck(0x81, 0, 0);
    }

    void handleBeginZlib(uint32_t rawSize, uint32_t rawCrc, uint32_t compSize, uint32_t nowMs) {
        if (_active) {
            if (!_zlibMode) Update.abort();
            releaseBuffers();
        }
        _zlibMode = true;
        _uiDrawn = false;
        _rawTotal = rawSize;
        _total = compSize;
        _written = 0;
        _expectedCrc = rawCrc;
        _lastRxMs = nowMs;
        _lastUiMs = nowMs;

        if (rawSize < 65536 || compSize < 1024 || compSize > 3 * 1024 * 1024 || rawSize > 5 * 1024 * 1024) {
            _active = false;
            sendAck(0x86, 1, 0);
            return;
        }
        _compBuf = static_cast<uint8_t*>(ps_malloc(compSize));
        if (!_compBuf) {
            _active = false;
            sendAck(0x86, 2, 0);
            return;
        }
        _active = true;
        drawProgress("Turbo BLE OTA (zlib)...");
        sendAck(0x86, 0, 16384); // Advertise 16 KB flow-control window
    }

    void handleData(const uint8_t* data, uint16_t len, uint32_t nowMs) {
        if (!_active) return;
        if (_zlibMode) {
            if (!_compBuf || (_written + len > _total)) {
                abortOta("PSRAM overflow");
                sendAck(0x82, 4, _written);
                return;
            }
            memcpy(_compBuf + _written, data, len);
            _written += len;
            _lastRxMs = nowMs;
            return;
        }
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

        if (_zlibMode) {
            if (_written != _total || !_compBuf) {
                abortOta("Size mismatch");
                sendAck(0x83, 5, _written);
                return;
            }
            drawProgress("Decompressing in PSRAM...");
            uint8_t* rawBuf = static_cast<uint8_t*>(ps_malloc(_rawTotal));
            auto* infl = static_cast<tinfl_decompressor*>(ps_malloc(sizeof(tinfl_decompressor)));
            if (!rawBuf || !infl) {
                if (rawBuf) free(rawBuf);
                if (infl) free(infl);
                abortOta("PSRAM alloc failed");
                sendAck(0x83, 7, _written);
                return;
            }

            tinfl_init(infl);
            size_t inSz = _total;
            size_t outSz = _rawTotal;
            tinfl_status st = tinfl_decompress(
                infl, _compBuf, &inSz, rawBuf, rawBuf, &outSz,
                TINFL_FLAG_PARSE_ZLIB_HEADER | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF);
            free(infl);
            releaseBuffers();

            if (st != TINFL_STATUS_DONE || outSz != _rawTotal || rawBuf[0] != 0xE9) {
                free(rawBuf);
                abortOta("Decompress failed");
                sendAck(0x83, 8, outSz);
                return;
            }

            uint32_t actualCrc = computeCrc32(rawBuf, _rawTotal);
            if (actualCrc != expectedCrc) {
                free(rawBuf);
                abortOta("CRC32 mismatch");
                sendAck(0x83, 5, _rawTotal);
                return;
            }

            drawProgress("Writing flash (~2s)...");
            if (!Update.begin(_rawTotal, U_FLASH)) {
                free(rawBuf);
                abortOta("Update.begin fail");
                sendAck(0x83, 6, 0);
                return;
            }

            size_t off = 0;
            while (off < _rawTotal) {
                size_t chunk = (_rawTotal - off > 4096) ? 4096 : (_rawTotal - off);
                if (Update.write(rawBuf + off, chunk) != chunk) {
                    Update.abort();
                    free(rawBuf);
                    abortOta("Flash write fail");
                    sendAck(0x83, 4, off);
                    return;
                }
                off += chunk;
                if ((off & 0xFFFF) == 0) yield();
            }
            free(rawBuf);

            if (!Update.end(true)) {
                abortOta("Update.end failed");
                sendAck(0x83, 6, _rawTotal);
                return;
            }
            drawProgress("OTA OK! Rebooting...");
            sendAck(0x83, 0, _rawTotal);
            delay(400);
            ESP.restart();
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
        delay(400);
        ESP.restart();
    }

    void abortOta(const char* msg) {
        if (_active) {
            if (!_zlibMode) Update.abort();
            _active = false;
        }
        releaseBuffers();
        _state = ST_IDLE;
        drawProgress(msg);
        delay(600);
    }

    // Fast partial-redraw progress screen (~1.5 ms instead of 35 ms full fillScreen)
    void drawProgress(const char* statusText) {
        if (!_display) return;
        uint16_t bg = _display->color565(10, 14, 26);
        if (!_uiDrawn) {
            _uiDrawn = true;
            _display->fillScreen(bg);
            _display->setTextColor(_display->color565(76, 201, 240));
            _display->setTextSize(2);
            _display->setCursor(28, 36);
            _display->print(_zlibMode ? "TURBO BLE OTA" : "BLE OTA UPDATE");
            _display->drawRoundRect(24, 134, 272, 24, 6, _display->color565(60, 90, 140));
        }

        int pct = (_total > 0) ? static_cast<int>((static_cast<uint64_t>(_written) * 100ULL) / _total) : 0;
        if (pct > 100) pct = 100;

        _display->startWrite();
        _display->fillRect(100, 82, 120, 32, bg);
        _display->setTextColor(TFT_WHITE);
        _display->setTextSize(3);
        _display->setCursor(116, 86);
        _display->printf("%3d%%", pct);

        int fillW = (268 * pct) / 100;
        if (fillW > 0) {
            _display->fillRect(26, 136, fillW, 20, _display->color565(56, 229, 154));
        }
        if (fillW < 268) {
            _display->fillRect(26 + fillW, 136, 268 - fillW, 20, bg);
        }

        _display->fillRect(24, 172, 280, 36, bg);
        _display->setTextSize(1);
        _display->setTextColor(TFT_LIGHTGREY);
        _display->setCursor(24, 174);
        _display->printf("%lu / %lu bytes", static_cast<unsigned long>(_written), static_cast<unsigned long>(_total));
        _display->setCursor(24, 194);
        _display->print(statusText);
        _display->endWrite();
    }
};
