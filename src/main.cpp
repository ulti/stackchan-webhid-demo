#include <Arduino.h>
#include <nvs.h>
#include <M5StackChan.h>
#include <USB.h>
#include <USBHID.h>
#include <USBVendor.h>
#include <USBAudioCard.h>
#include <BLE.h>
#include <esp32-hal-tinyusb.h>

extern "C" {
uint32_t tud_vendor_n_available(uint8_t idx);
uint32_t tud_vendor_n_read(uint8_t idx, void* buffer, uint32_t bufsize);
}
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <cmath>
#include <cstring>

#include "hid_protocol.h"
#include "avatar_renderer.h"
#include "audio_fft.h"
#include "visualizer_renderer.h"
#include "ble_ota.h"
#include "ima_adpcm.h"
#include "lufs_meter.h"
#include "xmas_tree_renderer.h"
#include "security_cam.h"
#include "video_call.h"
#include "party_horn.h"
#include <esp_system.h>
RTC_NOINIT_ATTR volatile uint32_t gEyeBreadcrumb;
static uint32_t sPrevCrashBc = 0;
static esp_reset_reason_t sResetReason = ESP_RST_UNKNOWN;
#include "eye_snowglobe.h"

using namespace sc_hid;

// ============================================================================
// Custom Vendor-Defined USB HID Device (Usage Page 0xFF00, single Report ID 1)
// Mirrors Espressif USBHIDVendor descriptor layout so esp_hid_parse_report_map
// and TinyUSB always accept it cleanly.
// ============================================================================
static const uint8_t kHidReportDescriptor[] = {
    0x06, 0x00, 0xFF,        // Usage Page (Vendor Defined 0xFF00)
    0x09, 0x01,              // Usage (0x01)
    0xA1, 0x01,              // Collection (Application)
    0x85, kReportIdOut,      //   Report ID (1)
    // Input Report (StackChan -> Host, 31 bytes)
    0x09, 0x02,              //   Usage (0x02)
    0x15, 0x00,              //   Logical Minimum (0)
    0x26, 0xFF, 0x00,        //   Logical Maximum (255)
    0x75, 0x08,              //   Report Size (8)
    0x95, kPayloadSize,      //   Report Count (31)
    0x81, 0x02,              //   Input (Data, Var, Abs)
    // Output Report (Host -> StackChan, 31 bytes)
    0x09, 0x03,              //   Usage (0x03)
    0x15, 0x00,              //   Logical Minimum (0)
    0x26, 0xFF, 0x00,        //   Logical Maximum (255)
    0x75, 0x08,              //   Report Size (8)
    0x95, kPayloadSize,      //   Report Count (31)
    0x91, 0x02,              //   Output (Data, Var, Abs)
    // Feature Report (31 bytes)
    0x09, 0x04,              //   Usage (0x04)
    0x15, 0x00,              //   Logical Minimum (0)
    0x26, 0xFF, 0x00,        //   Logical Maximum (255)
    0x75, 0x08,              //   Report Size (8)
    0x95, kPayloadSize,      //   Report Count (31)
    0xB1, 0x02,              //   Feature (Data, Var, Abs)
    0xC0                     // End Collection
};

static USBHID sHid;
static QueueHandle_t sOutQueue = nullptr;
static volatile bool sDescRequested = false;
static bool sUsbBeginOk = false;

class StackChanWebHID : public USBHIDDevice {
public:
    StackChanWebHID() {
        static bool initialized = false;
        if (!initialized) {
            initialized = true;
            sHid.addDevice(this, sizeof(kHidReportDescriptor));
        }
    }

    void begin() {
        sHid.begin();
    }

    bool ready() const {
        return sHid.ready();
    }

    bool sendTelemetry(const uint8_t* payload) {
        if (!(bool)USB || !sHid.ready()) return false;
        return sHid.SendReport(kReportIdIn, payload, kPayloadSize, 0);
    }

    uint16_t _onGetDescriptor(uint8_t* buffer) override {
        sDescRequested = true;
        memcpy(buffer, kHidReportDescriptor, sizeof(kHidReportDescriptor));
        return sizeof(kHidReportDescriptor);
    }

    uint16_t _onGetFeature(uint8_t report_id, uint8_t* buffer, uint16_t len) override {
        if (report_id != kReportIdOut || !buffer) return 0;
        memset(buffer, 0, len);
        return len;
    }

    void _onOutput(uint8_t report_id, const uint8_t* buffer, uint16_t len) override {
        if (report_id != kReportIdOut || !sOutQueue || !buffer || len == 0) return;
        OutPacket pkt{};
        size_t copyLen = len < kPayloadSize ? len : kPayloadSize;
        memcpy(pkt.data, buffer, copyLen);
        xQueueSend(sOutQueue, &pkt, 0);
    }
};

static StackChanWebHID sWebHid;
static USBVendor sVendor;
static USBAudioCard sAudio(48000, UAC_BPS_16, UAC_SPK_STEREO, UAC_MIC_NONE);
static BLEStream sBleSerial(24576);
static BleOtaReceiver sBleOta;
static volatile bool     sBleBoostPending = false;
static volatile uint16_t sBlePeerHandle = 0;
static volatile uint32_t sBleConnectMs = 0;
static AudioSpectrum256 sSpectrum;
static StackChanVisualizer sViz;
static LufsMeter sLufs;
static XmasTreeRenderer sXmas;
static SecurityCamController sSecCam;
static VideoCallController sVideoCall;
static EyeTrackSnowglobeController sEyeGlobe;
static PartyHornSynth sPartyHorn;
static volatile bool sPartyHornPending = false;
static uint8_t sScreenMode = 3; // 0=Face, 1=60Hz Viz, 2=Combo, 3=Christmas Tree, 4=Security Cam, 5=Video Call, 6=Eye-Tracked 3D Snow Globe
static float sMeasuredFps = 60.0f;
static float sAxF = 0.0f, sAyF = 0.0f, sAzF = 1.0f;
static float sGxF = 0.0f, sGyF = 0.0f, sGzF = 0.0f;
static bool sVendorPeerActive = false;
static constexpr uint8_t kVendorMagic = 0x53; // 'S' sync byte for 32-byte WebUSB bulk frames

// ============================================================================
// Half-Duplex I2S_NUM_1 Audio Manager: Built-in ES7210 Mic <-> AW88298 Speaker
// CoreS3/StackChan shares I2S_NUM_1 between M5.Mic and M5.Speaker.
// Default (AUDIO_SRC_AUTO): Mic feeds the 60 Hz FFT spectrum continuously, and
// hands I2S to Speaker whenever USB Audio streams or an explicit chime plays.
// ============================================================================
enum AudioSrcPref : uint8_t {
    AUDIO_SRC_AUTO    = 0, // Mic default, auto-switch to Speaker for USB Audio / explicit chimes
    AUDIO_SRC_MIC     = 1, // Built-in ES7210 Mic always owns I2S_NUM_1
    AUDIO_SRC_SPEAKER = 2, // Speaker always owns I2S_NUM_1 (USB Audio + chimes)
};
static volatile uint8_t  sAudioSrcPref = AUDIO_SRC_AUTO;
static volatile bool     sMicActive = false;
static volatile bool     sSpkActive = false;
static volatile bool     sAudioSwitchReq = false; // Core 1 asks Core 0 to pause I2S before switching
static volatile uint32_t sSpkHoldUntilMs = 0;
static SemaphoreHandle_t sI2sMutex = nullptr;

static constexpr uint32_t kMicSampleRate = 22050; // Exact native Beat This! Live rate
static constexpr size_t kMicBlockSamples = 256;   // ~11.6 ms @ 22.05 kHz (86 fps for FFT)
static int16_t sMicBuf[3][kMicBlockSamples];
static uint8_t sMicBufIdx = 0;
static bool    sMicPrimed = false;
static volatile uint16_t sMicPeakLive = 0;
static volatile uint32_t sMicFrameCount = 0;
static volatile bool     sBleAudioStream = false;
static ImaAdpcmEncoder   sAdpcmEnc;
static int16_t           sBleAudioFifo[1024];
static size_t            sBleAudioFifoLen = 0;
static uint16_t          sBleAudioSeq = 0;

static constexpr size_t kPcmChunkSamples = 512; // ~10.67 ms @ 48 kHz
static constexpr size_t kPcmRingSlots    = 16;  // ~170 ms ring buffer (allocated in PSRAM to keep internal DMA RAM free!)
static int16_t* sPcmRing = nullptr;
static volatile uint32_t sPcmWriteSlot = 0;
static volatile uint32_t sPcmReadSlot  = 0;
static size_t sPcmFillPos = 0;
static int32_t sPcmPeakAcc = 0;
static volatile float sAudioLevel = 0.0f;
static volatile uint32_t sLastAudioMs = 0;
static volatile bool sAudioStreaming = false;
static float sManualMouthOpen = 0.0f;
static float sManualMouthRound = 0.45f;
static uint8_t sBeepVolPct = 45; // Half default beep volume (0..100%)

// BLE 16 kHz IMA-ADPCM Singing / Music Speaker Stream ('M','U', 401 samples = 25.06 ms -> 207 B)
static constexpr uint8_t  kBleMusicMagic0       = 0x4D; // 'M'
static constexpr uint8_t  kBleMusicMagic1       = 0x55; // 'U'
static constexpr uint32_t kBleMusicSampleRate   = 16000;
static constexpr size_t   kBleMusicPayloadBytes = 200;
static constexpr size_t   kBleMusicSamples      = 401;
static constexpr size_t   kBleMusicPacketBytes  = ImaAdpcmEncoder::kHeaderBytes + kBleMusicPayloadBytes; // 207 B
static constexpr size_t   kBleMusicRingSlots    = 20;   // ~500 ms jitter cushion in PSRAM
static int16_t*           sBleMusicRing = nullptr;
static volatile uint32_t  sBleMusicWriteSlot = 0;
static volatile uint32_t  sBleMusicReadSlot  = 0;
static volatile bool      sBleSingMode = false;
static volatile uint32_t  sLastBleMusicMs = 0;
static uint8_t            sBleSingVolPct = 85;
static bool               sSingSparkle = false;

static void switchToSpeaker() {
    if (sSpkActive) return;
    if (sMicActive) {
        sMicActive = false;
        sMicPrimed = false;
        M5.Mic.end();
    }
    M5.Speaker.end();
    auto spkCfg = M5.Speaker.config();
    spkCfg.sample_rate = 48000;
    spkCfg.dma_buf_count = 8;
    spkCfg.dma_buf_len = 256;
    M5.Speaker.config(spkCfg);
    if (M5.Speaker.begin()) {
        M5.Speaker.setVolume(210);
        uint8_t ch0Vol = sBleSingMode ? static_cast<uint8_t>((sBleSingVolPct * 255) / 100) : 255;
        M5.Speaker.setChannelVolume(0, ch0Vol); // USB / BLE Sing Speaker audio
        M5.Speaker.setChannelVolume(1, static_cast<uint8_t>((sBeepVolPct * 255) / 100)); // Beeps/chimes
        sSpkActive = true;
    }
}

static void switchToMic() {
    if (sMicActive) return;
    if (sSpkActive) {
        sSpkActive = false;
        M5.Speaker.stop();
        M5.Speaker.end();
    }
    auto micCfg = M5.Mic.config();
    micCfg.sample_rate = kMicSampleRate;
    micCfg.over_sampling = 1;
    micCfg.magnification = 16;
    micCfg.dma_buf_count = 6;
    micCfg.dma_buf_len = 128;
    M5.Mic.config(micCfg);
    if (M5.Mic.begin()) {
        sMicActive = true;
        sMicPrimed = false;
        sMicBufIdx = 0;
        sMicFrameCount = 0;
        sMicPeakLive = 0;
        sBleAudioFifoLen = 0;
        sAdpcmEnc.reset();
    } else {
        sMicPeakLive = 0xFFFF; // Signal MIC BEGIN FAIL on HUD
    }
}

static void pauseAllAudioForOta() {
    if (sMicActive) {
        sMicActive = false;
        sMicPrimed = false;
        M5.Mic.end();
    }
    if (sSpkActive) {
        sSpkActive = false;
        M5.Speaker.stop();
        M5.Speaker.end();
    }
}

static void onUsbAudioData(void* data, uint16_t len) {
    if (!data || len < 4) return;
    // Apply host USB volume & mute curve
    sAudio.applyVolume(data, len);

    const int16_t* samples = static_cast<const int16_t*>(data);
    size_t stereoFrames = len / 4; // 2 channels * 2 bytes
    bool feedSpecFromUsb = (sAudioSrcPref != AUDIO_SRC_MIC) && !sMicActive;

    for (size_t i = 0; i < stereoFrames; ++i) {
        int32_t mono = (static_cast<int32_t>(samples[i * 2]) + static_cast<int32_t>(samples[i * 2 + 1])) >> 1;
        int32_t absVal = mono < 0 ? -mono : mono;
        if (absVal > sPcmPeakAcc) sPcmPeakAcc = absVal;

        uint32_t wIdx = sPcmWriteSlot % kPcmRingSlots;
        int16_t mono16 = static_cast<int16_t>(mono);
        if (sPcmRing) {
            sPcmRing[wIdx * kPcmChunkSamples + sPcmFillPos] = mono16;
        }
        sPcmFillPos++;
        if (feedSpecFromUsb) {
            sSpectrum.pushSample48k(mono16);
            sLufs.pushSample48k(mono16);
        }

        if (sPcmFillPos >= kPcmChunkSamples) {
            // Update lip-sync envelope (~0.0 .. 1.0)
            float lvl = static_cast<float>(sPcmPeakAcc) / 14000.0f;
            if (lvl > 1.0f) lvl = 1.0f;
            sAudioLevel = sAudioLevel * 0.45f + lvl * 0.55f;
            // Only treat non-silent USB PCM as active playback so idle OS zero-streams
            // do not prevent AUTO mode from switching back to the built-in microphone!
            if (sPcmPeakAcc > 32) {
                sLastAudioMs = millis();
            }
            sPcmPeakAcc = 0;

            sPcmFillPos = 0;
            uint32_t nextW = sPcmWriteSlot + 1;
            // Drop oldest unread chunk if producer outruns consumer (keep low latency)
            if (nextW - sPcmReadSlot >= kPcmRingSlots - 2) {
                sPcmReadSlot = nextW - (kPcmRingSlots - 3);
            }
            sPcmWriteSlot = nextW;
        }
    }
}

static void onUsbAudioEvent(void* arg, esp_event_base_t base, int32_t id, void* eventData) {
    if (base == ARDUINO_USB_AUDIO_CARD_EVENTS && id == ARDUINO_USB_AUDIO_CARD_INTERFACE_ENABLE_EVENT) {
        auto* ev = static_cast<arduino_usb_audio_card_event_data_t*>(eventData);
        if (ev && ev->interface_enable.interface == UAC_INTERFACE_SPK) {
            sAudioStreaming = ev->interface_enable.enable;
            if (!sAudioStreaming) {
                sAudioLevel = 0.0f;
            }
        }
    }
}

// Called from Core 1 (loop) so all M5.In_I2C writes (AW88298/AW9523/ES7210) stay on Core 1!
static void manageAudioModeCore1(uint32_t now) {
    enum DesiredMode : uint8_t { WANT_OFF = 0, WANT_MIC = 1, WANT_SPK = 2 };
    DesiredMode want = WANT_MIC;
    if (sBleOta.active() || sScreenMode == 4 || sScreenMode == 5 || sScreenMode == 6) {
        sBleAudioStream = false;
        sBleSingMode = false;
        want = WANT_OFF;
    } else {
        if (!sBleSerial.isConnected()) {
            sBleAudioStream = false;
            sBleSingMode = false;
        }
        uint8_t pref = sAudioSrcPref;
        bool usbAudioRecent = (sLastAudioMs != 0) && ((now - sLastAudioMs) < 1500);
        bool bleMusicRecent = sBleSingMode || ((sLastBleMusicMs != 0) && ((now - sLastBleMusicMs) < 1500));
        bool spkHeld = (sSpkHoldUntilMs != 0) && (static_cast<int32_t>(sSpkHoldUntilMs - now) > 0);
        if (bleMusicRecent) {
            want = WANT_SPK;
        } else if (sBleAudioStream) {
            want = WANT_MIC;
        } else if (pref == AUDIO_SRC_SPEAKER) {
            want = WANT_SPK;
        } else if (pref == AUDIO_SRC_MIC) {
            want = WANT_MIC;
        } else {
            want = (usbAudioRecent || spkHeld) ? WANT_SPK : WANT_MIC;
        }
    }

    bool alreadyMatches = (want == WANT_OFF && !sMicActive && !sSpkActive) ||
                          (want == WANT_MIC &&  sMicActive && !sSpkActive) ||
                          (want == WANT_SPK && !sMicActive &&  sSpkActive);
    if (alreadyMatches) {
        sAudioSwitchReq = false;
        return;
    }

    // Signal Core 0 I2S worker to yield the mutex cleanly, then perform I2C + I2S handoff on Core 1
    sAudioSwitchReq = true;
    if (sI2sMutex && xSemaphoreTake(sI2sMutex, pdMS_TO_TICKS(25)) == pdTRUE) {
        if (want == WANT_OFF) {
            pauseAllAudioForOta();
        } else if (want == WANT_SPK) {
            switchToSpeaker();
        } else {
            switchToMic();
        }
        sAudioSwitchReq = false;
        xSemaphoreGive(sI2sMutex);
    }
}

static void audioFeedTask(void* param) {
    (void)param;
    for (;;) {
        if (sAudioSwitchReq || sBleOta.active() || (!sSpkActive && !sMicActive)) {
            vTaskDelay(pdMS_TO_TICKS(5));
            continue;
        }

        if (sSpkActive) {
            bool fed = false;
            if (sI2sMutex && xSemaphoreTake(sI2sMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
                // Feed BLE 16 kHz IMA-ADPCM singing/music chunks if queued
                while (sSpkActive && !sAudioSwitchReq && sBleMusicRing && sBleMusicReadSlot != sBleMusicWriteSlot && M5.Speaker.isPlaying(0) < 3) {
                    uint32_t rIdx = sBleMusicReadSlot % kBleMusicRingSlots;
                    const int16_t* slotPtr = sBleMusicRing + rIdx * kBleMusicSamples;
                    if (M5.Speaker.playRaw(slotPtr, kBleMusicSamples, kBleMusicSampleRate, false, 1, 0, false)) {
                        sBleMusicReadSlot = sBleMusicReadSlot + 1;
                        fed = true;
                    } else {
                        break;
                    }
                }
                // Feed USB Audio 48 kHz PCM chunks if queued
                while (sSpkActive && !sAudioSwitchReq && sPcmRing && sPcmReadSlot != sPcmWriteSlot && M5.Speaker.isPlaying(0) < 2) {
                    uint32_t rIdx = sPcmReadSlot % kPcmRingSlots;
                    if (M5.Speaker.playRaw(sPcmRing + rIdx * kPcmChunkSamples, kPcmChunkSamples, 48000, false, 1, 0, false)) {
                        sPcmReadSlot = sPcmReadSlot + 1;
                        fed = true;
                    } else {
                        break;
                    }
                }
                xSemaphoreGive(sI2sMutex);
            }
            vTaskDelay(pdMS_TO_TICKS(fed ? 1 : 4));
        } else if (sMicActive) {
            // Discard stale USB PCM slots while in Mic mode
            sPcmReadSlot = sPcmWriteSlot;
            if (sI2sMutex && xSemaphoreTake(sI2sMutex, pdMS_TO_TICKS(10)) == pdTRUE) {
                if (sMicActive && !sAudioSwitchReq) {
                    if (!sMicPrimed) {
                        M5.Mic.record(sMicBuf[0], kMicBlockSamples, kMicSampleRate, false);
                        M5.Mic.record(sMicBuf[1], kMicBlockSamples, kMicSampleRate, false);
                        sMicBufIdx = 2;
                        sMicPrimed = true;
                    } else if (M5.Mic.record(sMicBuf[sMicBufIdx], kMicBlockSamples, kMicSampleRate, false)) {
                        uint8_t doneIdx = (sMicBufIdx + 1) % 3;
                        const int16_t* doneBuf = sMicBuf[doneIdx];
                        int32_t sum = 0;
                        for (size_t i = 0; i < kMicBlockSamples; ++i) sum += doneBuf[i];
                        int32_t mean = sum / static_cast<int32_t>(kMicBlockSamples);
                        int32_t pk = 0;
                        for (size_t i = 0; i < kMicBlockSamples; ++i) {
                            int32_t d = doneBuf[i] - mean;
                            if (d < 0) d = -d;
                            if (d > pk) pk = d;
                        }
                        sMicPeakLive = static_cast<uint16_t>(pk > 32767 ? 32767 : pk);
                        sMicFrameCount = sMicFrameCount + 1;
                        sSpectrum.pushBlock24k(doneBuf, kMicBlockSamples);
                        sLufs.pushBlock22k(doneBuf, kMicBlockSamples);

                        // Stream 22.05 kHz IMA-ADPCM (441 samples = 20 ms -> 227 B) to Android for Beat This! Live Zero
                        if (sBleAudioStream && sBleSerial.isConnected() && !sBleOta.active()) {
                            if (sBleAudioFifoLen + kMicBlockSamples <= 1024) {
                                memcpy(sBleAudioFifo + sBleAudioFifoLen, doneBuf, kMicBlockSamples * sizeof(int16_t));
                                sBleAudioFifoLen += kMicBlockSamples;
                            }
                            while (sBleAudioFifoLen >= ImaAdpcmEncoder::kFrameSamples) {
                                uint8_t adpcmPkt[ImaAdpcmEncoder::kPacketBytes];
                                sAdpcmEnc.encodePacket(sBleAudioFifo, sBleAudioSeq++, adpcmPkt);
                                sBleSerial.write(adpcmPkt, sizeof(adpcmPkt));
                                size_t rem = sBleAudioFifoLen - ImaAdpcmEncoder::kFrameSamples;
                                if (rem > 0) {
                                    memmove(sBleAudioFifo, sBleAudioFifo + ImaAdpcmEncoder::kFrameSamples, rem * sizeof(int16_t));
                                }
                                sBleAudioFifoLen = rem;
                            }
                        } else {
                            sBleAudioFifoLen = 0;
                        }

                        sMicBufIdx = (sMicBufIdx + 1) % 3;
                    }
                }
                xSemaphoreGive(sI2sMutex);
            }
            vTaskDelay(pdMS_TO_TICKS(1));
        }
    }
}

// ============================================================================
// LTR-553 Proximity Sensor (Internal I2C @ 0x23)
// ============================================================================
namespace ltr553 {
static constexpr uint8_t kAddr = 0x23;
static constexpr uint32_t kFreq = 100000;
static bool sOk = false;

bool begin() {
    uint8_t part = 0, mfr = 0;
    if (!m5::In_I2C.readRegister(kAddr, 0x86, &part, 1, kFreq)) return false;
    if (!m5::In_I2C.readRegister(kAddr, 0x87, &mfr, 1, kFreq)) return false;
    if (part != 0x92 || mfr != 0x05) return false;
    bool ok = m5::In_I2C.writeRegister8(kAddr, 0x81, 0x00, kFreq) && // PS standby
              m5::In_I2C.writeRegister8(kAddr, 0x82, 0x7B, kFreq) && // 60kHz, 100%, 50mA (less glass crosstalk)
              m5::In_I2C.writeRegister8(kAddr, 0x83, 0x08, kFreq) && // 8 pulses
              m5::In_I2C.writeRegister8(kAddr, 0x84, 0x00, kFreq) && // 50ms rate
              m5::In_I2C.writeRegister8(kAddr, 0x80, 0x00, kFreq) && // ALS standby
              m5::In_I2C.writeRegister8(kAddr, 0x81, 0x23, kFreq);   // PS active, x16 gain, sat flag
    sOk = ok;
    return ok;
}

uint16_t readPs() {
    if (!sOk) return 0;
    uint8_t buf[2] = {0, 0};
    if (!m5::In_I2C.readRegister(kAddr, 0x8D, buf, 2, kFreq)) return 0;
    return static_cast<uint16_t>(buf[0] | ((buf[1] & 0x07u) << 8));
}
} // namespace ltr553

// ============================================================================
// Runtime State
// ============================================================================
static StackChanAvatar sAvatar;
static StackChanAvatar::State sFace;

static bool sPetMode = true;
static bool sTorqueOn = true;
static uint8_t sLedEffect = LED_BREATHE;
static uint8_t sLedR = 40, sLedG = 140, sLedB = 255;
static uint8_t sBeatStep = 0;
static uint8_t sSeq = 0;

static uint32_t sLastInteractionMs = 0;
static uint32_t sMoodRevertMs = 0;
static uint32_t sSpeechClearMs = 0;
static uint32_t sNextBlinkMs = 2000;
static uint32_t sBlinkStartMs = 0;
static uint32_t sNextIdleGlanceMs = 4000;
static uint32_t sGestureLatchUntilMs = 0;
static uint8_t  sLatchedGesture = 0;
static uint32_t sShakeUntilMs = 0;
static bool     sProxWasNear = false;
static float    sProxBaseline = 0.0f;
static bool     sProxCalibrated = false;
static uint32_t sProxCooldownUntilMs = 0;

// Non-blocking sound chime queue
struct NoteStep { uint16_t freq; uint16_t durMs; uint32_t delayAfterMs; };
static NoteStep sNoteBuf[6];
static uint8_t  sNoteCount = 0;
static uint8_t  sNoteIdx = 0;
static uint32_t sNextNoteMs = 0;

// Non-blocking servo animation
struct AnimStep { int16_t yaw; int16_t pitch; uint16_t speed; uint32_t holdMs; };
static AnimStep sAnimBuf[6];
static uint8_t  sAnimCount = 0;
static uint8_t  sAnimIdx = 0;
static uint32_t sNextAnimMs = 0;

// Smooth relative joystick head velocity controller (CMD_JOY_VEL)
static int8_t   sJoyVx = 0;
static int8_t   sJoyVy = 0;
static bool     sJoyActive = false;
static uint32_t sJoyLastCmdMs = 0;
static uint32_t sJoyLastTickMs = 0;
static float    sJoyYaw = 0.0f;
static float    sJoyPitch = 220.0f;

// Cached sensor readings
static uint16_t sProxRaw = 0;
static int16_t  sAxMg = 0, sAyMg = 0, sAzMg = 1000;
static uint16_t sBattMv = 0;
static int16_t  sBattMa = 0;
static int16_t  sYawNow = 0, sPitchNow = 0;
static int16_t  sScreenX = -1, sScreenY = -1;
static bool     sScreenTouched = false;

// ============================================================================
// Helpers: Audio, Animations, LEDs
// ============================================================================
static void playSoundPreset(uint8_t preset, uint16_t customFreq = 0, uint16_t customDur = 0) {
    sNoteIdx = 0;
    sNextNoteMs = millis();
    if (preset == SND_TONE) {
        if (customFreq > 0 && customDur > 0) {
            sNoteBuf[0] = {customFreq, customDur, customDur};
            sNoteCount = 1;
        }
        return;
    }
    switch (preset) {
        case SND_HAPPY:
            sNoteBuf[0] = {523, 80, 95};
            sNoteBuf[1] = {659, 80, 95};
            sNoteBuf[2] = {784, 140, 150};
            sNoteCount = 3;
            break;
        case SND_PURR:
            sNoteBuf[0] = {330, 70, 85};
            sNoteBuf[1] = {440, 70, 85};
            sNoteBuf[2] = {554, 90, 105};
            sNoteBuf[3] = {659, 130, 140};
            sNoteCount = 4;
            break;
        case SND_SURPRISED:
            sNoteBuf[0] = {600, 60, 70};
            sNoteBuf[1] = {980, 110, 120};
            sNoteCount = 2;
            break;
        case SND_SLEEPY:
            sNoteBuf[0] = {440, 120, 140};
            sNoteBuf[1] = {330, 180, 200};
            sNoteCount = 2;
            break;
        default:
            sNoteCount = 0;
            break;
    }
}

static void updateAudio(uint32_t now) {
    if (sPartyHornPending) {
        if (!sSpkActive) {
            if (sSpkHoldUntilMs != 0 && static_cast<int32_t>(sSpkHoldUntilMs - now) > 0) return;
            sPartyHornPending = false;
            return;
        }
        if (sI2sMutex && xSemaphoreTake(sI2sMutex, 0) == pdTRUE) {
            if (sSpkActive) {
                const int16_t* buf = sPartyHorn.samples();
                if (buf) {
                    M5.Speaker.playRaw(buf, sPartyHorn.length(), PartyHornSynth::kSampleRate, false, 1, 1, true);
                }
                sPartyHornPending = false;
            }
            xSemaphoreGive(sI2sMutex);
        }
        return;
    }

    if (sNoteIdx < sNoteCount && now >= sNextNoteMs) {
        if (!sSpkActive) {
            // Wait briefly if speaker is being activated, otherwise drop when in Mic mode
            if (sSpkHoldUntilMs != 0 && static_cast<int32_t>(sSpkHoldUntilMs - now) > 0) {
                return;
            }
            sNoteIdx = sNoteCount;
            return;
        }
        if (sI2sMutex && xSemaphoreTake(sI2sMutex, 0) == pdTRUE) {
            if (sSpkActive) {
                const auto& n = sNoteBuf[sNoteIdx++];
                M5.Speaker.tone(n.freq, n.durMs, 1); // Channel 1 so chimes mix with USB audio on channel 0
                sNextNoteMs = now + n.delayAfterMs;
            }
            xSemaphoreGive(sI2sMutex);
        }
    }
}

static void startAnimation(uint8_t animId) {
    sAnimIdx = 0;
    sNextAnimMs = millis();
    switch (animId) {
        case ANIM_NOD:
            sAnimBuf[0] = {0, 380, 500, 260};
            sAnimBuf[1] = {0, 120, 500, 260};
            sAnimBuf[2] = {0, 350, 500, 260};
            sAnimBuf[3] = {0, 220, 400, 300};
            sAnimCount = 4;
            break;
        case ANIM_SHAKE_NO:
            sAnimBuf[0] = {320, 220, 550, 280};
            sAnimBuf[1] = {-320, 220, 550, 280};
            sAnimBuf[2] = {220, 220, 550, 240};
            sAnimBuf[3] = {0, 220, 450, 300};
            sAnimCount = 4;
            break;
        case ANIM_WIGGLE:
            sAnimBuf[0] = {250, 350, 600, 250};
            sAnimBuf[1] = {-250, 150, 600, 250};
            sAnimBuf[2] = {200, 320, 600, 250};
            sAnimBuf[3] = {0, 220, 450, 300};
            sAnimCount = 4;
            break;
        case ANIM_PET:
            sAnimBuf[0] = {120, 360, 320, 380};
            sAnimBuf[1] = {-120, 360, 320, 380};
            sAnimBuf[2] = {0, 260, 300, 300};
            sAnimCount = 3;
            break;
        case ANIM_CURIOUS:
            sAnimBuf[0] = {260, 420, 420, 550};
            sAnimBuf[1] = {0, 220, 350, 300};
            sAnimCount = 2;
            break;
        default:
            sAnimCount = 0;
            break;
    }
}

static void updateAnimation(uint32_t now) {
    if (sAnimIdx < sAnimCount && now >= sNextAnimMs) {
        const auto& a = sAnimBuf[sAnimIdx++];
        M5StackChan.Motion.move(a.yaw, a.pitch, a.speed);
        sNextAnimMs = now + a.holdMs;
    }
}

// Manual pose-press detection (reads SCSCL absolute encoder while torque is auto-released at rest!)
static void setSpeech(const char* text, uint32_t durationMs = 3500);
static void setTemporaryMood(Expression expr, uint32_t durationMs);

static int16_t  sPoseBasePitch = 220;
static bool     sPoseBaseInit = false;
static uint32_t sPoseMoveQuietUntilMs = 0;
static uint32_t sPartyHornCooldownUntilMs = 0;

static void triggerPartyHorn(uint32_t now, bool bounceHead) {
    if (sScreenMode == 4 || sScreenMode == 5 || sScreenMode == 6) return; // Keep Camera / Video Call / 3D Globe quiet
    sPartyHornCooldownUntilMs = now + 2200;
    sSpkHoldUntilMs = now + 1000;
    sPartyHornPending = true;
    setTemporaryMood(EXPR_SURPRISED, 1500);
    setSpeech("TOOT!! Happy NYE!", 2200);
    sLedR = 255; sLedG = 200; sLedB = 45; sLedEffect = LED_RAINBOW;
    if (bounceHead) {
        int16_t curYaw = constrain(static_cast<int16_t>(M5StackChan.Motion.getCurrentXAngle()), -1280, 1280);
        int16_t targetPitch = constrain(static_cast<int16_t>(sPoseBasePitch + 120), 220, 560);
        M5StackChan.Motion.setAutoAngleSyncEnabled(true);
        M5StackChan.Motion.move(curYaw, targetPitch, 780);
        M5StackChan.Motion.setAutoAngleSyncEnabled(false);
        sPoseMoveQuietUntilMs = now + 900;
        sPoseBasePitch = targetPitch;
    }
}

static void updateManualPosePress(uint32_t now) {
    // Only sense manual head press-down when resting in Face/Viz/Combo/Xmas modes (never during Cam/Call/Globe/Sing/Joystick)
    if (sScreenMode == 4 || sScreenMode == 5 || sScreenMode == 6 || sBleSingMode || sJoyActive || sAnimIdx < sAnimCount) {
        sPoseMoveQuietUntilMs = now + 600;
        return;
    }
    static uint32_t lastPollMs = 0;
    if (now - lastPollMs < 125) return; // Gentle 8 Hz UART encoder poll
    lastPollMs = now;

    if (M5StackChan.Motion.isMoving()) {
        sPoseMoveQuietUntilMs = now + 450;
        return;
    }

    int16_t pitchNow = static_cast<int16_t>(M5StackChan.Motion.getCurrentYAngle());
    if (!sPoseBaseInit || now < sPoseMoveQuietUntilMs) {
        sPoseBasePitch = pitchNow;
        sPoseBaseInit = true;
        return;
    }

    // Detect gentle manual downward press (>= 10 deg drop from resting baseline!)
    if ((sPoseBasePitch - pitchNow) >= 100 && now >= sPartyHornCooldownUntilMs) {
        triggerPartyHorn(now, true);
        return;
    }

    // Track slow manual repositioning upwards or small adjustments cleanly
    if (abs(pitchNow - sPoseBasePitch) < 60 || pitchNow > sPoseBasePitch) {
        sPoseBasePitch = static_cast<int16_t>(sPoseBasePitch * 0.85f + pitchNow * 0.15f);
    }
}

static void updateJoystick() {
    if (!sJoyActive) return;
    uint32_t now = millis();

    // Safety deadman (signed wrap-safe delta so a packet timestamped >= loop's earlier millis() can NEVER underflow!)
    int32_t sinceCmdMs = static_cast<int32_t>(now - sJoyLastCmdMs);
    if (sinceCmdMs > 750) {
        sJoyActive = false;
        sJoyVx = 0;
        sJoyVy = 0;
        M5StackChan.Motion.move(static_cast<int16_t>(lroundf(sJoyYaw)),
                                static_cast<int16_t>(lroundf(sJoyPitch)), 780);
        sPoseMoveQuietUntilMs = now + 600;
        return;
    }

    // Pace at 40 ms (25 Hz) matching Absolute mode's proven cadence — avoids fighting M5StackChan's 50 Hz spring!
    int32_t dtMs = static_cast<int32_t>(now - sJoyLastTickMs);
    if (dtMs < 40) return;
    float dt = static_cast<float>(dtMs) * 0.001f;
    if (dt > 0.12f) dt = 0.12f;
    sJoyLastTickMs = now;

    // Crisp linear velocity with gentle 1-tick look-ahead so spring glides smoothly with zero lag or stutter
    float yawRate   = (static_cast<float>(sJoyVx) * 0.01f) * 680.0f;
    float pitchRate = (static_cast<float>(sJoyVy) * 0.01f) * 560.0f;

    sJoyYaw   = constrain(sJoyYaw + yawRate * dt, -1280.0f, 1280.0f);
    sJoyPitch = constrain(sJoyPitch + pitchRate * dt, 50.0f, 850.0f);

    float targetYaw   = constrain(sJoyYaw + yawRate * 0.04f, -1280.0f, 1280.0f);
    float targetPitch = constrain(sJoyPitch + pitchRate * 0.04f, 50.0f, 850.0f);

    M5StackChan.Motion.move(static_cast<int16_t>(lroundf(targetYaw)),
                            static_cast<int16_t>(lroundf(targetPitch)), 780);
}

static void hsvToRgb(uint8_t h, uint8_t s, uint8_t v, uint8_t& r, uint8_t& g, uint8_t& b) {
    uint8_t region = h / 43;
    uint8_t rem = (h - region * 43) * 6;
    uint8_t p = (v * (255 - s)) >> 8;
    uint8_t q = (v * (255 - ((s * rem) >> 8))) >> 8;
    uint8_t t = (v * (255 - ((s * (255 - rem)) >> 8))) >> 8;
    switch (region) {
        case 0:  r = v; g = t; b = p; break;
        case 1:  r = q; g = v; b = p; break;
        case 2:  r = p; g = v; b = t; break;
        case 3:  r = p; g = q; b = v; break;
        case 4:  r = t; g = p; b = v; break;
        default: r = v; g = p; b = q; break;
    }
}

static void updateLeds(uint32_t now) {
    if (sScreenMode == 4 || sScreenMode == 5 || sSecCam.ownsI2c() || sVideoCall.ownsI2c()) return;
    static uint32_t lastLedMs = 0;
    if (now - lastLedMs < 55) return;
    lastLedMs = now;

    // In Christmas Tree mode, keep body LEDs a calm medium-bright green,
    // smoothly glowing warm golden yellow whenever the star topper shines brightly!
    if (sScreenMode == 3 && sLedEffect != LED_OFF) {
        float sg = sXmas.starGlow();
        float t = (sg - 0.18f) / 0.65f;
        if (t < 0.0f) t = 0.0f;
        if (t > 1.0f) t = 1.0f;
        // Smoothstep curve for gentle, cozy green -> golden-yellow glow
        t = t * t * (3.0f - 2.0f * t);
        float breath = 0.90f + 0.10f * sinf(now * 0.0022f);
        float r = (16.0f  + (205.0f - 16.0f)  * t) * breath;
        float g = (115.0f + (165.0f - 115.0f) * t) * breath;
        float b = (30.0f  + (18.0f  - 30.0f)  * t) * breath;
        M5StackChan.showRgbColor(
            static_cast<uint8_t>(r),
            static_cast<uint8_t>(g),
            static_cast<uint8_t>(b));
        return;
    }

    // In Eye-Tracked 3D Snow Globe mode, show a cool icy-blue aura that brightens to aurora teal on eye lock!
    if (sScreenMode == 6 && sLedEffect != LED_OFF) {
        float breath = 0.80f + 0.20f * sinf(now * 0.0026f);
        if (sEyeGlobe.faceLocked()) {
            M5StackChan.showRgbColor(
                static_cast<uint8_t>(26.0f * breath),
                static_cast<uint8_t>(145.0f * breath),
                static_cast<uint8_t>(165.0f * breath));
        } else {
            M5StackChan.showRgbColor(
                static_cast<uint8_t>(16.0f * breath),
                static_cast<uint8_t>(52.0f * breath),
                static_cast<uint8_t>(128.0f * breath));
        }
        return;
    }

    if (sLedEffect == LED_OFF) {
        return;
    } else if (sLedEffect == LED_RAINBOW) {
        uint8_t baseHue = static_cast<uint8_t>((now / 20) & 0xFF);
        for (uint8_t i = 0; i < 12; ++i) {
            uint8_t r, g, b;
            hsvToRgb(baseHue + i * 21, 220, 90, r, g, b);
            M5StackChan.setRgbColor(i, r, g, b);
        }
        M5StackChan.refreshRgb();
    } else if (sLedEffect == LED_BREATHE) {
        float phase = 0.25f + 0.75f * (0.5f + 0.5f * sinf(now * 0.003f));
        M5StackChan.showRgbColor(
            static_cast<uint8_t>(sLedR * phase),
            static_cast<uint8_t>(sLedG * phase),
            static_cast<uint8_t>(sLedB * phase));
    }
}

static void setSpeech(const char* text, uint32_t durationMs) {
    strncpy(sFace.speech, text, sizeof(sFace.speech) - 1);
    sFace.speech[sizeof(sFace.speech) - 1] = '\0';
    sSpeechClearMs = (text[0] != '\0' && durationMs > 0) ? (millis() + durationMs) : 0;
}

static void setTemporaryMood(Expression expr, uint32_t durationMs) {
    sFace.expr = expr;
    sMoodRevertMs = millis() + durationMs;
}

// ============================================================================
// WebHID Command Processor
// ============================================================================
static void handleHidPacket(const OutPacket& pkt) {
    const uint8_t* d = pkt.data;
    uint8_t cmd = d[0];
    uint32_t now = millis();
    sLastInteractionMs = now;

    switch (cmd) {
        case CMD_SET_HEAD: {
            int16_t yaw   = constrain(read_i16(d + 1), -1280, 1280);
            int16_t pitch = constrain(read_i16(d + 3), 50, 850); // Safe 5..85 deg
            uint16_t spd  = constrain(read_u16(d + 5), 50, 1000);
            sAnimCount = 0;
            sJoyActive = false; sJoyVx = 0; sJoyVy = 0;
            sPoseMoveQuietUntilMs = now + 700;
            M5StackChan.Motion.move(yaw, pitch, spd);
            break;
        }
        case CMD_ROTATE_YAW: {
            int16_t vel = constrain(read_i16(d + 1), -1000, 1000);
            sAnimCount = 0;
            sJoyActive = false; sJoyVx = 0; sJoyVy = 0;
            sPoseMoveQuietUntilMs = now + 700;
            if (vel == 0) {
                M5StackChan.Motion.stop();
            } else {
                M5StackChan.Motion.rotateX(vel);
            }
            break;
        }
        case CMD_GO_HOME: {
            uint16_t spd = constrain(read_u16(d + 1), 50, 1000);
            sAnimCount = 0;
            sJoyActive = false; sJoyVx = 0; sJoyVy = 0;
            sPoseMoveQuietUntilMs = now + 900;
            M5StackChan.Motion.move(0, 220, spd);
            break;
        }
        case CMD_SET_EXPRESSION: {
            uint8_t e = d[1];
            if (e < EXPR_COUNT) sFace.expr = static_cast<Expression>(e);
            sManualMouthOpen = constrain(d[2], 0, 100) / 100.0f;
            sFace.mouthOpen = sManualMouthOpen;
            sFace.gazeX = constrain(static_cast<int8_t>(d[3]), -100, 100) / 100.0f;
            sFace.gazeY = constrain(static_cast<int8_t>(d[4]), -100, 100) / 100.0f;
            sManualMouthRound = (d[5] > 0) ? (constrain(d[5], 1, 100) / 100.0f) : 0.45f;
            sFace.mouthRound = sManualMouthRound;
            sMoodRevertMs = 0; // Manual expression sticks
            break;
        }
        case CMD_SET_ALL_LEDS: {
            sLedR = d[1];
            sLedG = d[2];
            sLedB = d[3];
            sLedEffect = d[4];
            if (sScreenMode == 4) {
                sSecCam.setLedColor(sLedR, sLedG, sLedB, sLedEffect != LED_OFF);
            } else if (sScreenMode == 5) {
                sVideoCall.setLedColor(sLedR, sLedG, sLedB, sLedEffect != LED_OFF);
            } else if (sLedEffect == LED_OFF) {
                M5StackChan.showRgbColor(0, 0, 0);
            } else if (sLedEffect == LED_SOLID) {
                M5StackChan.showRgbColor(sLedR, sLedG, sLedB);
            }
            break;
        }
        case CMD_SET_ONE_LED: {
            if (sSecCam.ownsI2c() || sVideoCall.ownsI2c()) break;
            uint8_t idx = d[1];
            if (idx < 12) {
                sLedEffect = LED_SOLID;
                M5StackChan.setRgbColor(idx, d[2], d[3], d[4]);
                M5StackChan.refreshRgb();
            }
            break;
        }
        case CMD_PLAY_SOUND: {
            if (sScreenMode == 4 || sScreenMode == 5) break;
            uint16_t freq = read_u16(d + 1);
            uint16_t dur  = read_u16(d + 3);
            uint8_t preset = d[5];
            if (sAudioSrcPref != AUDIO_SRC_MIC) {
                sSpkHoldUntilMs = now + 900; // Briefly hand I2S to Speaker so explicit chime plays
            }
            playSoundPreset(preset, freq, dur);
            break;
        }
        case CMD_SET_PET_MODE: {
            sPetMode = (d[1] != 0);
            sFace.petMode = sPetMode;
            setSpeech(sPetMode ? "Pet mode ON!" : "Manual WebHID", 2000);
            break;
        }
        case CMD_SET_SPEECH: {
            uint8_t len = d[1];
            if (len > 29) len = 29;
            char buf[30] = {0};
            memcpy(buf, d + 2, len);
            buf[len] = '\0';
            setSpeech(buf, len > 0 ? 5000 : 0);
            break;
        }
        case CMD_SET_TORQUE: {
            sTorqueOn = (d[1] != 0);
            M5StackChan.Motion.setTorqueEnabled(sTorqueOn);
            break;
        }
        case CMD_PLAY_ANIM: {
            if (sScreenMode == 4 || sScreenMode == 5) break; // Security Cam & Video Call: manual servo control only
            startAnimation(d[1]);
            break;
        }
        case CMD_SET_BEEP_VOL: {
            sBeepVolPct = constrain(d[1], 0, 100);
            if (sI2sMutex && xSemaphoreTake(sI2sMutex, 0) == pdTRUE) {
                if (sSpkActive) {
                    M5.Speaker.setChannelVolume(1, static_cast<uint8_t>((sBeepVolPct * 255) / 100));
                }
                xSemaphoreGive(sI2sMutex);
            }
            break;
        }
        case CMD_BEAT_PULSE: {
            bool isDownbeat      = (d[1] != 0);
            uint8_t strength     = constrain(d[2], 20, 100);
            uint8_t style        = d[3];
            uint8_t beatInBar    = d[4];
            uint8_t beatsPerBar  = d[5]; // 0 = meter not locked yet (nod facing forward)
            sBeatStep++;

            // Notify Christmas Tree beat-chase lights (Red -> Green -> Yellow -> Blue -> Red!)
            sXmas.onBeat(isDownbeat, beatInBar, beatsPerBar, now);

            // In Christmas Tree, Security Cam, Video Call, or 3D Snow Globe mode, skip beat servo movement
            if (sScreenMode == 3 || sScreenMode == 4 || sScreenMode == 5 || sScreenMode == 6) {
                sAnimCount = 0;
                break;
            }

            // Subtle target yaw:
            // - While beatsPerBar < 2 (or Head Bob style): face straight forward (yaw = 0)
            // - Once 2 full measures are locked: sweep left (+yaw) on beat 0 to right (-yaw) on last beat
            int16_t targetYaw = 0;
            if (style != 0 && beatsPerBar >= 2) {
                uint8_t clampedBeat = (beatInBar < beatsPerBar) ? beatInBar : (beatsPerBar - 1);
                float frac = static_cast<float>(clampedBeat) / static_cast<float>(beatsPerBar - 1);
                int16_t maxYaw = (style == 2) ? 260 : 170; // ±17° subtle sweep (or ±26° party)
                targetYaw = static_cast<int16_t>(lroundf(maxYaw * (1.0f - 2.0f * frac)));
            }

            // Subtle head nod (gentle dip + smooth rebound)
            int16_t dipPitch, upPitch;
            uint16_t dipSpd, upSpd;
            if (style == 2) {
                // Party: slightly livelier, still controlled
                dipPitch = isDownbeat ? 175 : 200;
                upPitch  = isDownbeat ? 290 : 265;
                dipSpd   = 650;
                upSpd    = 560;
            } else {
                // Subtle groove (~4.5° regular beat, ~7° downbeat)
                (void)strength;
                dipPitch = isDownbeat ? 198 : 212;
                upPitch  = isDownbeat ? 268 : 254;
                dipSpd   = 520;
                upSpd    = 460;
            }

            sAnimIdx = 0;
            sNextAnimMs = now;
            sAnimBuf[0] = {targetYaw, dipPitch, dipSpd, 130};
            sAnimBuf[1] = {targetYaw, upPitch,  upSpd,  160};
            sAnimCount = 2;

            // Beat-synced LED pulse & happy eyes on downbeat
            if (isDownbeat) {
                sLedR = 255; sLedG = 60; sLedB = 180; sLedEffect = LED_SOLID;
                M5StackChan.showRgbColor(255, 60, 180);
                setTemporaryMood(EXPR_HAPPY, 900);
            } else {
                uint8_t r, g, b;
                hsvToRgb(static_cast<uint8_t>((sBeatStep * 37) & 0xFF), 220, 110, r, g, b);
                sLedR = r; sLedG = g; sLedB = b; sLedEffect = LED_SOLID;
                M5StackChan.showRgbColor(r, g, b);
            }
            break;
        }
        case CMD_SET_SCREEN_MODE: {
            uint8_t m = d[1] % 7;
            uint8_t prev = sScreenMode;
            sScreenMode = m;
            if (prev == 4 && m != 4) sSecCam.setActive(false);
            if (prev == 5 && m != 5) sVideoCall.setActive(false);
            if (prev == 6 && m != 6) sEyeGlobe.setActive(false);
            if (sScreenMode == 4) {
                sAnimCount = 0;
                sNoteIdx = sNoteCount;
                sBleAudioStream = false;
                sSecCam.setActive(true);
            } else if (sScreenMode == 5) {
                sAnimCount = 0;
                sNoteIdx = sNoteCount;
                sBleAudioStream = false;
                sVideoCall.setActive(true);
            } else if (sScreenMode == 6) {
                sAnimCount = 0;
                sNoteIdx = sNoteCount;
                sBleAudioStream = false;
                sEyeGlobe.setActive(true);
            } else {
                if (sScreenMode == 1) {
                    sViz.enterVisualizerMode();
                } else if (sScreenMode == 3) {
                    sXmas.enterXmasMode();
                }
            }
            break;
        }
        case CMD_SET_AUDIO_SRC: {
            sAudioSrcPref = d[1] % 3;
            sSpkHoldUntilMs = 0;
            break;
        }
        case CMD_SET_BLE_AUDIO: {
            if (sScreenMode == 4 || sScreenMode == 5) {
                sBleAudioStream = false;
                break;
            }
            sBleAudioStream = (d[1] != 0);
            sBleAudioFifoLen = 0;
            sBleAudioSeq = 0;
            sAdpcmEnc.reset();
            break;
        }
        case CMD_SET_SEC_CAM: {
            bool camOn    = (d[1] != 0);
            bool ledsOn   = (d[2] != 0);
            bool screenOn = (d[3] != 0);
            uint8_t res   = d[4];
            uint8_t qual  = d[5];
            uint8_t ori   = d[6];
            sLedEffect = ledsOn ? LED_SOLID : LED_OFF;
            sSecCam.configure(camOn, ledsOn, screenOn, res, qual, ori);
            break;
        }
        case CMD_SET_CALL_CFG: {
            bool camOn    = (d[1] != 0);
            bool micOn    = (d[2] != 0);
            uint8_t spkV  = d[3];
            bool ledsOn   = (d[4] != 0);
            uint8_t qual  = d[5];
            uint8_t flags = d[6];
            sLedEffect = ledsOn ? LED_SOLID : LED_OFF;
            sVideoCall.configure(camOn, micOn, spkV, ledsOn, qual, flags);
            break;
        }
        case CMD_SET_SING_MODE: {
            bool en = (d[1] != 0);
            uint8_t vol = (d[2] > 0) ? constrain(d[2], 0, 100) : sBleSingVolPct;
            bool sparkle = (d[3] != 0);
            sBleSingMode = en;
            sBleSingVolPct = vol;
            sSingSparkle = en && sparkle;
            sFace.singingSparkle = sSingSparkle;
            if (en) {
                sBleAudioStream = false;
                sLastBleMusicMs = now;
                sBleMusicReadSlot = sBleMusicWriteSlot;
                if (sScreenMode == 4) sSecCam.setActive(false);
                if (sScreenMode == 5) sVideoCall.setActive(false);
                if (sScreenMode == 6) sEyeGlobe.setActive(false);
                if (sScreenMode != 0 && sScreenMode != 2) sScreenMode = 0; // Show singing face!
            } else {
                sFace.mouthOpen = 0.0f;
                sManualMouthOpen = 0.0f;
                sBleMusicReadSlot = sBleMusicWriteSlot;
            }
            if (sI2sMutex && xSemaphoreTake(sI2sMutex, 0) == pdTRUE) {
                if (sSpkActive) {
                    M5.Speaker.setChannelVolume(0, static_cast<uint8_t>((sBleSingVolPct * 255) / 100));
                }
                xSemaphoreGive(sI2sMutex);
            }
            break;
        }
        case CMD_JOY_VEL: {
            int8_t vx = constrain(static_cast<int8_t>(d[1]), -100, 100);
            int8_t vy = constrain(static_cast<int8_t>(d[2]), -100, 100);
            sAnimCount = 0;
            if (vx == 0 && vy == 0) {
                if (sJoyActive) {
                    sJoyActive = false;
                    sJoyVx = 0;
                    sJoyVy = 0;
                    sPoseMoveQuietUntilMs = now + 600;
                    M5StackChan.Motion.move(static_cast<int16_t>(lroundf(sJoyYaw)),
                                            static_cast<int16_t>(lroundf(sJoyPitch)), 780);
                }
            } else {
                bool starting = !sJoyActive;
                if (starting) {
                    auto ang = M5StackChan.Motion.getCurrentAngles();
                    sJoyYaw   = constrain(static_cast<float>(ang.x), -1280.0f, 1280.0f);
                    sJoyPitch = constrain(static_cast<float>(ang.y), 50.0f, 850.0f);
                    sJoyLastTickMs = now;
                }
                sJoyVx = vx;
                sJoyVy = vy;
                sJoyLastCmdMs = now;
                sJoyActive = true;
                if (starting) {
                    // Kick off movement immediately without teleporting/resetting the spring state!
                    float yawRate   = (static_cast<float>(vx) * 0.01f) * 680.0f;
                    float pitchRate = (static_cast<float>(vy) * 0.01f) * 560.0f;
                    sJoyYaw   = constrain(sJoyYaw + yawRate * 0.04f, -1280.0f, 1280.0f);
                    sJoyPitch = constrain(sJoyPitch + pitchRate * 0.04f, 50.0f, 850.0f);
                    M5StackChan.Motion.move(static_cast<int16_t>(lroundf(sJoyYaw)),
                                            static_cast<int16_t>(lroundf(sJoyPitch)), 780);
                }
            }
            break;
        }
        case CMD_PARTY_HORN: {
            triggerPartyHorn(now, false);
            break;
        }
        case CMD_SET_GLOBE_CFG: {
            uint8_t flags = d[1];
            bool showPip  = (flags & 1) != 0;
            bool flipX    = (flags & 2) != 0;
            uint8_t expM  = (flags >> 2) & 0x03;
            uint8_t gain  = (d[2] >= 40 && d[2] <= 250) ? d[2] : sEyeGlobe.depthGainPct();
            bool shakeNow = (d[3] != 0);
            sEyeGlobe.configure(showPip, flipX, gain, expM);
            if (shakeNow) {
                sEyeGlobe.triggerShake(1.15f);
            }
            break;
        }
        case CMD_SET_GLOBE_CAL: {
            uint8_t action = d[1];
            if (action == 1) {
                sEyeGlobe.calibrateCenterNow();
            } else if (action == 2) {
                sEyeGlobe.resetCalibration();
            } else {
                float offX = static_cast<float>(read_i16(d + 2)) * 0.01f;
                float offY = static_cast<float>(read_i16(d + 4)) * 0.01f;
                uint8_t fovPct = (d[6] >= 60 && d[6] <= 160) ? d[6] : 100;
                sEyeGlobe.setCalibration(offX, offY, fovPct);
            }
            break;
        }
        case CMD_CALIBRATE_SERVOS: {
            uint8_t action = d[1];
            sAnimCount = 0;
            sJoyActive = false; sJoyVx = 0; sJoyVy = 0;
            if (action == 0) {
                // Step 1: Release servo torque so user can gently pose head facing straight & completely level (0°/0°)
                sPoseMoveQuietUntilMs = now + 30000;
                sTorqueOn = false;
                M5StackChan.Motion.setTorqueEnabled(false);
                setSpeech("Pose level -> Tap Set Zero", 8000);
            } else if (action == 1) {
                // Step 2: Save current physical yaw & pitch encoder positions as 0°/0° in NVS ("servo"), then move to Home!
                M5StackChan.Motion.setCurrentPostionAsHome();
                sTorqueOn = true;
                M5StackChan.Motion.setTorqueEnabled(true);
                M5StackChan.Motion.setAutoAngleSyncEnabled(true);
                M5StackChan.Motion.move(0, 220, 400);
                M5StackChan.Motion.setAutoAngleSyncEnabled(false);
                sPoseBasePitch = 220;
                sPoseBaseInit = true;
                sPoseMoveQuietUntilMs = now + 1500;
                playSoundPreset(SND_HAPPY);
                setSpeech("Servos Calibrated!", 3000);
            } else if (action == 2) {
                // Erase NVS "servo" namespace so M5StackChan restores factory default zero_pos (460/620) on reboot
                nvs_handle_t h = 0;
                if (nvs_open("servo", NVS_READWRITE, &h) == ESP_OK) {
                    nvs_erase_all(h);
                    nvs_commit(h);
                    nvs_close(h);
                }
                setSpeech("Resetting Servo Zero...", 1500);
                delay(250);
                ESP.restart();
            }
            break;
        }
        case CMD_SPHERE_CAPTURE: {
            uint8_t action  = d[1];
            uint8_t qual    = (d[2] >= 10 && d[2] <= 95) ? d[2] : 88;
            uint8_t expMode = d[3] & 0x03;
            uint8_t aeAct   = d[4];
            if (action == 0) {
                sSecCam.setSphereTriggerMode(false, qual, expMode);
            } else if (action == 1) {
                // Enter full-VGA triggered Photosphere capture mode cleanly (stopping audio/other cams)
                if (sScreenMode == 5) sVideoCall.setActive(false);
                if (sScreenMode == 6) sEyeGlobe.setActive(false);
                sBleSingMode = false;
                sBleAudioStream = false;
                sAnimCount = 0;
                sJoyActive = false; sJoyVx = 0; sJoyVy = 0;
                sScreenMode = 4;
                sSecCam.setActive(true);
                sSecCam.setSphereTriggerMode(true, qual, expMode);
            } else if (action == 2) {
                // Capture 1 high-quality VGA photo with exact live servo angles & IMU readings!
                if (sScreenMode != 4) {
                    if (sScreenMode == 5) sVideoCall.setActive(false);
                    if (sScreenMode == 6) sEyeGlobe.setActive(false);
                    sScreenMode = 4;
                    sSecCam.setActive(true);
                }
                auto ang = M5StackChan.Motion.getCurrentAngles();
                sSecCam.requestSphereShot(
                    qual, aeAct,
                    static_cast<int16_t>(ang.x),
                    static_cast<int16_t>(ang.y),
                    static_cast<int16_t>(sAxF * 1000.0f),
                    static_cast<int16_t>(sAyF * 1000.0f),
                    static_cast<int16_t>(sAzF * 1000.0f));
            }
            break;
        }
        case CMD_ENTER_BOOT: {
            if (d[1] == 0xB0 && d[2] == 0x07) {
                if (sSecCam.isCamRunning()) sSecCam.pauseForOta();
                if (sVideoCall.isActive()) sVideoCall.pauseForOta();
                if (sEyeGlobe.isActive()) sEyeGlobe.pauseForOta();
                setSpeech("Download Mode...", 0);
                sFace.nowMs = millis();
                sAvatar.draw(sFace);
                delay(150);
                usb_persist_restart(RESTART_BOOTLOADER);
            }
            break;
        }
        default:
            break;
    }
}

// ============================================================================
// Local Pet Behaviors (Touch, Shake, Proximity, Idle)
// ============================================================================
static void updatePetBehaviors(uint32_t now) {
    if (sScreenMode == 4 || sScreenMode == 5 || sSecCam.ownsI2c() || sVideoCall.ownsI2c()) return;
    auto& ts = M5StackChan.TouchSensor;

    // 1. Top 3-zone capacitive touch gestures
    if (ts.wasSwipedForward() || ts.wasSwipedBackward()) {
        sLatchedGesture = ts.wasSwipedForward() ? 2 : 3;
        sGestureLatchUntilMs = now + 600;
        sLastInteractionMs = now;
        if (sScreenMode == 6) {
            sEyeGlobe.triggerShake(1.1f);
        } else if (sPetMode && sScreenMode != 3) {
            if (sFace.affection < 100) sFace.affection = min<uint8_t>(100, sFace.affection + 5);
            setTemporaryMood(EXPR_LOVE, 3500);
            sLedR = 255; sLedG = 80; sLedB = 140; sLedEffect = LED_BREATHE;
            playSoundPreset(SND_PURR);
            startAnimation(ANIM_PET);
            setSpeech("Hehe, thanks!", 2800);
        }
    } else if (ts.wasClicked()) {
        sLatchedGesture = 1;
        sGestureLatchUntilMs = now + 600;
        sLastInteractionMs = now;
        if (sScreenMode == 6) {
            sEyeGlobe.triggerShake(0.95f);
        } else if (sPetMode && sScreenMode != 3) {
            if (sFace.affection < 100) sFace.affection = min<uint8_t>(100, sFace.affection + 2);
            setTemporaryMood(EXPR_HAPPY, 2500);
            sLedR = 255; sLedG = 190; sLedB = 60; sLedEffect = LED_BREATHE;
            playSoundPreset(SND_HAPPY);
            startAnimation(ANIM_NOD);
            setSpeech("Hi there!", 2200);
        }
    }

    if (now > sGestureLatchUntilMs) {
        sLatchedGesture = 0;
    }

    // 2. Screen touch -> tap top bar (y < 32) cycles Face / 60Hz Viz / Combo / Xmas / 3D Snow Globe!
    if (M5.Touch.getCount() > 0) {
        auto t = M5.Touch.getDetail(0);
        sScreenTouched = true;
        sScreenX = t.x;
        sScreenY = t.y;
        sLastInteractionMs = now;
        if (t.wasPressed() && t.y < 32) {
            uint8_t prev = sScreenMode;
            if (sScreenMode == 3) {
                sScreenMode = 6;
            } else if (sScreenMode == 6) {
                sScreenMode = 0;
            } else {
                sScreenMode = (sScreenMode + 1) % 4;
            }
            if (prev == 6 && sScreenMode != 6) sEyeGlobe.setActive(false);
            if (sScreenMode == 1) {
                sViz.enterVisualizerMode();
            } else if (sScreenMode == 3) {
                sXmas.enterXmasMode();
            } else if (sScreenMode == 6) {
                sAnimCount = 0;
                sNoteIdx = sNoteCount;
                sBleAudioStream = false;
                sEyeGlobe.setActive(true);
            }
            if (sScreenMode != 6) {
                playSoundPreset(SND_TONE, 740, 40);
            }
        } else if (sScreenMode == 6) {
            if (t.wasPressed()) {
                sEyeGlobe.togglePip();
            }
        } else if (sPetMode && sScreenMode != 1 && sScreenMode != 3) {
            sFace.gazeX = constrain((t.x - 160.0f) / 140.0f, -1.0f, 1.0f);
            sFace.gazeY = constrain((t.y - 120.0f) / 100.0f, -1.0f, 1.0f);
            if (t.wasPressed()) {
                setTemporaryMood(EXPR_HAPPY, 1800);
                playSoundPreset(SND_TONE, 880, 50);
            }
        }
    } else {
        sScreenTouched = false;
        sScreenX = -1;
        sScreenY = -1;
    }

    // 3. IMU accel + gyro read (60 Hz) & shake detection
    static uint32_t lastImuUs = 0;
    if (micros() - lastImuUs >= 15000u) {
        lastImuUs = micros();
        float ax = 0, ay = 0, az = 1.0f;
        if (M5.Imu.getAccel(&ax, &ay, &az)) {
            sAxF = ax; sAyF = ay; sAzF = az;
            sAxMg = static_cast<int16_t>(ax * 1000.0f);
            sAyMg = static_cast<int16_t>(ay * 1000.0f);
            sAzMg = static_cast<int16_t>(az * 1000.0f);
            float gx = 0, gy = 0, gz = 0;
            if (M5.Imu.getGyro(&gx, &gy, &gz)) {
                sGxF = gx; sGyF = gy; sGzF = gz;
            }
            float mag = sqrtf(ax * ax + ay * ay + az * az);
            if (fabsf(mag - 1.0f) > 0.85f && now > sShakeUntilMs) {
                sShakeUntilMs = now + 2600;
                sLastInteractionMs = now;
                if (sPetMode && sScreenMode != 3 && sScreenMode != 6) {
                    setTemporaryMood(EXPR_DIZZY, 2800);
                    sLedEffect = LED_RAINBOW;
                    playSoundPreset(SND_SURPRISED);
                    setSpeech("Whoa, dizzy!!", 2600);
                }
            }
        }
    }

    // 4. Proximity wave detection (LTR-553) with auto-baseline, hysteresis & cooldown
    static uint32_t lastProxMs = 0;
    if (now - lastProxMs >= 100) {
        lastProxMs = now;
        sProxRaw = ltr553::readPs();
        if (!sProxCalibrated) {
            if (now > 1000) {
                sProxBaseline = static_cast<float>(sProxRaw);
                sProxCalibrated = true;
            }
        } else {
            float delta = static_cast<float>(sProxRaw) - sProxBaseline;
            // Track slow ambient/crosstalk drift only when clearly not near
            if (!sProxWasNear && delta < 120.0f) {
                sProxBaseline = sProxBaseline * 0.96f + static_cast<float>(sProxRaw) * 0.04f;
            }
            bool isNear = sProxWasNear ? (delta > 120.0f) : (delta > 280.0f);
            if (isNear && !sProxWasNear && sPetMode && sScreenMode != 3 && sScreenMode != 6 && now >= sProxCooldownUntilMs) {
                sProxCooldownUntilMs = now + 6000;
                sLastInteractionMs = now;
                if (sFace.expr == EXPR_SLEEPY || sFace.expr == EXPR_NEUTRAL) {
                    setTemporaryMood(EXPR_SURPRISED, 2000);
                    sLedR = 60; sLedG = 220; sLedB = 255; sLedEffect = LED_BREATHE;
                    playSoundPreset(SND_SURPRISED);
                    startAnimation(ANIM_CURIOUS);
                    setSpeech("Ooh, hello!", 2000);
                }
            }
            sProxWasNear = isNear;
        }
    }

    // 5. Periodic mood revert, sleepiness, blinking & idle glances
    if (sMoodRevertMs > 0 && now >= sMoodRevertMs) {
        sMoodRevertMs = 0;
        sFace.expr = EXPR_NEUTRAL;
        sLedR = 40; sLedG = 140; sLedB = 255; sLedEffect = LED_BREATHE;
    }
    if (sSpeechClearMs > 0 && now >= sSpeechClearMs) {
        sSpeechClearMs = 0;
        sFace.speech[0] = '\0';
    }

    if (sPetMode && sScreenMode != 3 && sScreenMode != 6) {
        // Get sleepy after 45s idle (signed wrap-safe delta prevents underflow)
        if (static_cast<int32_t>(now - sLastInteractionMs) > 45000 && sFace.expr == EXPR_NEUTRAL) {
            sFace.expr = EXPR_SLEEPY;
            sLedR = 25; sLedG = 35; sLedB = 90; sLedEffect = LED_BREATHE;
            M5StackChan.Motion.move(0, 100, 200);
        }

        // Gentle idle glances when neutral
        if (sFace.expr == EXPR_NEUTRAL && !sScreenTouched && now >= sNextIdleGlanceMs) {
            sNextIdleGlanceMs = now + 2800 + (esp_random() % 3500);
            sFace.gazeX = (static_cast<int>(esp_random() % 120) - 60) / 100.0f;
            sFace.gazeY = (static_cast<int>(esp_random() % 80) - 40) / 100.0f;
        }
    }

    // Natural blinking
    if (sBlinkStartMs == 0 && now >= sNextBlinkMs) {
        sBlinkStartMs = now;
    }
    if (sBlinkStartMs > 0) {
        uint32_t dt = now - sBlinkStartMs;
        if (dt < 75) {
            sFace.blinkOpen = 1.0f - (dt / 75.0f);
        } else if (dt < 150) {
            sFace.blinkOpen = (dt - 75) / 75.0f;
        } else {
            sFace.blinkOpen = 1.0f;
            sBlinkStartMs = 0;
            sNextBlinkMs = now + 2200 + (esp_random() % 3600);
        }
    }

    sFace.breath = sinf(now * 0.0024f);
}

// ============================================================================
// Telemetry Sender (StackChan -> Browser over WebHID Input Report ID 2)
// ============================================================================
static void sendHidTelemetry(uint32_t now) {
    static uint32_t lastTxMs = 0;
    if (now - lastTxMs < 66) return; // ~15 Hz

    const bool hidActive    = (bool)USB && sWebHid.ready();
    const bool vendorActive = sVendorPeerActive && sVendor.mounted();
    static uint32_t lastBleTxMs = 0;
    const bool bleCamBusy   = (sScreenMode == 4 && sSecCam.isCamRunning()) || (sScreenMode == 5) || sBleSingMode;
    const bool bleDue       = !sBleOta.active() && !sBleAudioStream && !bleCamBusy &&
                              sBleSerial.isConnected() && (now - lastBleTxMs >= 100);

    // Skip expensive blocking UART servo reads when no telemetry transport is active/due!
    if (!hidActive && !vendorActive && !bleDue) return;
    lastTxMs = now;

    // Sample slower sensors every ~500 ms (skip I2C reads while GC0308 camera owns I2C)
    static uint32_t lastSlowMs = 0;
    if (!sSecCam.ownsI2c() && !sVideoCall.ownsI2c() && (now - lastSlowMs >= 500)) {
        lastSlowMs = now;
        sBattMv = static_cast<uint16_t>(M5StackChan.getBatteryVoltage() * 1000.0f);
        sBattMa = static_cast<int16_t>(M5StackChan.getBatteryCurrent() * 1000.0f);
    }

    sYawNow   = static_cast<int16_t>(M5StackChan.Motion.getCurrentXAngle());
    sPitchNow = static_cast<int16_t>(M5StackChan.Motion.getCurrentYAngle());

    const auto& ti = M5StackChan.TouchSensor.getIntensities();
    uint8_t flags = 0;
    if (sPetMode)                      flags |= FLAG_PET_MODE;
    if (sTorqueOn)                     flags |= FLAG_TORQUE_ON;
    if (M5StackChan.Motion.isMoving()) flags |= FLAG_IS_MOVING;
    if (sScreenTouched)                flags |= FLAG_SCREEN_TOUCHED;
    if (sProxWasNear)                  flags |= FLAG_PROX_NEAR;
    if (now < sShakeUntilMs)           flags |= FLAG_SHAKE_DETECTED;
    if (sWebHid.ready())               flags |= FLAG_HID_READY;

    uint8_t p[kPayloadSize] = {0};
    p[0] = sSeq++;
    p[1] = flags;
    p[2] = static_cast<uint8_t>(sFace.expr);
    p[3] = sFace.affection;
    write_i16(p + 4, sYawNow);
    write_i16(p + 6, sPitchNow);
    p[8]  = ti[0];
    p[9]  = ti[1];
    p[10] = ti[2];
    p[11] = sLatchedGesture;
    write_u16(p + 12, sProxRaw);
    write_i16(p + 14, sAxMg);
    write_i16(p + 16, sAyMg);
    write_i16(p + 18, sAzMg);
    write_u16(p + 20, sBattMv);
    write_i16(p + 22, sBattMa);
    write_i16(p + 24, sScreenX);
    write_i16(p + 26, sScreenY);
    p[28] = sLedEffect;
    write_u16(p + 29, static_cast<uint16_t>(now / 1000));

    if (hidActive) {
        sWebHid.sendTelemetry(p);
    }

    // Also stream over WebUSB Vendor (cls=0xFF) once a WebUSB host has connected
    if (vendorActive) {
        uint8_t frame[1 + kPayloadSize];
        frame[0] = kVendorMagic;
        memcpy(frame + 1, p, kPayloadSize);
        if (sVendor.write(frame, sizeof(frame)) == sizeof(frame)) {
            sVendor.flush();
        }
    }

    // Also stream over BLE NUS serial at ~10 Hz when due
    if (bleDue) {
        lastBleTxMs = now;
        uint8_t frame[1 + kPayloadSize];
        frame[0] = kVendorMagic;
        memcpy(frame + 1, p, kPayloadSize);
        sBleSerial.write(frame, sizeof(frame));
    }
}

static void onBleMusicAudioPacket(const uint8_t* pkt207, uint32_t now) {
    if (!sBleMusicRing) {
        sBleMusicRing = static_cast<int16_t*>(ps_malloc(kBleMusicRingSlots * kBleMusicSamples * sizeof(int16_t)));
        if (!sBleMusicRing) return;
    }
    uint32_t w = sBleMusicWriteSlot;
    uint32_t r = sBleMusicReadSlot;
    // Keep ring bounded (~350 ms max cushion) so lip-sync stays tightly locked
    if ((w - r) >= (kBleMusicRingSlots - 2)) {
        sBleMusicReadSlot = w - (kBleMusicRingSlots - 4);
    }
    int16_t* dst = sBleMusicRing + (w % kBleMusicRingSlots) * kBleMusicSamples;
    ImaAdpcmEncoder::decodePacket(pkt207, kBleMusicPayloadBytes, dst);
    sBleMusicWriteSlot = w + 1;
    sLastBleMusicMs = now;
}

static void pollBleSerial(uint32_t now) {
    enum BleRxMode : uint8_t {
        RX_IDLE = 0,
        RX_CTRL,
        RX_CALL_AUD_M1,
        RX_CALL_AUD_BODY,
        RX_MUS_AUD_M1,
        RX_MUS_AUD_BODY,
        RX_PH_VID_M1,
        RX_PH_VID_HDR,
        RX_PH_VID_DATA
    };
    static BleRxMode rxMode = RX_IDLE;
    static uint32_t  rxLastMs = 0;
    static uint8_t   rxCtrlBuf[1 + kPayloadSize];
    static uint8_t   rxCallAudBuf[VideoCallController::kAudioPacketBytes];
    static uint8_t   rxMusAudBuf[kBleMusicPacketBytes];
    static uint8_t   rxVidHdr[9];
    static uint8_t   rxVidData[244];
    static uint16_t  rxVidTotal = 0;
    static uint16_t  rxVidOff = 0;
    static uint16_t  rxVidChunk = 0;
    static size_t    rxPos = 0;

    if (rxMode != RX_IDLE && (now - rxLastMs > 350)) {
        rxMode = RX_IDLE;
        rxPos = 0;
    }

    while (sBleSerial.available() > 0) {
        int b = sBleSerial.read();
        if (b < 0) break;
        uint8_t byteVal = static_cast<uint8_t>(b);
        rxLastMs = now;

        // Route OTA packets (0x4F) or any bytes while an OTA frame or session is active
        if (rxMode == RX_IDLE && (sBleOta.wantsBytes(now) || byteVal == BleOtaReceiver::kMagic)) {
            // Immediately stop camera/AI tasks BEFORE BleOtaReceiver ACKs OTA_BEGIN so Core 0 & I2C are 100% idle!
            if (sEyeGlobe.isActive())  sEyeGlobe.pauseForOta();
            if (sSecCam.isActive())    sSecCam.pauseForOta();
            if (sVideoCall.isActive()) sVideoCall.pauseForOta();
            if (sBleOta.feedByte(byteVal, now)) continue;
        }

        switch (rxMode) {
            case RX_IDLE:
                if (byteVal == kVendorMagic) {
                    rxCtrlBuf[0] = byteVal;
                    rxPos = 1;
                    rxMode = RX_CTRL;
                } else if (byteVal == VideoCallController::kAudioMagic0) {
                    rxCallAudBuf[0] = byteVal;
                    rxPos = 1;
                    rxMode = RX_CALL_AUD_M1;
                } else if (byteVal == kBleMusicMagic0) {
                    rxMusAudBuf[0] = byteVal;
                    rxPos = 1;
                    rxMode = RX_MUS_AUD_M1;
                } else if (byteVal == VideoCallController::kInVidMagic0) {
                    rxVidHdr[0] = byteVal;
                    rxPos = 1;
                    rxMode = RX_PH_VID_M1;
                }
                break;

            case RX_CTRL:
                rxCtrlBuf[rxPos++] = byteVal;
                if (rxPos == sizeof(rxCtrlBuf)) {
                    OutPacket pkt{};
                    memcpy(pkt.data, rxCtrlBuf + 1, kPayloadSize);
                    rxPos = 0;
                    rxMode = RX_IDLE;
                    if (pkt.data[0] != 0x00) {
                        handleHidPacket(pkt);
                    }
                }
                break;

            case RX_CALL_AUD_M1:
                if (byteVal == VideoCallController::kAudioMagic1) {
                    rxCallAudBuf[1] = byteVal;
                    rxPos = 2;
                    rxMode = RX_CALL_AUD_BODY;
                } else {
                    rxMode = RX_IDLE;
                    rxPos = 0;
                }
                break;

            case RX_CALL_AUD_BODY:
                rxCallAudBuf[rxPos++] = byteVal;
                if (rxPos == sizeof(rxCallAudBuf)) {
                    sVideoCall.onRxAudioPacket(rxCallAudBuf);
                    rxPos = 0;
                    rxMode = RX_IDLE;
                }
                break;

            case RX_MUS_AUD_M1:
                if (byteVal == kBleMusicMagic1) {
                    rxMusAudBuf[1] = byteVal;
                    rxPos = 2;
                    rxMode = RX_MUS_AUD_BODY;
                } else {
                    rxMode = RX_IDLE;
                    rxPos = 0;
                }
                break;

            case RX_MUS_AUD_BODY:
                rxMusAudBuf[rxPos++] = byteVal;
                if (rxPos == sizeof(rxMusAudBuf)) {
                    onBleMusicAudioPacket(rxMusAudBuf, now);
                    rxPos = 0;
                    rxMode = RX_IDLE;
                }
                break;

            case RX_PH_VID_M1:
                if (byteVal == VideoCallController::kInVidMagic1) {
                    rxVidHdr[1] = byteVal;
                    rxPos = 2;
                    rxMode = RX_PH_VID_HDR;
                } else {
                    rxMode = RX_IDLE;
                    rxPos = 0;
                }
                break;

            case RX_PH_VID_HDR:
                rxVidHdr[rxPos++] = byteVal;
                if (rxPos == 9) {
                    rxVidTotal = static_cast<uint16_t>(rxVidHdr[3] | (static_cast<uint16_t>(rxVidHdr[4]) << 8));
                    rxVidOff   = static_cast<uint16_t>(rxVidHdr[5] | (static_cast<uint16_t>(rxVidHdr[6]) << 8));
                    rxVidChunk = static_cast<uint16_t>(rxVidHdr[7] | (static_cast<uint16_t>(rxVidHdr[8]) << 8));
                    if (rxVidTotal > 0 && rxVidTotal <= VideoCallController::kMaxRxJpgBytes &&
                        rxVidChunk > 0 && rxVidChunk <= sizeof(rxVidData) &&
                        static_cast<uint32_t>(rxVidOff) + rxVidChunk <= rxVidTotal) {
                        rxPos = 0;
                        rxMode = RX_PH_VID_DATA;
                    } else {
                        rxPos = 0;
                        rxMode = RX_IDLE;
                    }
                }
                break;

            case RX_PH_VID_DATA:
                rxVidData[rxPos++] = byteVal;
                if (rxPos >= rxVidChunk) {
                    sVideoCall.onRxVideoChunk(rxVidHdr[2], rxVidTotal, rxVidOff, rxVidData, rxVidChunk, now);
                    rxPos = 0;
                    rxMode = RX_IDLE;
                }
                break;
        }
    }
}

static void pollVendorUsb() {
    static uint8_t rxBuf[1 + kPayloadSize];
    static size_t rxPos = 0;
    uint8_t tmp[64];

    // Read directly from TinyUSB's vendor RX FIFO (Arduino-ESP32 4.0 USBVendor.cpp
    // has a C++-mangled tud_vendor_rx_cb bug, so sVendor.available() stays 0).
    while (tud_vendor_n_available(0) > 0) {
        uint32_t n = tud_vendor_n_read(0, tmp, sizeof(tmp));
        if (n == 0) break;
        sVendorPeerActive = true;
        for (uint32_t i = 0; i < n; ++i) {
            uint8_t byteVal = tmp[i];
            if (rxPos == 0) {
                if (byteVal != kVendorMagic) continue; // Resync to magic byte
                rxBuf[rxPos++] = byteVal;
            } else {
                rxBuf[rxPos++] = byteVal;
                if (rxPos == sizeof(rxBuf)) {
                    OutPacket pkt{};
                    memcpy(pkt.data, rxBuf + 1, kPayloadSize);
                    rxPos = 0;
                    if (pkt.data[0] != 0x00) { // 0x00 = ping/keepalive
                        handleHidPacket(pkt);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Setup & Loop
// ============================================================================
void setup() {
    sResetReason = esp_reset_reason();
    sPrevCrashBc = gEyeBreadcrumb;
    gEyeBreadcrumb = 0;
    sOutQueue = xQueueCreate(16, sizeof(OutPacket));
    sI2sMutex = xSemaphoreCreateMutex();
    sPcmRing  = static_cast<int16_t*>(ps_calloc(kPcmRingSlots * kPcmChunkSamples, sizeof(int16_t)));

    M5StackChan.begin();
    // Ensure USB-C port is in Device mode (do NOT drive 5V OTG boost onto USB VBUS!)
    M5.Power.setUsbOutput(false);

    // Brief startup chime on Speaker, then audioFeedTask hands I2S_NUM_1 to built-in Mic for 60 Hz FFT!
    switchToSpeaker();
    sSpkHoldUntilMs = millis() + 650;
    ltr553::begin();

    // Configure USB Device Identity & start composite TinyUSB (HID 0x03 + WebUSB Vendor 0xFF + UAC1 Speaker)
    USB.VID(0x303A);
    USB.PID(0x8124); // Bump PID so OS re-reads new composite Audio + Vendor + HID descriptors
    USB.manufacturerName("M5Stack");
    USB.productName("StackChan USB Speaker");
    USB.webUSB(true);
    USB.webUSBURL("https://ulti.github.io/stackchan-webhid-demo/");
    sWebHid.begin();
    sVendor.begin();
    sAudio.onData(onUsbAudioData);
    sAudio.onEvent(onUsbAudioEvent);
    sAudio.begin();
    sUsbBeginOk = USB.begin();

    // Start BLE Nordic UART Service (NUS) for wireless Web Bluetooth control + Turbo BLE OTA
    sBleSerial.begin("StackChan BLE");
    BLE.setMTU(517);
    sBleSerial.onConnect([](const BLEConnInfo& info) {
        sBlePeerHandle = info.getHandle();
        sBleConnectMs = millis();
        sBleBoostPending = true;
    });
    sBleOta.begin(M5StackChan.Display(), sBleSerial);

    sSpectrum.begin();
    sLufs.begin();
    sAvatar.begin(M5StackChan.Display());
    sViz.begin(M5StackChan.Display());
    sXmas.begin(M5StackChan.Display());
    sSecCam.begin(M5StackChan.Display());
    sVideoCall.begin(M5StackChan.Display());
    sEyeGlobe.begin(M5StackChan.Display());
    if (sScreenMode == 1) {
        sViz.enterVisualizerMode();
    } else if (sScreenMode == 3) {
        sXmas.enterXmasMode();
    } else if (sScreenMode == 6) {
        sEyeGlobe.setActive(true);
    }

    xTaskCreatePinnedToCore(audioFeedTask, "audio_feed", 4096, nullptr, 2, nullptr, 0);
    sLastInteractionMs = millis();

    // Gentle home pose & startup chime
    M5StackChan.Motion.setAutoAngleSyncEnabled(false);
    M5StackChan.Motion.move(0, 220, 400);
    playSoundPreset(SND_HAPPY);
    setSpeech("StackChan v0.10.0", 3000);
}

void loop() {
    uint32_t now = millis();
    uint32_t nowUs = micros();

    // Upgrade new BLE links to BLE 5.0 2M PHY + DLE 251 + fast 7.5-15ms interval (from Core 1)
    if (sBleBoostPending && sBleSerial.isConnected() && (now - sBleConnectMs >= 150)) {
        sBleBoostPending = false;
        BLEServer srv = BLE.createServer();
        uint16_t h = sBlePeerHandle;
        srv.setPhy(h, BLEPhy::PHY_2M, BLEPhy::PHY_2M);
        srv.setDataLen(h, 251, 2120);
        srv.updateConnParams(h, BLEConnParams{6, 12, 0, 400});
    }

    // Fast dedicated path during BLE OTA so PSRAM/flash writes & BLE RX run at full radio speed
    pollBleSerial(now);
    if (sBleOta.active() && sSecCam.isActive()) {
        sSecCam.pauseForOta();
    }
    if (sBleOta.active() && sVideoCall.isActive()) {
        sVideoCall.pauseForOta();
    }
    if (sBleOta.active() && sEyeGlobe.isActive()) {
        sEyeGlobe.pauseForOta();
    }
    manageAudioModeCore1(now);
    if (sBleOta.active()) {
        if (sBleOta.tick(now)) {
            if (sScreenMode == 1) sViz.enterVisualizerMode();
            else if (sScreenMode == 3) sXmas.enterXmasMode();
        }
        if (sBleSerial.available() == 0) {
            vTaskDelay(1);
        }
        return;
    }

    // Always tear down whichever camera controller is INACTIVE before initializing the active one!
    const bool audioIdle = (!sMicActive && !sSpkActive);
    if (!sSecCam.isActive())    sSecCam.syncHardware(audioIdle);
    if (!sVideoCall.isActive()) sVideoCall.syncHardware(audioIdle);
    if (!sEyeGlobe.isActive())  sEyeGlobe.syncHardware(audioIdle);
    if (sSecCam.isActive())     sSecCam.syncHardware(audioIdle);
    if (sVideoCall.isActive())  sVideoCall.syncHardware(audioIdle);
    if (sEyeGlobe.isActive())   sEyeGlobe.syncHardware(audioIdle);

    // Process incoming WebHID & WebUSB Vendor commands (servos work via UART even when camera owns I2C)
    OutPacket pkt;
    while (sOutQueue && xQueueReceive(sOutQueue, &pkt, 0) == pdTRUE) {
        handleHidPacket(pkt);
    }
    pollVendorUsb();

    // Re-sync immediately if a BLE/USB command just toggled modes/camera/LEDs
    if (!sSecCam.isActive())    sSecCam.syncHardware(audioIdle);
    if (!sVideoCall.isActive()) sVideoCall.syncHardware(audioIdle);
    if (!sEyeGlobe.isActive())  sEyeGlobe.syncHardware(audioIdle);
    if (sSecCam.isActive())     sSecCam.syncHardware(audioIdle);
    if (sVideoCall.isActive())  sVideoCall.syncHardware(audioIdle);
    if (sEyeGlobe.isActive())   sEyeGlobe.syncHardware(audioIdle);

    // Refresh `now` after BLE/USB packet handling so downstream timestamp checks never see a stale `now < packetNow`!
    now = millis();

    // Dedicated Security Camera Mode loop: manual pan/tilt & joystick only, live BLE JPEG video stream
    if (sScreenMode == 4) {
        updateJoystick();
        sSecCam.tick(sBleSerial, now);
        sendHidTelemetry(now);
        vTaskDelay(1);
        return;
    }

    // Dedicated Full-Duplex Video Call Mode loop: 2-way video + 2-way 8kHz audio + manual joystick
    if (sScreenMode == 5) {
        updateJoystick();
        sVideoCall.tick(sBleSerial, now);
        sendHidTelemetry(now);
        vTaskDelay(1);
        return;
    }

    // Poll M5 (display touch) every loop; throttle body Si12T touch I2C to 25 Hz during 60 Hz modes
    M5.update();
    static uint32_t lastTouchI2cMs = 0;
    if ((sScreenMode != 1 && sScreenMode != 3 && sScreenMode != 6) || now - lastTouchI2cMs >= 40) {
        lastTouchI2cMs = now;
        M5StackChan.TouchSensor.update();
    }

    updatePetBehaviors(now);
    updateAudio(now);
    updateAnimation(now);
    updateJoystick();
    updateManualPosePress(now);
    updateLeds(now);

    // Frame-paced rendering: 60 Hz in Viz/Xmas, ~33 Hz in Face/Combo/3D Globe (leaves clean PSRAM DMA headroom for GC0308 + esp-dl)
    static uint32_t lastFrameUs = 0;
    static uint32_t fpsCount = 0;
    static uint32_t fpsWindowMs = 0;
    const uint32_t framePeriodUs = (sScreenMode == 1 || sScreenMode == 3) ? 16667u : 30000u;

    if (nowUs - lastFrameUs >= framePeriodUs) {
        lastFrameUs = nowUs;
        sSpectrum.update(now);

        if (sScreenMode == 6) {
            // Read real hardware servo encoder angles at ~33 Hz so perspective tracks head pan/tilt even offline!
            auto ang = M5StackChan.Motion.getCurrentAngles();
            sYawNow = static_cast<int16_t>(ang.x);
            sPitchNow = static_cast<int16_t>(ang.y);
            sEyeGlobe.drawFrame(sAxF, sAyF, sAzF, sGxF, sGyF, sGzF, sYawNow, sPitchNow, sMeasuredFps, now);
        } else if (sScreenMode == 3) {
            sXmas.drawFrame(sLufs.lufs(), sLufs.energy(), sMeasuredFps,
                            sAxF, sAyF, sAzF, sGxF, sGyF, sGzF, now);
            if (now < 20000 && sResetReason != ESP_RST_POWERON && sResetReason != ESP_RST_SW && sResetReason != ESP_RST_EXT) {
                M5StackChan.Display().setTextSize(1);
                M5StackChan.Display().setTextColor(0xF8A4, 0x0000);
                M5StackChan.Display().setCursor(6, 8);
                M5StackChan.Display().printf("RST:%d BC:%04lX", static_cast<int>(sResetReason), static_cast<unsigned long>(sPrevCrashBc));
            }
        } else if (sScreenMode == 1) {
            sViz.drawVisualizerFrame(sAxF, sAyF, sAzF, sSpectrum, sMeasuredFps,
                                     sBleSerial.isConnected(), (bool)USB,
                                     sMicActive, sBleAudioStream, sMicPeakLive, sMicFrameCount, now);
        } else {
            // Live lip-sync: manual/viseme singing takes priority over USB audio envelope
            if (sBleSingMode) {
                sFace.mouthOpen = sManualMouthOpen;
                sFace.mouthRound = sManualMouthRound;
            } else if (now - sLastAudioMs < 180) {
                sFace.mouthOpen = sAudioLevel;
                sFace.mouthRound = 0.45f;
            } else {
                sAudioLevel *= 0.7f;
                sFace.mouthOpen = (sAudioLevel > 0.03f) ? sAudioLevel : sManualMouthOpen;
                sFace.mouthRound = sManualMouthRound;
            }
            sFace.singingSparkle = sSingSparkle;
            sFace.hidConnected = (bool)USB || sBleSerial.isConnected();
            sFace.usbBeginOk = sUsbBeginOk;
            sFace.hidDescReq = sDescRequested;
            sFace.petMode = sPetMode;
            sFace.nowMs = now;
            if (sScreenMode == 2) {
                sAvatar.draw(sFace, false);
                sViz.drawComboOverlay(sAvatar.canvas(), sAxF, sAyF, sAzF, sSpectrum, sMeasuredFps);
                sAvatar.push();
            } else {
                sAvatar.draw(sFace, true);
            }
        }

        fpsCount++;
        if (now - fpsWindowMs >= 500) {
            sMeasuredFps = (fpsCount * 1000.0f) / static_cast<float>(now - fpsWindowMs);
            fpsCount = 0;
            fpsWindowMs = now;
        }
    }

    sendHidTelemetry(now);
    // Keep FreeRTOS IDLE watchdog fed while hitting exact 60 Hz pacing
    uint32_t elapsedUs = micros() - lastFrameUs;
    if (elapsedUs + 1500u < framePeriodUs) {
        vTaskDelay(1);
    } else {
        static uint8_t idleDiv = 0;
        if ((++idleDiv & 0x0F) == 0) vTaskDelay(1);
    }
}
