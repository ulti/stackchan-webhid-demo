#pragma once
#include <cstdint>

namespace sc_hid {

// Custom Vendor-Defined HID Usage Page (avoids OS keyboard/mouse interception and WebHID blocklist)
static constexpr uint16_t kUsagePage = 0xFF00;
static constexpr uint8_t  kReportIdOut = 1; // Browser -> StackChan
static constexpr uint8_t  kReportIdIn  = 1; // StackChan -> Browser (same ID, standard vendor HID layout)
static constexpr size_t   kPayloadSize = 31;

enum Expression : uint8_t {
    EXPR_NEUTRAL   = 0,
    EXPR_HAPPY     = 1,
    EXPR_SAD       = 2,
    EXPR_ANGRY     = 3,
    EXPR_SLEEPY    = 4,
    EXPR_SURPRISED = 5,
    EXPR_DIZZY     = 6,
    EXPR_LOVE      = 7,
    EXPR_COUNT     = 8,
};

enum Command : uint8_t {
    CMD_SET_HEAD       = 0x01, // int16 yaw_0p1, int16 pitch_0p1, uint16 speed
    CMD_ROTATE_YAW     = 0x02, // int16 velocity (-1000..1000)
    CMD_GO_HOME        = 0x03, // uint16 speed
    CMD_SET_EXPRESSION = 0x04, // uint8 expr, uint8 mouth(0..100), int8 gaze_x(-100..100), int8 gaze_y(-100..100), uint8 mouth_round(0=default, 1..100: wide 'ee' -> round 'oo')
    CMD_SET_ALL_LEDS   = 0x05, // uint8 r, g, b, effect (0=solid, 1=rainbow, 2=breathe, 3=off)
    CMD_SET_ONE_LED    = 0x06, // uint8 idx(0..11), uint8 r, g, b
    CMD_PLAY_SOUND     = 0x07, // uint16 freq, uint16 dur_ms, uint8 preset (0=tone,1=happy,2=purr,3=surprised,4=sleepy)
    CMD_SET_PET_MODE   = 0x08, // uint8 enabled (0/1)
    CMD_SET_SPEECH     = 0x09, // uint8 len (0..29), char[29]
    CMD_SET_TORQUE     = 0x0A, // uint8 enabled (0/1)
    CMD_PLAY_ANIM      = 0x0B, // uint8 anim (1=nod, 2=shake_no, 3=wiggle, 4=pet, 5=curious)
    CMD_SET_BEEP_VOL   = 0x0C, // uint8 volume_pct (0..100) for channel 1 chimes/beeps
    CMD_BEAT_PULSE     = 0x0D, // uint8 is_downbeat, uint8 strength(0..100), uint8 style(0=bob,1=sweep,2=party), uint8 beat_in_bar, uint8 beats_per_bar(0=forward only)
    CMD_SET_SCREEN_MODE = 0x0E, // uint8 mode (0=Face, 1=60Hz 3D Accel+Spectrum Viz, 2=Combo, 3=Christmas Tree, 4=Security Cam, 5=Video Call, 6=Eye-Tracked 3D Snow Globe)
    CMD_SET_AUDIO_SRC   = 0x0F, // uint8 src (0=Auto Mic->USB, 1=Mic Only, 2=USB Speaker Only)
    CMD_SET_BLE_AUDIO   = 0x10, // uint8 enable (0=off, 1=stream 22.05kHz IMA-ADPCM mic audio over BLE)
    CMD_SET_SEC_CAM     = 0x11, // uint8 camOn, uint8 ledsOn, uint8 screenOn, uint8 resMode(0=160x120,1=320x240,2=640x480), uint8 quality(10..95), uint8 orient(b0=hmir,b1=vflip,b2..3=expMode)
    CMD_JOY_VEL         = 0x12, // int8 vx(-100..100, +yaw/-yaw), int8 vy(-100..100, +pitch/-pitch) relative head joystick
    CMD_SET_CALL_CFG    = 0x13, // uint8 camOn, uint8 micOn, uint8 spkVol(0..100), uint8 ledsOn, uint8 quality(15..60), uint8 flags(b0=hmir,b1=vflip,b2..3=expMode,b4=echoDuck)
    CMD_SET_SING_MODE   = 0x14, // uint8 enable(0/1), uint8 volPct(0..100), uint8 sparkleOn(0/1) -> 16kHz BLE IMA-ADPCM speaker + New Year singing face
    CMD_PARTY_HORN      = 0x15, // Blow celebratory party horn + confetti LEDs + cheerful bounce!
    CMD_SET_GLOBE_CFG   = 0x16, // uint8 flags(b0=showPip,b1=flipX,b2..3=expMode), uint8 depthGainPct(40..250), uint8 shake(0/1)
    CMD_SET_GLOBE_CAL   = 0x17, // uint8 action(0=set,1=autoCenter,2=reset), int16 offX_x100, int16 offY_x100, uint8 fovPct(60..160)
    CMD_CALIBRATE_SERVOS = 0x18, // uint8 action(0=release torque to pose level, 1=set current pose as 0/0 home in NVS, 2=erase NVS servo zero & reboot)
    CMD_SPHERE_CAPTURE   = 0x19, // uint8 action(0=exit trigger mode, 1=init VGA trigger mode, 2=capture 1 photo), uint8 qual(10..95), uint8 expMode(0..2), uint8 aeLock(0=auto,1=lock after shot,2=unlock)
    CMD_ENTER_BOOT      = 0xFE, // magic bytes [0xB0, 0x07] -> reboot into USB ROM download mode
};

enum LedEffect : uint8_t {
    LED_SOLID   = 0,
    LED_RAINBOW = 1,
    LED_BREATHE = 2,
    LED_OFF     = 3,
};

enum SoundPreset : uint8_t {
    SND_TONE      = 0,
    SND_HAPPY     = 1,
    SND_PURR      = 2,
    SND_SURPRISED = 3,
    SND_SLEEPY    = 4,
};

enum AnimId : uint8_t {
    ANIM_NONE     = 0,
    ANIM_NOD      = 1,
    ANIM_SHAKE_NO = 2,
    ANIM_WIGGLE   = 3,
    ANIM_PET      = 4,
    ANIM_CURIOUS  = 5,
};

enum TelemetryFlags : uint8_t {
    FLAG_PET_MODE       = 1 << 0,
    FLAG_TORQUE_ON      = 1 << 1,
    FLAG_IS_MOVING      = 1 << 2,
    FLAG_SCREEN_TOUCHED = 1 << 3,
    FLAG_PROX_NEAR      = 1 << 4,
    FLAG_SHAKE_DETECTED = 1 << 5,
    FLAG_HID_READY      = 1 << 6,
};

struct OutPacket {
    uint8_t data[kPayloadSize];
};

inline int16_t read_i16(const uint8_t* p) {
    return static_cast<int16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint16_t read_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

inline void write_i16(uint8_t* p, int16_t v) {
    uint16_t u = static_cast<uint16_t>(v);
    p[0] = static_cast<uint8_t>(u & 0xFF);
    p[1] = static_cast<uint8_t>((u >> 8) & 0xFF);
}

inline void write_u16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xFF);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xFF);
}

} // namespace sc_hid
