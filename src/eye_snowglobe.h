#pragma once

#include <Arduino.h>
#include <Preferences.h>
#include <M5StackChan.h>
#include <M5GFX.h>
#include <esp_camera.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <esp_heap_caps.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <list>
#include <vector>

#include "dl_model_base.hpp"
#include "dl_module_creator.hpp"
#include "dl_module_concat.hpp"
#include "dl_module_relu.hpp"
#include "dl_base_prelu.hpp"

// Prebuilt Arduino-ESP32 esp-dl omits dl::base::prelu<T> (CONFIG_ESPDL_COMPILE_STRIP);
// provide exact bit-accurate C++ kernel using activation_shell (NOTE: get_activation_args leaves y_offset uninitialized!)
namespace dl {
namespace base {
template <typename feature_t, typename buffer_t>
static void prelu_11c_local(feature_t* output_ptr, feature_t* input_ptr, const ArgsType<feature_t>& args) {
    const feature_t* alpha_ptr = static_cast<const feature_t*>(args.activation_alpha_ptr);
    for (int c = 0; c < args.output_channel; ++c) {
        buffer_t v = static_cast<buffer_t>(input_ptr[c]);
        buffer_t temp;
        if (v < 0) {
            temp = DL_RIGHT_SHIFT(v * static_cast<buffer_t>(alpha_ptr[c]), args.activation_shift);
        } else {
            temp = tool::shift_and_round<int32_t>(
                static_cast<int32_t>(v) * args.output_scale, args.output_shift);
        }
        tool::truncate(output_ptr[c], temp);
    }
}

template <>
inline void prelu<int8_t>(void* const args_ptr) {
    const ArgsType<int8_t>& args = *static_cast<const ArgsType<int8_t>*>(args_ptr);
    activation_shell<int8_t>(args, nullptr, prelu_11c_local<int8_t, int16_t>);
}

template <>
inline void prelu<int16_t>(void* const args_ptr) {
    const ArgsType<int16_t>& args = *static_cast<const ArgsType<int16_t>*>(args_ptr);
    activation_shell<int16_t>(args, nullptr, prelu_11c_local<int16_t, int32_t>);
}
} // namespace base
} // namespace dl

#include "dl_module_prelu.hpp"
#include "dl_image_define.hpp"
#include "dl_image_preprocessor.hpp"
#include "dl_detect_msr_postprocessor.hpp"

// Prebuilt Arduino-ESP32 esp-dl (CONFIG_ESPDL_COMPILE_STRIP) omits all int8 (s8) Conv2D & DepthwiseConv2D
// kernels, causing dl::module::Conv::forward() to return early without writing outputs!
// This bit-exact S8ConvModule unpacks N16HWC16/UNALIGNED weights once into 16-byte aligned PSRAM and uses
// ESP32-S3 PIE 128-bit SIMD (ee.vmulas.s8.accx: 16 MACs/cycle) for 1x1 convolutions + fast scalar paths.
namespace dl {
namespace module {
class S8ConvModule : public Module {
private:
    std::vector<int>  m_dilations;
    std::vector<int>  m_strides;
    int               m_group;
    activation_type_t m_act;
    std::vector<int>  m_pads; // [top, bottom, left, right]
    int8_t*           m_wUnpacked = nullptr;
    int               m_wKh = 0, m_wKw = 0, m_wCi = 0, m_wN = 0;

    static inline int8_t quantClampS8(int32_t acc, int macShift, bool relu) {
        int32_t v;
        if (macShift > 0) {
            v = (acc + (1 << (macShift - 1))) >> macShift;
        } else if (macShift < 0) {
            v = acc << (-macShift);
        } else {
            v = acc;
        }
        if (relu && v < 0) return 0;
        if (v > 127) return 127;
        if (v < -128) return -128;
        return static_cast<int8_t>(v);
    }

    static inline int32_t dotS8Pie16(const int8_t* a, const int8_t* b, int blocks16) {
        int32_t acc;
        asm volatile(
            "ee.zero.accx\n"
            "loopnez %[cnt], 1f\n"
            "ee.vld.128.ip q0, %[pa], 16\n"
            "ee.vld.128.ip q1, %[pb], 16\n"
            "ee.vmulas.s8.accx q0, q1\n"
            "1:\n"
            "rur.accx_0 %[res]\n"
            : [res] "=r"(acc), [pa] "+r"(a), [pb] "+r"(b)
            : [cnt] "r"(blocks16)
            : "memory"
        );
        return acc;
    }

    void ensureWeightsUnpacked(TensorBase* filter) {
        if (m_wUnpacked) return;
        const int8_t* raw = static_cast<const int8_t*>(filter->get_element_ptr());
        if (!raw) return;

        if (m_group == 1) {
            // Raw N16HWC16 / N16HWC16_UNALIGNED layout, filter->shape = [Kh, Kw, Ci, N]
            m_wKh = filter->shape[0];
            m_wKw = filter->shape[1];
            m_wCi = filter->shape[2];
            m_wN  = filter->shape[3];
            const int K = m_wKh * m_wKw * m_wCi;
            const size_t bytes = static_cast<size_t>(m_wN) * static_cast<size_t>(K);
            m_wUnpacked = static_cast<int8_t*>(
                heap_caps_aligned_alloc(16, (bytes + 15) & ~size_t(15), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
            if (!m_wUnpacked) return;

            const int alignedN = (m_wN / 16) * 16;
            const int blkCnt = alignedN / 16;
            size_t off = 0;
            for (int b = 0; b < blkCnt; ++b) {
                for (int k = 0; k < K; ++k) {
                    const int8_t* src16 = raw + off;
                    off += 16;
                    for (int l = 0; l < 16; ++l) {
                        m_wUnpacked[(b * 16 + l) * K + k] = src16[l];
                    }
                }
            }
            const int rem = m_wN - alignedN;
            if (rem > 0) {
                memcpy(m_wUnpacked + static_cast<size_t>(alignedN) * K, raw + off, static_cast<size_t>(rem) * K);
            }
        } else {
            // Depthwise: filter->shape = [Kh, Kw, N, 1] -> unpack to [Kh * Kw, N]
            m_wKh = filter->shape[0];
            m_wKw = filter->shape[1];
            m_wN  = filter->shape[2];
            m_wCi = m_wN;
            const int K = m_wKh * m_wKw;
            const size_t bytes = static_cast<size_t>(K) * static_cast<size_t>(m_wN);
            m_wUnpacked = static_cast<int8_t*>(
                heap_caps_aligned_alloc(16, (bytes + 15) & ~size_t(15), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
            if (!m_wUnpacked) return;

            const int alignedN = (m_wN / 16) * 16;
            const int blkCnt = alignedN / 16;
            size_t off = 0;
            for (int b = 0; b < blkCnt; ++b) {
                for (int k = 0; k < K; ++k) {
                    memcpy(m_wUnpacked + k * m_wN + b * 16, raw + off, 16);
                    off += 16;
                }
            }
            const int rem = m_wN - alignedN;
            if (rem > 0) {
                for (int k = 0; k < K; ++k) {
                    memcpy(m_wUnpacked + k * m_wN + alignedN, raw + off, rem);
                    off += rem;
                }
            }
        }
    }

public:
    S8ConvModule(activation_type_t act,
                 std::vector<int> pads,
                 std::vector<int> dilations,
                 std::vector<int> strides,
                 const char* name,
                 int group,
                 quant_type_t qtype) :
        Module(name, MODULE_NON_INPLACE, qtype),
        m_dilations(std::move(dilations)),
        m_strides(std::move(strides)),
        m_group(group),
        m_act(act),
        m_pads(std::move(pads)) {}

    ~S8ConvModule() override {
        if (m_wUnpacked) {
            heap_caps_free(m_wUnpacked);
            m_wUnpacked = nullptr;
        }
    }

    std::vector<std::vector<int>> get_output_shape(std::vector<std::vector<int>>& input_shapes) override {
        const auto& inSh = input_shapes[0];
        const auto& fSh  = input_shapes[1];
        std::vector<int> outSh = inSh;
        int dh = m_dilations.empty() ? 1 : m_dilations[0];
        int dw = (m_dilations.size() < 2) ? 1 : m_dilations[1];
        int sh = m_strides.empty() ? 1 : m_strides[0];
        int sw = (m_strides.size() < 2) ? 1 : m_strides[1];
        int pt = (m_pads.size() > 0) ? m_pads[0] : 0;
        int pb = (m_pads.size() > 1) ? m_pads[1] : 0;
        int pl = (m_pads.size() > 2) ? m_pads[2] : 0;
        int pr = (m_pads.size() > 3) ? m_pads[3] : 0;
        outSh[1] = (inSh[1] + pt + pb - dh * (fSh[0] - 1) - 1) / sh + 1;
        outSh[2] = (inSh[2] + pl + pr - dw * (fSh[1] - 1) - 1) / sw + 1;
        outSh[3] = (m_group == 1) ? fSh[3] : inSh[3];
        return {outSh};
    }

    void forward(ModelContext* context, runtime_mode_t mode = RUNTIME_MODE_AUTO) override {
        (void)mode;
        TensorBase* input  = context->get_tensor(m_inputs_index[0]);
        TensorBase* filter = context->get_tensor(m_inputs_index[1]);
        TensorBase* bias   = (m_inputs_index.size() >= 3) ? context->get_tensor(m_inputs_index[2]) : nullptr;
        TensorBase* output = context->get_tensor(m_outputs_index[0]);
        if (!input || !filter || !output) return;

        ensureWeightsUnpacked(filter);
        if (!m_wUnpacked) return;

        const int8_t* in  = static_cast<const int8_t*>(input->get_element_ptr());
        int8_t*       out = static_cast<int8_t*>(output->get_element_ptr());
        const int Hi = input->shape[1], Wi = input->shape[2], Ci = input->shape[3];
        const int Ho = output->shape[1], Wo = output->shape[2], N = output->shape[3];
        const int Kh = m_wKh, Kw = m_wKw;
        const int sh = m_strides.empty() ? 1 : m_strides[0];
        const int sw = (m_strides.size() < 2) ? 1 : m_strides[1];
        const int pt = (m_pads.size() > 0) ? m_pads[0] : 0;
        const int pl = (m_pads.size() > 2) ? m_pads[2] : 0;

        const int xExp = static_cast<int>(input->exponent);
        const int wExp = static_cast<int>(filter->exponent);
        const int oExp = static_cast<int>(output->exponent);
        const int macShift = oExp - xExp - wExp;
        const bool doRelu = (m_act == ReLU);

        int32_t biasAligned[256];
        const int nCap = (N < 256) ? N : 256;
        if (bias && bias->get_element_ptr()) {
            const int32_t* bp = static_cast<const int32_t*>(bias->get_element_ptr());
            const int bShift = (xExp + wExp) - static_cast<int>(bias->exponent);
            for (int n = 0; n < nCap; ++n) {
                int32_t bv = bp[n];
                if (bShift > 0) bv >>= bShift;
                else if (bShift < 0) bv <<= (-bShift);
                biasAligned[n] = bv;
            }
        } else {
            memset(biasAligned, 0, sizeof(int32_t) * static_cast<size_t>(nCap));
        }

        if (m_group == 1) {
            if (Kh == 1 && Kw == 1 && pt == 0 && pl == 0) {
                // Fast path: 1x1 pointwise convolution (PIE 128-bit SIMD when Ci % 16 == 0!)
                const bool canPie = ((Ci & 15) == 0) && ((reinterpret_cast<uintptr_t>(in) & 15) == 0);
                const int blocks16 = Ci >> 4;
                for (int oy = 0; oy < Ho; ++oy) {
                    const int iy = oy * sh;
                    for (int ox = 0; ox < Wo; ++ox) {
                        const int ix = ox * sw;
                        const int8_t* ip = in + (iy * Wi + ix) * Ci;
                        int8_t* op = out + (oy * Wo + ox) * N;
                        if (canPie) {
                            for (int n = 0; n < N; ++n) {
                                int32_t acc = biasAligned[n] + dotS8Pie16(ip, m_wUnpacked + n * Ci, blocks16);
                                op[n] = quantClampS8(acc, macShift, doRelu);
                            }
                        } else {
                            for (int n = 0; n < N; ++n) {
                                int32_t acc = biasAligned[n];
                                const int8_t* wp = m_wUnpacked + n * Ci;
                                int c = 0;
                                for (; c + 3 < Ci; c += 4) {
                                    acc += static_cast<int32_t>(ip[c])     * wp[c]
                                         + static_cast<int32_t>(ip[c + 1]) * wp[c + 1]
                                         + static_cast<int32_t>(ip[c + 2]) * wp[c + 2]
                                         + static_cast<int32_t>(ip[c + 3]) * wp[c + 3];
                                }
                                for (; c < Ci; ++c) acc += static_cast<int32_t>(ip[c]) * wp[c];
                                op[n] = quantClampS8(acc, macShift, doRelu);
                            }
                        }
                    }
                }
            } else {
                // General Kh x Kw standard convolution (e.g. Conv_0 3x3 Ci=3)
                const int K = Kh * Kw * Ci;
                for (int oy = 0; oy < Ho; ++oy) {
                    const int iy0 = oy * sh - pt;
                    for (int ox = 0; ox < Wo; ++ox) {
                        const int ix0 = ox * sw - pl;
                        int8_t* op = out + (oy * Wo + ox) * N;
                        const bool inside = (iy0 >= 0 && iy0 + Kh <= Hi && ix0 >= 0 && ix0 + Kw <= Wi);
                        for (int n = 0; n < N; ++n) {
                            int32_t acc = biasAligned[n];
                            const int8_t* wp = m_wUnpacked + n * K;
                            if (inside) {
                                for (int ky = 0; ky < Kh; ++ky) {
                                    const int8_t* row = in + ((iy0 + ky) * Wi + ix0) * Ci;
                                    const int rowLen = Kw * Ci;
                                    for (int j = 0; j < rowLen; ++j) {
                                        acc += static_cast<int32_t>(row[j]) * (*wp++);
                                    }
                                }
                            } else {
                                for (int ky = 0; ky < Kh; ++ky) {
                                    const int iy = iy0 + ky;
                                    if (iy < 0 || iy >= Hi) { wp += Kw * Ci; continue; }
                                    for (int kx = 0; kx < Kw; ++kx) {
                                        const int ix = ix0 + kx;
                                        if (ix < 0 || ix >= Wi) { wp += Ci; continue; }
                                        const int8_t* ip = in + (iy * Wi + ix) * Ci;
                                        for (int c = 0; c < Ci; ++c) {
                                            acc += static_cast<int32_t>(ip[c]) * (*wp++);
                                        }
                                    }
                                }
                            }
                            op[n] = quantClampS8(acc, macShift, doRelu);
                        }
                    }
                }
            }
        } else {
            // Depthwise Kh x Kw convolution (group == Ci == N <= 256)
            int32_t acc[256];
            for (int oy = 0; oy < Ho; ++oy) {
                const int iy0 = oy * sh - pt;
                for (int ox = 0; ox < Wo; ++ox) {
                    const int ix0 = ox * sw - pl;
                    memcpy(acc, biasAligned, sizeof(int32_t) * static_cast<size_t>(nCap));
                    for (int ky = 0; ky < Kh; ++ky) {
                        const int iy = iy0 + ky;
                        if (iy < 0 || iy >= Hi) continue;
                        for (int kx = 0; kx < Kw; ++kx) {
                            const int ix = ix0 + kx;
                            if (ix < 0 || ix >= Wi) continue;
                            const int8_t* ip = in + (iy * Wi + ix) * N;
                            const int8_t* wp = m_wUnpacked + (ky * Kw + kx) * N;
                            for (int c = 0; c < nCap; ++c) {
                                acc[c] += static_cast<int32_t>(ip[c]) * wp[c];
                            }
                        }
                    }
                    int8_t* op = out + (oy * Wo + ox) * N;
                    for (int c = 0; c < nCap; ++c) {
                        op[c] = quantClampS8(acc[c], macShift, doRelu);
                    }
                }
            }
        }
    }

    static Module* deserialize(fbs::FbsModel* fbs_model, std::string node_name) {
        std::vector<int> pads, strides, dilations;
        int group = 1;
        activation_type_t act = Linear;
        quant_type_t qtype = QUANT_TYPE_SYMM_8BIT;
        fbs_model->get_operation_attribute(node_name, "pads", pads);
        fbs_model->get_operation_attribute(node_name, "strides", strides);
        fbs_model->get_operation_attribute(node_name, "dilations", dilations);
        fbs_model->get_operation_attribute(node_name, "group", group);
        fbs_model->get_operation_attribute(node_name, "activation", act);
        fbs_model->get_operation_attribute(node_name, "quant_type", qtype);
        if (pads.size() == 4) {
            pads = {pads[0], pads[2], pads[1], pads[3]};
        } else if (pads.empty()) {
            pads = {0, 0, 0, 0};
        }
        return new S8ConvModule(act, std::move(pads), std::move(dilations), std::move(strides),
                                node_name.c_str(), group, qtype);
    }

    void print() override {}
};
} // namespace module
} // namespace dl

extern "C" {
extern const uint8_t g_msr_face_model_espdl[];
extern const uint8_t g_mnp_face_model_espdl[];
int SCCB_Deinit(void);
}
extern volatile uint32_t gEyeBreadcrumb;

// ============================================================================
// Mode 6: Eye-Tracked Off-Axis 3D Snow Globe for M5Stack StackChan (CoreS3)
//
// - Runs Espressif esp-dl two-stage face + 5-point landmark detection (MSR+MNP)
//   on Core 0 using the front-facing GC0308 camera (160x120 RGB565 in PSRAM).
// - After GC0308 init & exposure tuning, calls idempotent SCCB_Deinit() and
//   restores M5.In_I2C so the BMI270 IMU (60 Hz), FT6336U screen touch,
//   top capacitive touch, and body RGB LEDs ALL run concurrently with DVP DMA!
// - Projects a full 3D recessed diorama + Snow Globe (layered 3D pine tree,
//   twinkling 3D fairy lights, 3D snowman, 3D gift boxes, wooden pedestal,
//   140 3D IMU-physics snowflakes, and analytical tangent glass dome) using
//   true off-axis head-coupled perspective frustum projection at up to 60 FPS!
// ============================================================================
class EyeTrackSnowglobeController {
public:
    static constexpr int kW = 320;
    static constexpr int kH = 240;
    static constexpr int kPipW = 64;
    static constexpr int kPipH = 48;
    static constexpr int kNumFlakes = 140;
    static constexpr int kNumLights = 24;

    struct Vec3 {
        float x, y, z;
    };

    struct Rgb {
        uint8_t r, g, b;
    };

    static constexpr Rgb kPalette[4] = {
        {255,  42,  56}, // Warm Red
        { 36, 240,  94}, // Emerald Green
        {255, 214,  44}, // Warm Gold
        { 58, 178, 255}, // Icicle Blue
    };

    void begin(LGFX_Device& disp) {
        _disp = &disp;
        _spr.setPsram(true);
        _spr.setColorDepth(16);
        _spr.createSprite(kW, kH);

        _pipBuf = static_cast<uint16_t*>(ps_malloc(kPipW * kPipH * sizeof(uint16_t)));
        if (_pipBuf) {
            memset(_pipBuf, 0, kPipW * kPipH * sizeof(uint16_t));
        }
        // Reusable 160x120 RGB565BE canvas in PSRAM prefilled with neutral gray (112,112,112 -> 0x8E73)
        // for 0.50x padded close-up face detection (~15-35 cm viewing distance)
        _zoomBuf = static_cast<uint16_t*>(ps_malloc(160 * 120 * sizeof(uint16_t)));
        if (_zoomBuf) {
            for (int i = 0; i < 160 * 120; ++i) _zoomBuf[i] = 0x8E73u;
        }
        _flakes = static_cast<Flake3D*>(ps_calloc(kNumFlakes, sizeof(Flake3D)));
        _drawList = static_cast<DrawItem*>(ps_calloc(kMaxDrawItems, sizeof(DrawItem)));
        loadCalibrationFromNvs();
        initSceneData();
    }

    bool isActive() const     { return _active; }
    bool isCamRunning() const { return _camRunning; }
    // Once syncHardware finishes, SCCB is released and M5.In_I2C is restored!
    bool ownsI2c() const      { return false; }

    bool showPip() const      { return _showPip; }
    bool flipX() const        { return _flipX; }
    uint8_t expMode() const   { return _expMode; }
    uint8_t depthGainPct() const { return _depthGainPct; }
    bool faceLocked() const   { return _faceLockedUi; }
    float trackHz() const     { return _trackHz; }

    void setActive(bool active) {
        if (_active == active) return;
        _active = active;
        _hwDirty = true;
        if (active) {
            _imuPrimed = false;
            _lastFrameMs = 0;
            _eyeFilterInit = false;
            _hasWorldEye = false;
            _lastSampleMs = 0;
            _lastLockMs = 0;
            _faceLockedUi = false;
            _ornR = {1.0f, 0.0f, 0.0f};
            _ornU = {0.0f, 1.0f, 0.0f};
            _ornF = {0.0f, 0.0f, 1.0f};
            _pipHasFrame = false;
            _camFrames = 0;
            _lastCandCount = 0;
            _lastFaceProbPct = 0;
            _lastUsedZoomOut = false;
            _diagCode = DIAG_INIT;
            if (_pipBuf) memset(_pipBuf, 0, kPipW * kPipH * sizeof(uint16_t));
            _blizzard = 0.25f; // Gentle welcoming flurry on entry
            _swirl = 0.5f;
        }
    }

    void togglePip() {
        _showPip = !_showPip;
    }

    void triggerShake(float strength = 1.0f) {
        if (strength < 0.2f) strength = 0.2f;
        if (strength > 1.5f) strength = 1.5f;
        _manualShakePending = strength;
    }

    void configure(bool showPip, bool flipX, uint8_t depthGainPct, uint8_t expMode) {
        _showPip = showPip;
        _flipX = flipX;
        _depthGainPct = constrain(depthGainPct, 40, 250);
        uint8_t newExp = expMode % 3;
        if (newExp != _expMode) {
            _expMode = newExp;
            if (_active) _hwDirty = true;
        }
    }

    // Calibrate camera offset relative to screen center (in screen-half-height units; CoreS3 bottom bezel default Y = -1.35 ≈ -21 mm)
    void setCalibration(float offX, float offY, uint8_t fovPct) {
        _camOffX = constrain(offX, -3.0f, 3.0f);
        _camOffY = constrain(offY, -3.5f, 3.5f);
        _camFovPct = constrain(fovPct, 60, 160);
        saveCalibrationToNvs();
        _calToastUntilMs = millis() + 1800;
    }

    void resetCalibration() {
        _camOffX = kDefaultCamOffX;
        _camOffY = kDefaultCamOffY;
        _camFovPct = 100;
        saveCalibrationToNvs();
        _calToastUntilMs = millis() + 1800;
    }

    // Auto-calibrate while viewer sits straight in front of screen center: zeroes current camera eye offset!
    void calibrateCenterNow() {
        EyeSample s;
        portENTER_CRITICAL(&_eyeMux);
        s = _latestEye;
        portEXIT_CRITICAL(&_eyeMux);
        if (s.valid || (millis() - _lastLockMs < 1500)) {
            _camOffX = constrain(-s.camEx, -3.0f, 3.0f);
            _camOffY = constrain(-s.camEy, -3.5f, 3.5f);
            saveCalibrationToNvs();
            // Reset world eye cleanly to dead-center straight ahead at current servo pose
            constexpr float kDeg10ToRad = 3.14159265f / 1800.0f;
            float yRad = static_cast<float>(_servoYawTenths) * kDeg10ToRad;
            float pRad = static_cast<float>(_servoPitchTenths) * kDeg10ToRad;
            _worldEyeBase = headToBase({0.0f, 0.0f, s.rawEz > 5.0f ? s.rawEz : 24.0f}, yRad, pRad);
            _hasWorldEye = true;
            _calToastUntilMs = millis() + 2000;
        } else {
            _calToastUntilMs = millis() + 1500;
        }
    }

    void pauseForOta() {
        _active = false;
        _hwDirty = false;
        if (_otaPaused && !_camRunning && !_taskRunning) return;
        _otaPaused = true;
        stopCameraAndTask();
    }

    // Called on Core 1 once audio is stopped when entering Mode 6
    void syncHardware(bool audioIdle) {
        _otaPaused = false;
        if (!_hwDirty) return;
        if (_active && !audioIdle) return;

        _hwDirty = false;
        stopCameraAndTask();

        if (!_active) {
            return;
        }

        if (_disp) {
            drawStatusBanner("Starting Eye Tracker...", 0x5DFF);
        }

        // 1. Hand GPIO 12/11 I2C bus briefly to esp_camera SCCB to init GC0308
        gEyeBreadcrumb = 0x6001;
        M5.In_I2C.release();
        delay(15);

        camera_config_t cfg = buildCameraConfig();
        _lastInitErr = esp_camera_init(&cfg);
        gEyeBreadcrumb = 0x6002;
        if (_lastInitErr == ESP_OK) {
            _camRunning = true;
            sensor_t* s = esp_camera_sensor_get();
            if (s) {
                s->set_hmirror(s, 0);
                s->set_vflip(s, 0);
                applyGc0308ExposureTuning(s, _expMode);
            }
            // Warm up 2 frames so auto-exposure ramps cleanly
            for (int i = 0; i < 2; ++i) {
                camera_fb_t* f = esp_camera_fb_get();
                if (f) esp_camera_fb_return(f);
            }
            // Release SCCB I2C master immediately while keeping DVP DMA running!
            gEyeBreadcrumb = 0x6003;
            SCCB_Deinit();
            delay(5);
            gEyeBreadcrumb = 0x6004;
            M5.In_I2C.begin();
            delay(10);

            // Launch Core 0 face & eye landmark tracking task on standard internal DRAM stack (12 KB -> 8 KB fallback)
            gEyeBreadcrumb = 0x6005;
            _taskStopReq = false;
            _taskRunning = true;
            _diagCode = DIAG_LOADING;
            BaseType_t ok = xTaskCreatePinnedToCore(
                trackTaskEntry, "eye_track", 12288, this, 1, &_taskHandle, 0);
            if (ok != pdPASS) {
                ok = xTaskCreatePinnedToCore(
                    trackTaskEntry, "eye_track", 8192, this, 1, &_taskHandle, 0);
            }
            if (ok != pdPASS) {
                _taskRunning = false;
                _taskHandle = nullptr;
                _diagCode = DIAG_TASK_FAIL;
            }
        } else {
            _camRunning = false;
            _diagCode = DIAG_CAM_ERR;
            M5.In_I2C.begin();
            delay(10);
        }
    }

    // Called at ~33-60 Hz on Core 1 while Mode 6 is active
    void drawFrame(float ax, float ay, float az,
                   float gx, float gy, float gz,
                   int16_t yawTenths, int16_t pitchTenths,
                   float fps, uint32_t nowMs) {
        if (!_active || !_disp) return;

        // Publish live servo encoder angles for Core 0 capture-time snapshotting
        _servoYawTenths = yawTenths;
        _servoPitchTenths = pitchTenths;

        uint32_t dtMs = (_lastFrameMs == 0) ? 20 : (nowMs - _lastFrameMs);
        if (dtMs > 80) dtMs = 80;
        _lastFrameMs = nowMs;
        float dtSec = dtMs * 0.001f;

        // 1. Snapshot latest eye-tracking measurement from Core 0
        EyeSample sample;
        portENTER_CRITICAL(&_eyeMux);
        sample = _latestEye;
        portEXIT_CRITICAL(&_eyeMux);

        updateEyeFilter(sample, yawTenths, pitchTenths, dtSec, nowMs);
        updateSnowPhysics3D(ax, ay, az, gx, gy, gz, dtSec, nowMs);
        renderScene3D(sample, yawTenths, pitchTenths, fps, nowMs);

        _spr.pushSprite(_disp, 0, 0);
    }

private:
    struct EyeSample {
        bool     valid = false;
        uint32_t stampMs = 0;
        float    camEx = 0.0f;   // Raw camera-frame X before screen offset (for 1-tap auto-calibration)
        float    camEy = 0.0f;   // Raw camera-frame Y before screen offset
        float    rawEx = 0.0f;   // Screen-center frame (+X = viewer right, half-height units)
        float    rawEy = 0.0f;   // Screen-center frame (+Y = viewer up, half-height units)
        float    rawEz = 26.0f;  // Screen-center frame (+Z = distance from screen)
        int16_t  capYawTenths = 0;     // Servo yaw (0.1 deg) when camera frame was captured
        int16_t  capPitchTenths = 220; // Servo pitch (0.1 deg) when camera frame was captured
        // Debug overlay coordinates in 160x120 camera frame
        int16_t  box[4] = {0, 0, 0, 0};
        int16_t  leX = 0, leY = 0;
        int16_t  reX = 0, reY = 0;
        int16_t  noseX = 0, noseY = 0;
        int16_t  lmX = 0, lmY = 0;
        int16_t  rmX = 0, rmY = 0;
        bool     hasEyes = false;
        float    score = 0.0f;
        float    detHz = 0.0f;
    };

    struct Flake3D {
        float x, y, z;
        float vx, vy, vz;
        float mass;
        float phase;
        float baseR;
        bool  settled;
    };

    struct Light3D {
        float x, y, z;
        uint8_t colorIdx;
        uint8_t phaseOff;
    };

    enum DrawKind : uint8_t {
        DRAW_TRI = 0,
        DRAW_CIRCLE = 1,
        DRAW_BULB = 2,
        DRAW_STAR = 3,
    };

    struct DrawItem {
        float    depth2;   // Squared distance from viewer eye (painter sort descending)
        DrawKind kind;
        int16_t  x0, y0, x1, y1, x2, y2;
        uint16_t color;
        uint16_t color2;
        uint8_t  r;
        uint8_t  extra;    // Bulb glow intensity or outline flag
    };

    // Globe geometry in virtual screen-half-height units (screen z=0, x in [-1.333,1.333], y in [-1,1])
    static constexpr float kGlobeCx =  0.0f;
    static constexpr float kGlobeCy = -0.02f;
    static constexpr float kGlobeCz = -1.35f;
    static constexpr float kGlobeR  =  0.86f;
    static constexpr float kLocalFloorY = -0.56f; // Local Y of snow floor inside globe (relative to globe center)
    static constexpr float kSnowFloorY = kGlobeCy + kLocalFloorY;

    // Persistent Core 0 esp-dl models (loaded lazily once into PSRAM, kept across mode toggles)
    dl::Model*                      _msrModel = nullptr;
    dl::image::ImagePreprocessor*   _msrPre   = nullptr;
    dl::detect::MSRPostprocessor*   _msrPost  = nullptr;

    dl::Model*                      _mnpModel = nullptr;
    dl::image::ImagePreprocessor*   _mnpPre   = nullptr;
    bool                            _modelsFailed = false;

    LGFX_Device*    _disp = nullptr;
    LGFX_Sprite     _spr;
    uint16_t*       _pipBuf = nullptr;
    uint16_t*       _zoomBuf = nullptr;

    volatile bool   _active = false;
    bool            _camRunning = false;
    bool            _hwDirty = false;
    bool            _otaPaused = false;
    esp_err_t       _lastInitErr = ESP_OK;

    volatile bool   _showPip = false;
    volatile bool   _flipX = false;
    volatile uint8_t _depthGainPct = 100; // 100% = natural physical window; higher = deeper diorama pop
    uint8_t         _expMode = 0;         // 0=Indoor Bright, 1=Night Boost, 2=Normal
    volatile float  _manualShakePending = 0.0f;

    // Physical camera-to-screen calibration (CoreS3 GC0308 sits in the bottom bezel ~21 mm = -1.35 half-heights below LCD center!)
    static constexpr float   kDefaultCamOffX = 0.0f;
    static constexpr float   kDefaultCamOffY = -1.35f;
    static constexpr uint8_t kCalNvsVersion  = 2;
    volatile float   _camOffX = kDefaultCamOffX;
    volatile float   _camOffY = kDefaultCamOffY;
    volatile uint8_t _camFovPct = 100;
    uint32_t         _calToastUntilMs = 0;

    enum DiagCode : uint8_t {
        DIAG_INIT = 0,
        DIAG_LOADING = 1,
        DIAG_RUNNING = 2,
        DIAG_TASK_FAIL = 3,
        DIAG_MSR_FAIL = 4,
        DIAG_MNP_FAIL = 5,
        DIAG_NO_FB = 6,
        DIAG_CAM_ERR = 7,
    };
    volatile DiagCode _diagCode = DIAG_INIT;
    volatile bool     _pipHasFrame = false;
    volatile uint32_t _camFrames = 0;
    volatile uint8_t  _lastCandCount = 0;
    volatile uint8_t  _lastFaceProbPct = 0;
    volatile bool     _lastUsedZoomOut = false;

    TaskHandle_t    _taskHandle = nullptr;
    volatile bool   _taskStopReq = false;
    volatile bool   _taskRunning = false;

    portMUX_TYPE    _eyeMux = portMUX_INITIALIZER_UNLOCKED;
    EyeSample       _latestEye{};
    bool            _faceLockedUi = false;
    float           _trackHz = 0.0f;
    uint32_t        _lastLockMs = 0;
    uint32_t        _lastSampleMs = 0;

    // Live servo encoder angles (tenths of a degree) shared between Core 1 & Core 0
    volatile int16_t _servoYawTenths = 0;
    volatile int16_t _servoPitchTenths = 220;

    // Persistent viewer 3D eye position in StackChan BASE frame (physical screen-half-height units)
    bool            _hasWorldEye = false;
    Vec3            _worldEyeBase = {0.0f, 0.5f, 25.0f};

    // Smoothed viewer eye in virtual screen units (display frame, rotated live by servo angles)
    bool            _eyeFilterInit = false;
    float           _eyeX = 0.0f;
    float           _eyeY = 0.12f;
    float           _eyeZ = 4.6f;

    // Gravity-aligned orthonormal 3D ornament basis in display frame (U points along real-world UP)
    Vec3            _ornR = {1.0f, 0.0f, 0.0f};
    Vec3            _ornU = {0.0f, 1.0f, 0.0f};
    Vec3            _ornF = {0.0f, 0.0f, 1.0f};

    // 3D IMU physics state
    bool            _imuPrimed = false;
    float           _gravX = 0.0f, _gravY = -1.0f, _gravZ = 0.0f;
    float           _stillness = 1.0f;
    float           _blizzard = 0.0f;
    float           _swirl = 0.0f;
    float           _prevGx = 0.0f, _prevGy = 0.0f, _prevGz = 0.0f;
    uint32_t        _lastFrameMs = 0;
    uint32_t        _rng = 0x5A0B2026u;

    static constexpr int kMaxDrawItems = 360;
    Flake3D*        _flakes = nullptr;
    Light3D         _lights[kNumLights] = {};
    DrawItem*       _drawList = nullptr;
    int             _drawCount = 0;

    void loadCalibrationFromNvs() {
        Preferences prefs;
        if (prefs.begin("globe_cal", true)) {
            uint8_t ver = prefs.getUChar("ver", 0);
            if (ver == kCalNvsVersion) {
                _camOffX = constrain(prefs.getFloat("offX", kDefaultCamOffX), -3.0f, 3.0f);
                _camOffY = constrain(prefs.getFloat("offY", kDefaultCamOffY), -3.5f, 3.5f);
                _camFovPct = constrain(static_cast<int>(prefs.getUChar("fov", 100)), 60, 160);
            }
            prefs.end();
        }
    }

    void saveCalibrationToNvs() {
        Preferences prefs;
        if (prefs.begin("globe_cal", false)) {
            prefs.putUChar("ver", kCalNvsVersion);
            prefs.putFloat("offX", _camOffX);
            prefs.putFloat("offY", _camOffY);
            prefs.putUChar("fov", _camFovPct);
            prefs.end();
        }
    }

    inline uint32_t nextRand() {
        _rng = _rng * 1664525u + 1013904223u;
        return _rng;
    }

    inline float rand01() {
        return static_cast<float>(nextRand() & 0xFFFFu) * (1.0f / 65536.0f);
    }

    static camera_config_t buildCameraConfig() {
        camera_config_t c{};
        c.pin_pwdn       = -1;
        c.pin_reset      = -1;
        c.pin_xclk       = -1;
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
        c.frame_size     = FRAMESIZE_QQVGA; // 160x120 matches MSR directly!
        c.jpeg_quality   = 12;
        c.fb_count       = 2;
        c.fb_location    = CAMERA_FB_IN_PSRAM;
        c.grab_mode      = CAMERA_GRAB_LATEST;
        c.sccb_i2c_port  = -1;
        return c;
    }

    static void applyGc0308ExposureTuning(sensor_t* s, uint8_t expMode) {
        if (!s || !s->set_reg) return;
        s->set_exposure_ctrl(s, 1);
        s->set_gain_ctrl(s, 1);
        s->set_whitebal(s, 1);
        s->set_reg(s, 0xFE, 0xFF, 0x00);

        uint8_t  targetY  = 0x72;
        uint16_t expLvl3  = 0x03C0;
        uint16_t expLvl4  = 0x05A0;
        uint8_t  maxPostG = 0xD8;
        uint8_t  maxPreG  = 0x60;

        if (expMode == 1) {
            targetY  = 0x84;
            expLvl3  = 0x05A0;
            expLvl4  = 0x0780;
            maxPostG = 0xF0;
            maxPreG  = 0x78;
        } else if (expMode == 2) {
            targetY  = 0x58;
            expLvl3  = 0x02D0;
            expLvl4  = 0x03C0;
            maxPostG = 0xC0;
            maxPreG  = 0x50;
        }

        s->set_reg(s, 0xD3, 0xFF, targetY);
        s->set_reg(s, 0xE6, 0xFF, 0x01);
        s->set_reg(s, 0xE7, 0xFF, 0xE0);
        s->set_reg(s, 0xE8, 0xFF, static_cast<uint8_t>((expLvl3 >> 8) & 0xFF));
        s->set_reg(s, 0xE9, 0xFF, static_cast<uint8_t>(expLvl3 & 0xFF));
        s->set_reg(s, 0xEA, 0xFF, static_cast<uint8_t>((expLvl4 >> 8) & 0xFF));
        s->set_reg(s, 0xEB, 0xFF, static_cast<uint8_t>(expLvl4 & 0xFF));
        s->set_reg(s, 0xEC, 0x30, 0x30);
        s->set_reg(s, 0xEE, 0xFF, maxPostG);
        s->set_reg(s, 0xEF, 0xFF, maxPreG);
    }

    void drawStatusBanner(const char* msg, uint16_t color) {
        if (!_disp) return;
        _disp->fillScreen(0x0000);
        _disp->setTextDatum(lgfx::middle_center);
        _disp->setTextColor(color, 0x0000);
        _disp->setTextSize(2);
        _disp->drawString(msg, 160, 120);
        _disp->setTextDatum(lgfx::top_left);
    }

    void stopCameraAndTask() {
        if (_taskRunning || _taskHandle) {
            _taskStopReq = true;
            uint32_t t0 = millis();
            while (_taskRunning && (millis() - t0 < 1500)) {
                vTaskDelay(pdMS_TO_TICKS(5));
            }
            _taskHandle = nullptr;
        }
        if (_camRunning) {
            // Release M5.In_I2C cleanly before esp_camera_deinit so I2C_NUM_0 never conflicts during OTA/mode switch
            M5.In_I2C.release();
            delay(5);
            esp_camera_deinit();
            _camRunning = false;
            delay(5);
            M5.In_I2C.begin();
            delay(10);
        }
    }

    // ------------------------------------------------------------------------
    // Core 0: Two-stage esp-dl Face + 5-Point Eye Landmark Detector
    // ------------------------------------------------------------------------
    bool ensureModelsLoaded() {
        if (_msrModel && _mnpModel) return true;
        if (_modelsFailed) return false;

        // Route all untyped C++ STL / esp-dl small allocations (<4KB) to 8 MB PSRAM instead of internal DRAM!
        // Explicit MALLOC_CAP_INTERNAL|DMA allocations from hardware drivers remain completely unaffected.
        heap_caps_malloc_extmem_enable(0);

        // Prebuilt Arduino-ESP32 esp-dl strips s8 Conv kernels + vision ops; register our S8ConvModule + Concat/Relu/PRelu!
        gEyeBreadcrumb = 0x6110;
        auto* creator = dl::module::ModuleCreator::get_instance();
        creator->register_dl_modules();
        creator->register_module("Conv",   dl::module::S8ConvModule::deserialize);
        creator->register_module("Concat", dl::module::Concat::deserialize);
        creator->register_module("Relu",   dl::module::Relu::deserialize);
        creator->register_module("PRelu",  dl::module::PRelu::deserialize);

        // Match Espressif human_face_detect: max_internal_size=0 (100% PSRAM, zero internal DRAM pressure!)
        gEyeBreadcrumb = 0x6111;
        _msrModel = new dl::Model(
            reinterpret_cast<const char*>(g_msr_face_model_espdl),
            fbs::MODEL_LOCATION_IN_FLASH_RODATA,
            0,
            dl::MEMORY_MANAGER_GREEDY,
            nullptr,
            true);
        gEyeBreadcrumb = 0x6112;
        if (!_msrModel || !_msrModel->get_fbs_model() || _msrModel->get_inputs().empty() || !_msrModel->get_output("score0")) {
            heap_caps_malloc_extmem_enable(4096);
            _modelsFailed = true;
            _diagCode = DIAG_MSR_FAIL;
            return false;
        }
        _msrModel->minimize();
        gEyeBreadcrumb = 0x6113;
        _msrPre = new dl::image::ImagePreprocessor(_msrModel, {0, 0, 0}, {1, 1, 1}, true);
        // Low MSR proposal threshold (0.22) preserves dim/close-up faces; Stage-2 MNP P(face) + anatomy rejects non-faces
        _msrPost = new dl::detect::MSRPostprocessor(
            _msrModel, _msrPre, 0.22f, 0.50f, 6,
            {{8, 8, 9, 9, {{16, 16}, {32, 32}}},
             {16, 16, 9, 9, {{64, 64}, {128, 128}}}});

        // NOTE: _msrModel->minimize() calls ModuleCreator::get_instance()->clear()!
        // Re-register our S8ConvModule + PRelu right before loading MNP!
        gEyeBreadcrumb = 0x6114;
        creator->register_dl_modules();
        creator->register_module("Conv",  dl::module::S8ConvModule::deserialize);
        creator->register_module("PRelu", dl::module::PRelu::deserialize);
        _mnpModel = new dl::Model(
            reinterpret_cast<const char*>(g_mnp_face_model_espdl),
            fbs::MODEL_LOCATION_IN_FLASH_RODATA,
            0,
            dl::MEMORY_MANAGER_GREEDY,
            nullptr,
            true);
        gEyeBreadcrumb = 0x6115;
        if (!_mnpModel || !_mnpModel->get_fbs_model() || _mnpModel->get_inputs().empty() ||
            !_mnpModel->get_output("score") || !_mnpModel->get_output("box") || !_mnpModel->get_output("landmark")) {
            heap_caps_malloc_extmem_enable(4096);
            _modelsFailed = true;
            _diagCode = DIAG_MNP_FAIL;
            return false;
        }
        _mnpModel->minimize();
        gEyeBreadcrumb = 0x6116;
        _mnpPre = new dl::image::ImagePreprocessor(_mnpModel, {0, 0, 0}, {1, 1, 1}, true);

        heap_caps_malloc_extmem_enable(4096);
        return true;
    }

    static inline float dequantElem(const dl::TensorBase* t, int idx) {
        float sc = DL_SCALE(t->exponent);
        if (t->dtype == dl::DATA_TYPE_INT8) {
            return dl::dequantize(static_cast<const int8_t*>(t->data)[idx], sc);
        }
        return dl::dequantize(static_cast<const int16_t*>(t->data)[idx], sc);
    }

    // Directly evaluate Stage-2 MNP on MSR candidates (bypasses buggy Espressif MNPPostprocessor max_score)
    bool runMnpPass(const dl::image::img_t& passImg,
                    const std::list<dl::detect::result_t>& candidates,
                    bool isZoomOut,
                    bool hasPrev,
                    float prevU,
                    float prevV,
                    float& outBestProb,
                    EyeSample& out) {
        bool found = false;
        float bestMetric = -1.0f;
        int ran = 0;

        dl::TensorBase* scT = _mnpModel->get_output("score");
        dl::TensorBase* bxT = _mnpModel->get_output("box");
        dl::TensorBase* lmT = _mnpModel->get_output("landmark");
        if (!scT || !bxT || !lmT || !scT->data || !bxT->data || !lmT->data) return false;

        for (const auto& cand : candidates) {
            if (_taskStopReq) break;
            if (ran >= 5) break;
            if (cand.box.size() < 4) continue;
            int cx = (cand.box[0] + cand.box[2]) >> 1;
            int cy = (cand.box[1] + cand.box[3]) >> 1;
            int side = std::max(cand.box[2] - cand.box[0], cand.box[3] - cand.box[1]);
            if (side < 16) continue;
            int x0 = cx - (side >> 1);
            int y0 = cy - (side >> 1);
            int x1 = x0 + side;
            int y1 = y0 + side;
            if (x0 < 0) x0 = 0;
            if (y0 < 0) y0 = 0;
            if (x1 > static_cast<int>(passImg.width) - 1) x1 = static_cast<int>(passImg.width) - 1;
            if (y1 > static_cast<int>(passImg.height) - 1) y1 = static_cast<int>(passImg.height) - 1;
            if (x1 - x0 < 14 || y1 - y0 < 14) continue;

            std::vector<int> sqBox = {x0, y0, x1, y1};
            gEyeBreadcrumb = 0x6024;
            _mnpPre->preprocess(passImg, sqBox);
            gEyeBreadcrumb = 0x6025;
            _mnpModel->run();
            ran++;

            // True face probability P(face) = softmax(score)[1] (s0 = background, s1 = face)
            float s0 = dequantElem(scT, 0);
            float s1 = dequantElem(scT, 1);
            float diff = s0 - s1;
            if (diff > 20.0f) diff = 20.0f;
            if (diff < -20.0f) diff = -20.0f;
            float pFace = 1.0f / (1.0f + expf(diff));
            if (pFace > outBestProb) outBestProb = pFace;
            if (pFace < 0.55f) continue;

            float invSX = _mnpPre->get_resize_scale_x(true);
            float invSY = _mnpPre->get_resize_scale_y(true);
            int tlX = _mnpPre->get_crop_area_top_left_x();
            int tlY = _mnpPre->get_crop_area_top_left_y();

            float b0 = dequantElem(bxT, 0);
            float b1 = dequantElem(bxT, 1);
            float b2 = dequantElem(bxT, 2);
            float b3 = dequantElem(bxT, 3);
            int rx0 = static_cast<int>(48.0f * b0 * invSX + tlX);
            int ry0 = static_cast<int>(48.0f * b1 * invSY + tlY);
            int rx1 = static_cast<int>((48.0f * b2 + 48.0f) * invSX + tlX);
            int ry1 = static_cast<int>((48.0f * b3 + 48.0f) * invSY + tlY);

            // Keypoint order: [0,1]=left_eye, [2,3]=left_mouth, [4,5]=nose, [6,7]=right_eye, [8,9]=right_mouth
            int kx[5], ky[5];
            for (int k = 0; k < 5; ++k) {
                kx[k] = static_cast<int>(48.0f * dequantElem(lmT, k * 2) * invSX + tlX);
                ky[k] = static_cast<int>(48.0f * dequantElem(lmT, k * 2 + 1) * invSY + tlY);
            }

            // Anatomical landmark sanity filter (verified 0 false positives across non-face scenes)
            float bw = static_cast<float>(rx1 - rx0);
            float bh = static_cast<float>(ry1 - ry0);
            if (bw < 16.0f || bh < 16.0f) continue;
            float aspect = bw / bh;
            if (aspect < 0.50f || aspect > 1.70f) continue;

            float lx = static_cast<float>(kx[0]), ly = static_cast<float>(ky[0]);
            float lmx = static_cast<float>(kx[1]), lmy = static_cast<float>(ky[1]);
            float nx = static_cast<float>(kx[2]), ny = static_cast<float>(ky[2]);
            float rx = static_cast<float>(kx[3]), ry = static_cast<float>(ky[3]);
            float rmx = static_cast<float>(kx[4]), rmy = static_cast<float>(ky[4]);

            float dxE = rx - lx;
            float dyE = ry - ly;
            if (dxE <= 0.0f) continue;
            float sep = sqrtf(dxE * dxE + dyE * dyE);
            float eyeMidY = 0.5f * (ly + ry);
            float mouthMidY = 0.5f * (lmy + rmy);
            float relEyeY = (eyeMidY - static_cast<float>(ry0)) / bh;

            if (sep < 0.18f * bw || sep > 0.78f * bw) continue;
            if (fabsf(dyE) > 0.50f * sep) continue;
            if (relEyeY < 0.10f || relEyeY > 0.62f) continue;
            if (ny <= eyeMidY + 0.5f) continue;
            if (mouthMidY <= ny - 0.5f) continue;
            if (nx < static_cast<float>(rx0) - 4.0f || nx > static_cast<float>(rx1) + 4.0f) continue;

            // Map 0.50x padded canvas coordinates (center 80x60 at offset 40,30) back to 160x120 camera space
            if (isZoomOut) {
                rx0 = (rx0 - 40) * 2;
                ry0 = (ry0 - 30) * 2;
                rx1 = (rx1 - 40) * 2;
                ry1 = (ry1 - 30) * 2;
                for (int k = 0; k < 5; ++k) {
                    kx[k] = (kx[k] - 40) * 2;
                    ky[k] = (ky[k] - 30) * 2;
                }
            }

            float mappedW = static_cast<float>(rx1 - rx0);
            float mappedH = static_cast<float>(ry1 - ry0);
            float eyeU = 0.5f * static_cast<float>(kx[0] + kx[3]);
            float eyeV = 0.5f * static_cast<float>(ky[0] + ky[3]);
            float metric = mappedW * mappedH * (0.5f + 0.5f * pFace);
            if (hasPrev) {
                float dx = eyeU - prevU;
                float dy = eyeV - prevV;
                metric *= (1.0f + 0.35f * expf(-sqrtf(dx * dx + dy * dy) * 0.03f));
            }

            if (metric > bestMetric) {
                bestMetric = metric;
                found = true;
                out.valid = true;
                out.score = pFace;
                out.box[0] = static_cast<int16_t>(rx0);
                out.box[1] = static_cast<int16_t>(ry0);
                out.box[2] = static_cast<int16_t>(rx1);
                out.box[3] = static_cast<int16_t>(ry1);
                out.leX = static_cast<int16_t>(kx[0]);
                out.leY = static_cast<int16_t>(ky[0]);
                out.lmX = static_cast<int16_t>(kx[1]);
                out.lmY = static_cast<int16_t>(ky[1]);
                out.noseX = static_cast<int16_t>(kx[2]);
                out.noseY = static_cast<int16_t>(ky[2]);
                out.reX = static_cast<int16_t>(kx[3]);
                out.reY = static_cast<int16_t>(ky[3]);
                out.rmX = static_cast<int16_t>(kx[4]);
                out.rmY = static_cast<int16_t>(ky[4]);
                out.hasEyes = true;
            }
        }
        return found;
    }

    static void trackTaskEntry(void* arg) {
        auto* self = static_cast<EyeTrackSnowglobeController*>(arg);
        self->trackTaskLoop();
        self->_taskRunning = false;
        vTaskDelete(nullptr);
    }

    void trackTaskLoop() {
        gEyeBreadcrumb = 0x6010;
        bool modelsOk = ensureModelsLoaded();
        if (modelsOk) {
            _diagCode = DIAG_RUNNING;
        }

        float prevU = 80.0f, prevV = 60.0f;
        bool hasPrev = false;
        uint32_t hzWinMs = millis();
        uint32_t hzFrames = 0;
        float curHz = 0.0f;

        while (!_taskStopReq) {
            gEyeBreadcrumb = 0x6020;
            camera_fb_t* fb = esp_camera_fb_get();
            if (!fb) {
                if (_camFrames == 0) _diagCode = DIAG_NO_FB;
                vTaskDelay(pdMS_TO_TICKS(15));
                continue;
            }
            // Snapshot servo angles right at capture time so servo motion during inference never smears world-space eye!
            const int16_t capYaw = _servoYawTenths;
            const int16_t capPitch = _servoPitchTenths;
            _camFrames = _camFrames + 1;
            if (modelsOk) _diagCode = DIAG_RUNNING;

            // Optional 64x48 debug thumbnail downscale (very cheap: 3072 pixels)
            if (_showPip && _pipBuf && fb->width == 160 && fb->height == 120 && fb->len >= 160 * 120 * 2) {
                const uint16_t* src = reinterpret_cast<const uint16_t*>(fb->buf);
                for (int y = 0; y < kPipH; ++y) {
                    int sy = (y * 120) / kPipH;
                    const uint16_t* srow = src + sy * 160;
                    uint16_t* drow = _pipBuf + y * kPipW;
                    for (int x = 0; x < kPipW; ++x) {
                        int sx = (x * 160) / kPipW;
                        drow[x] = srow[sx];
                    }
                }
                _pipHasFrame = true;
            }

            if (!modelsOk) {
                esp_camera_fb_return(fb);
                vTaskDelay(pdMS_TO_TICKS(30));
                continue;
            }

            dl::image::img_t img{};
            img.data = fb->buf;
            img.width = static_cast<uint16_t>(fb->width);
            img.height = static_cast<uint16_t>(fb->height);
            img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE;

            // Pass 1: Native 160x120 (medium & far viewing distance ~35-120 cm)
            gEyeBreadcrumb = 0x6021;
            _msrPost->clear_result();
            _msrPre->preprocess(img);
            gEyeBreadcrumb = 0x6022;
            _msrModel->run();
            gEyeBreadcrumb = 0x6023;
            _msrPost->postprocess();
            auto& candidates = _msrPost->get_result(img.width, img.height);
            uint8_t totalCands = static_cast<uint8_t>(candidates.size());

            EyeSample out{};
            out.stampMs = millis();
            out.detHz = curHz;
            out.capYawTenths = capYaw;
            out.capPitchTenths = capPitch;
            float bestFaceProb = 0.0f;
            bool usedZoomOut = false;

            bool locked = false;
            if (!_taskStopReq && !candidates.empty()) {
                locked = runMnpPass(img, candidates, false, hasPrev, prevU, prevV, bestFaceProb, out);
            }

            // Pass 2: 0.50x padded close-up fallback (~15-35 cm — typical distance for a 2" StackChan screen!)
            if (!_taskStopReq && !locked && _zoomBuf && fb->width == 160 && fb->height == 120 && fb->len >= 160 * 120 * 2) {
                vTaskDelay(1); // Keep Core 0 IDLE/BLE responsive between passes
                const uint16_t* src = reinterpret_cast<const uint16_t*>(fb->buf);
                for (int y = 0; y < 60; ++y) {
                    const uint16_t* srow = src + (y * 2) * 160;
                    uint16_t* drow = _zoomBuf + (30 + y) * 160 + 40;
                    for (int x = 0; x < 80; ++x) {
                        drow[x] = srow[x * 2];
                    }
                }
                dl::image::img_t zImg{};
                zImg.data = _zoomBuf;
                zImg.width = 160;
                zImg.height = 120;
                zImg.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB565BE;

                gEyeBreadcrumb = 0x6026;
                _msrPost->clear_result();
                _msrPre->preprocess(zImg);
                _msrModel->run();
                _msrPost->postprocess();
                auto& zCands = _msrPost->get_result(zImg.width, zImg.height);
                totalCands = static_cast<uint8_t>(std::min<size_t>(255, totalCands + zCands.size()));
                if (!zCands.empty()) {
                    locked = runMnpPass(zImg, zCands, true, hasPrev, prevU, prevV, bestFaceProb, out);
                    if (locked) usedZoomOut = true;
                }
            }

            _lastCandCount = totalCands;
            _lastFaceProbPct = static_cast<uint8_t>(std::min(99, std::max(0, static_cast<int>(bestFaceProb * 100.0f + 0.5f))));
            _lastUsedZoomOut = usedZoomOut;

            gEyeBreadcrumb = 0x6027;
            if (locked && out.valid) {
                float boxW = static_cast<float>(out.box[2] - out.box[0]);
                float dxE = static_cast<float>(out.reX - out.leX);
                float dyE = static_cast<float>(out.reY - out.leY);
                float sep = sqrtf(dxE * dxE + dyE * dyE);
                float eyeU = 0.5f * static_cast<float>(out.leX + out.reX);
                float eyeV = 0.5f * static_cast<float>(out.leY + out.reY);
                float ipdPx = 0.62f * sep + 0.38f * (0.37f * boxW);

                prevU = eyeU;
                prevV = eyeV;
                hasPrev = true;

                // Convert image-space (eyeU, eyeV, ipdPx) -> physical 3D eye coordinates in SCREEN-CENTER frame!
                // M5Stack CoreS3 2.0" LCD: half-height = 15.3 mm = 1.0 unit; human IPD ≈ 63 mm ≈ 4.12 units
                // GC0308 @ 160x120: calibrated pinhole focal length fPx = 172 * (camFovPct / 100)
                const float fPx = 172.0f * (static_cast<float>(_camFovPct) * 0.01f);
                float clampedIpd = (ipdPx < 8.0f) ? 8.0f : ((ipdPx > 95.0f) ? 95.0f : ipdPx);
                float rawZ = (fPx * 4.12f) / clampedIpd;
                if (rawZ < 10.0f) rawZ = 10.0f;
                if (rawZ > 56.0f) rawZ = 56.0f;

                // Default GC0308 (hmirror=0): viewer moving RIGHT (screen +X) shifts face LEFT in camera image (u < 80)
                float xSign = _flipX ? 1.0f : -1.0f;
                float camEx = ((eyeU - 80.0f) / fPx) * rawZ * xSign;
                float camEy = -((eyeV - 60.0f) / fPx) * rawZ;

                out.camEx = camEx;
                out.camEy = camEy;
                out.rawEz = rawZ;
                // Add calibrated physical camera offset relative to LCD center (CoreS3 bottom bezel ≈ -1.35 half-heights)
                out.rawEx = camEx + _camOffX;
                out.rawEy = camEy + _camOffY;
            }

            esp_camera_fb_return(fb);

            hzFrames++;
            uint32_t now = millis();
            if (now - hzWinMs >= 1000) {
                curHz = (hzFrames * 1000.0f) / static_cast<float>(now - hzWinMs);
                hzFrames = 0;
                hzWinMs = now;
                out.detHz = curHz;
            }

            portENTER_CRITICAL(&_eyeMux);
            if (out.valid) {
                _latestEye = out;
            } else {
                _latestEye.valid = false;
                _latestEye.detHz = curHz;
            }
            portEXIT_CRITICAL(&_eyeMux);

            vTaskDelay(pdMS_TO_TICKS(10));
        }
    }

    // ------------------------------------------------------------------------
    // Core 1: Smooth Eye Filter + 3D Snow Globe Scene & Physics
    // ------------------------------------------------------------------------
    void initSceneData() {
        _rng = 0x5A0B2026u;
        // Initialize 140 3D snowflakes uniformly inside the spherical glass dome
        if (_flakes) {
            for (int i = 0; i < kNumFlakes; ++i) {
                respawnFlakeInsideDome(i, true);
            }
        }

        // Initialize 24 3D fairy lights spiraled around the 3D pine tree in ORNAMENT-LOCAL coordinates (relative to globe center)
        for (int i = 0; i < kNumLights; ++i) {
            float t = static_cast<float>(i) / static_cast<float>(kNumLights - 1); // 0=bottom -> 1=top
            float ly = kLocalFloorY + 0.17f + t * 0.86f;
            float r = (0.43f * (1.0f - t) + 0.055f);
            float ang = t * 14.5f + 0.4f;
            _lights[i].x = -0.10f + cosf(ang) * r;
            _lights[i].y = ly;
            _lights[i].z = -0.04f + sinf(ang) * r;
            _lights[i].colorIdx = static_cast<uint8_t>(i & 3);
            _lights[i].phaseOff = static_cast<uint8_t>((i * 7) & 31);
        }
    }

    // StackChan kinematic transforms between Head/Screen frame and stationary Base frame:
    //   yaw > 0 turns head to robot's right (viewer's left, -X in base) -> R_y(-yaw)
    //   pitch > 0 tilts head upward (+Y in base) -> R_x(-pitch)
    //   Head -> Base: R_y(-yaw) * R_x(-pitch);  Base -> Head: R_x(+pitch) * R_y(+yaw)
    static inline Vec3 headToBase(const Vec3& v, float yawRad, float pitchRad) {
        float cp = cosf(pitchRad), sp = sinf(pitchRad);
        float x1 = v.x;
        float y1 = v.y * cp + v.z * sp;
        float z1 = -v.y * sp + v.z * cp;
        float cy = cosf(yawRad), sy = sinf(yawRad);
        return { x1 * cy - z1 * sy, y1, x1 * sy + z1 * cy };
    }

    static inline Vec3 baseToHead(const Vec3& v, float yawRad, float pitchRad) {
        float cy = cosf(yawRad), sy = sinf(yawRad);
        float x1 = v.x * cy + v.z * sy;
        float y1 = v.y;
        float z1 = -v.x * sy + v.z * cy;
        float cp = cosf(pitchRad), sp = sinf(pitchRad);
        return { x1, y1 * cp - z1 * sp, y1 * sp + z1 * cp };
    }

    // Transform an ornament-local point (relative to globe center) into display 3D coordinates using gravity-aligned basis
    inline Vec3 ornPoint(float lx, float ly, float lz) const {
        return {
            kGlobeCx + _ornR.x * lx + _ornU.x * ly + _ornF.x * lz,
            kGlobeCy + _ornR.y * lx + _ornU.y * ly + _ornF.y * lz,
            kGlobeCz + _ornR.z * lx + _ornU.z * ly + _ornF.z * lz
        };
    }

    void updateOrnamentBasis(float gxDir, float gyDir, float gzDir, float dtSec) {
        // Real-world UP in display space is opposite gravity
        Vec3 u = {-gxDir, -gyDir, -gzDir};
        float uLen = sqrtf(u.x * u.x + u.y * u.y + u.z * u.z);
        if (uLen < 1e-4f) u = {0.0f, 1.0f, 0.0f};
        else { u.x /= uLen; u.y /= uLen; u.z /= uLen; }

        // Gently keep ornament front facing display +Z when screen isn't flat on its back/face,
        // while parallel-transporting _ornF smoothly with zero gimbal lock at ANY roll/pitch/inversion!
        Vec3 fHint = _ornF;
        if (fabsf(u.z) < 0.85f) {
            float w = 1.0f - expf(-3.5f * dtSec);
            fHint.x += (0.0f - fHint.x) * w;
            fHint.y += (0.0f - fHint.y) * w;
            fHint.z += (1.0f - fHint.z) * w;
        }
        // Project fHint onto plane perpendicular to u
        float dotFU = fHint.x * u.x + fHint.y * u.y + fHint.z * u.z;
        Vec3 f = { fHint.x - u.x * dotFU, fHint.y - u.y * dotFU, fHint.z - u.z * dotFU };
        float fLen = sqrtf(f.x * f.x + f.y * f.y + f.z * f.z);
        if (fLen < 1e-4f) {
            // Fallback orthogonal vector if fHint aligned with u
            Vec3 ref = (fabsf(u.x) < 0.8f) ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 1.0f, 0.0f};
            f = {
                u.y * ref.z - u.z * ref.y,
                u.z * ref.x - u.x * ref.z,
                u.x * ref.y - u.y * ref.x
            };
            fLen = sqrtf(f.x * f.x + f.y * f.y + f.z * f.z);
        }
        f.x /= fLen; f.y /= fLen; f.z /= fLen;

        // Right-handed basis: R = U x F (upright: (0,1,0) x (0,0,1) = (1,0,0)), then F = R x U
        Vec3 r = {
            u.y * f.z - u.z * f.y,
            u.z * f.x - u.x * f.z,
            u.x * f.y - u.y * f.x
        };
        float rLen = sqrtf(r.x * r.x + r.y * r.y + r.z * r.z);
        if (rLen > 1e-4f) { r.x /= rLen; r.y /= rLen; r.z /= rLen; }
        f = {
            r.y * u.z - r.z * u.y,
            r.z * u.x - r.x * u.z,
            r.x * u.y - r.y * u.x
        };

        _ornR = r;
        _ornU = u;
        _ornF = f;
    }

    void respawnFlakeInsideDome(int idx, bool randomY) {
        auto& f = _flakes[idx];
        float maxR = kGlobeR - 0.05f;
        float x, y, z;
        for (int tries = 0; tries < 12; ++tries) {
            x = (rand01() * 2.0f - 1.0f) * maxR;
            y = randomY ? ((rand01() * 2.0f - 1.0f) * maxR) : (0.15f + rand01() * (maxR - 0.18f));
            z = (rand01() * 2.0f - 1.0f) * maxR;
            if (x * x + y * y + z * z <= maxR * maxR && (kGlobeCy + y) > (kSnowFloorY + 0.03f)) {
                break;
            }
        }
        f.x = kGlobeCx + x;
        f.y = kGlobeCy + y;
        f.z = kGlobeCz + z;
        f.vx = 0.0f;
        f.vy = -0.14f - rand01() * 0.16f;
        f.vz = 0.0f;
        f.mass = 0.70f + rand01() * 0.65f;
        f.phase = rand01() * 6.28318f;
        f.baseR = (idx % 5 == 0) ? 2.1f : ((idx % 2 == 0) ? 1.55f : 1.15f);
        f.settled = false;
    }

    void updateEyeFilter(const EyeSample& sample, int16_t curYawTenths, int16_t curPitchTenths,
                         float dtSec, uint32_t nowMs) {
        constexpr float kDeg10ToRad = 3.14159265f / 1800.0f;
        _trackHz = sample.detHz;
        bool freshLock = sample.valid && (nowMs - sample.stampMs < 450);
        if (freshLock) {
            _lastLockMs = nowMs;
            // Only incorporate each unique camera detection once into the base-frame viewer position estimate
            if (sample.stampMs != _lastSampleMs) {
                _lastSampleMs = sample.stampMs;
                float capYawRad = static_cast<float>(sample.capYawTenths) * kDeg10ToRad;
                float capPitchRad = static_cast<float>(sample.capPitchTenths) * kDeg10ToRad;
                Vec3 measBase = headToBase({sample.rawEx, sample.rawEy, sample.rawEz}, capYawRad, capPitchRad);

                if (!_hasWorldEye) {
                    _worldEyeBase = measBase;
                    _hasWorldEye = true;
                } else {
                    // Adaptive One-Euro smoothing in base frame: steady when viewer is still, snappy when leaning
                    float dx = measBase.x - _worldEyeBase.x;
                    float dy = measBase.y - _worldEyeBase.y;
                    float dz = measBase.z - _worldEyeBase.z;
                    float sp = sqrtf(dx * dx + dy * dy);
                    float aXY = constrain(0.28f + sp * 0.06f, 0.28f, 0.85f);
                    float aZ  = constrain(0.18f + fabsf(dz) * 0.03f, 0.18f, 0.70f);
                    _worldEyeBase.x += dx * aXY;
                    _worldEyeBase.y += dy * aXY;
                    _worldEyeBase.z += dz * aZ;
                }
            }
        }
        _faceLockedUi = (nowMs - _lastLockMs < 600) && (_lastLockMs != 0);

        float gain = static_cast<float>(_depthGainPct) * 0.01f;
        float targetX, targetY, targetZ;

        if (_hasWorldEye) {
            // Project persistent base-frame viewer position into CURRENT screen orientation via live servo angles!
            // Continues tracking the user's true perspective even when servos move and eyes leave the camera FOV.
            float curYawRad = static_cast<float>(curYawTenths) * kDeg10ToRad;
            float curPitchRad = static_cast<float>(curPitchTenths) * kDeg10ToRad;
            Vec3 eyeScreen = baseToHead(_worldEyeBase, curYawRad, curPitchRad);

            // UNIFORM angle-preserving scaling of (X, Y, Z) so viewing angle = atan(X/Z) is NEVER distorted!
            // depthGainPct = 100% -> natural physical window depth; higher -> deeper diorama pop.
            float safeZ = fmaxf(eyeScreen.z, 2.0f);
            float virtZ = constrain(safeZ / (3.2f * gain), 2.1f, 11.5f);
            float uScale = virtZ / safeZ;
            targetX = constrain(eyeScreen.x * uScale, -6.2f, 6.2f);
            targetY = constrain(eyeScreen.y * uScale, -4.4f, 4.4f);
            targetZ = virtZ;
        } else {
            // Gentle idle peek ONLY before the very first eye detection
            float t = nowMs * 0.00075f;
            targetX = sinf(t) * 0.72f;
            targetY = 0.14f + sinf(t * 2.0f) * 0.24f;
            targetZ = 4.65f + cosf(t * 0.65f) * 0.35f;
        }

        if (!_eyeFilterInit) {
            _eyeX = targetX;
            _eyeY = targetY;
            _eyeZ = targetZ;
            _eyeFilterInit = true;
            return;
        }

        // Fast, silky display-frame smoothing (~30 Hz servo steps stay ultra-fluid with zero lag!)
        float dx = targetX - _eyeX;
        float dy = targetY - _eyeY;
        float dz = targetZ - _eyeZ;
        float speedXY = sqrtf(dx * dx + dy * dy);
        float cutoffXY = _hasWorldEye ? (16.0f + speedXY * 18.0f) : 6.0f;
        if (cutoffXY > 36.0f) cutoffXY = 36.0f;
        float alphaXY = 1.0f - expf(-cutoffXY * dtSec);
        float alphaZ  = 1.0f - expf(-(12.0f + fabsf(dz) * 8.0f) * dtSec);

        _eyeX += dx * alphaXY;
        _eyeY += dy * alphaXY;
        _eyeZ += dz * alphaZ;
    }

    void updateSnowPhysics3D(float ax, float ay, float az,
                             float gx, float gy, float gz,
                             float dtSec, uint32_t nowMs) {
        if (!_flakes) return;
        // CoreS3/StackChan IMU axes -> 3D world axes (+X right, +Y up, +Z toward viewer):
        // Upright at rest: ay ≈ +1g (pointing up in BMI270 screen frame), so gravity pulls in -Y.
        float wx = -ax;
        float wy = -ay;
        float wz = -az;

        if (!_imuPrimed) {
            _gravX = wx; _gravY = wy; _gravZ = wz;
            _prevGx = gx; _prevGy = gy; _prevGz = gz;
            _imuPrimed = true;
        }

        // Low-pass filter to separate steady gravity vector from dynamic linear shake!
        float lp = 1.0f - expf(-5.0f * dtSec);
        _gravX += (wx - _gravX) * lp;
        _gravY += (wy - _gravY) * lp;
        _gravZ += (wz - _gravZ) * lp;

        float linX = wx - _gravX;
        float linY = wy - _gravY;
        float linZ = wz - _gravZ;
        float linMag = sqrtf(linX * linX + linY * linY + linZ * linZ);
        float gyroMag = sqrtf(gx * gx + gy * gy + gz * gz);

        // Normalize gravity direction & update gravity-aligned 3D ornament orientation basis
        float gLen = sqrtf(_gravX * _gravX + _gravY * _gravY + _gravZ * _gravZ);
        float gxDir = (gLen > 0.15f) ? (_gravX / gLen) : 0.0f;
        float gyDir = (gLen > 0.15f) ? (_gravY / gLen) : -1.0f;
        float gzDir = (gLen > 0.15f) ? (_gravZ / gLen) : 0.0f;
        updateOrnamentBasis(gxDir, gyDir, gzDir, dtSec);

        // Manual shake trigger from web UI or double-tap
        float manualBurst = _manualShakePending;
        if (manualBurst > 0.0f) {
            _manualShakePending = 0.0f;
            _blizzard = fminf(1.0f, _blizzard + 0.85f * manualBurst);
            _swirl = fminf(2.2f, _swirl + 1.5f * manualBurst);
            for (int i = 0; i < kNumFlakes; ++i) {
                auto& f = _flakes[i];
                f.settled = false;
                f.vx += (rand01() - 0.5f) * 1.9f * manualBurst;
                f.vy += (0.85f + rand01() * 1.15f) * manualBurst;
                f.vz += (rand01() - 0.5f) * 1.9f * manualBurst;
            }
        }

        // Detect shake or brisk head twist after calm
        if (linMag < 0.08f && gyroMag < 18.0f) {
            _stillness = fminf(1.0f, _stillness + dtSec * 1.1f);
        } else {
            if (linMag > 0.22f) {
                float jolt = fminf(1.0f, (linMag - 0.16f) * 1.45f);
                float boost = jolt * (0.35f + 0.75f * _stillness);
                _blizzard = fminf(1.0f, _blizzard + boost);
                _swirl = fminf(2.2f, _swirl + boost * 1.6f);
                for (int i = 0; i < kNumFlakes; ++i) {
                    auto& f = _flakes[i];
                    f.settled = false;
                    f.vx += (linX * 1.15f + (rand01() - 0.5f) * 1.25f) * f.mass;
                    f.vy += (linY * 1.15f + 0.55f + rand01() * 0.85f) * boost;
                    f.vz += (linZ * 1.15f + (rand01() - 0.5f) * 1.25f) * f.mass;
                }
                _stillness *= 0.25f;
            } else if (gyroMag > 75.0f) {
                float spinBoost = fminf(0.45f, (gyroMag - 65.0f) * 0.004f) * (0.4f + 0.6f * _stillness);
                _blizzard = fminf(1.0f, _blizzard + spinBoost);
                _swirl = fminf(2.2f, _swirl + (gy >= 0 ? 1.0f : -1.0f) * spinBoost * 2.2f);
                _stillness *= 0.45f;
            }
        }

        // Smoothly decay flurry & swirl back to calm winter snowfall
        _blizzard *= expf(-0.18f * dtSec);
        _swirl *= expf(-0.35f * dtSec);
        if (_blizzard < 0.01f) _blizzard = 0.0f;

        // Angular-rate slosh impulse when rotating StackChan's head smoothly
        float dGy = gy - _prevGy;
        _prevGx = gx; _prevGy = gy; _prevGz = gz;
        float sloshX = constrain(-gy * 0.0045f - dGy * 0.002f + linX * 0.85f, -1.8f, 1.8f);
        float sloshY = constrain(-gx * 0.0038f + linY * 0.75f, -1.5f, 1.5f);
        float sloshZ = constrain(linZ * 0.75f, -1.5f, 1.5f);

        float drag = expf(-1.75f * dtSec);
        float maxR = kGlobeR - 0.045f;
        float maxR2 = maxR * maxR;
        float tSec = nowMs * 0.001f;

        for (int i = 0; i < kNumFlakes; ++i) {
            auto& f = _flakes[i];

            // Coordinates relative to globe center
            float rx = f.x - kGlobeCx;
            float ry = f.y - kGlobeCy;
            float rz = f.z - kGlobeCz;

            // Gentle swirling vortex tangent around real-world gravity UP axis (_ornU) during a shake
            float swirlVx = (_ornU.y * rz - _ornU.z * ry) * _swirl * 1.45f;
            float swirlVy = (_ornU.z * rx - _ornU.x * rz) * _swirl * 1.45f;
            float swirlVz = (_ornU.x * ry - _ornU.y * rx) * _swirl * 1.45f;

            // Calm drifting terminal velocity along true 3D gravity vector + gentle flutter
            float fallSpeed = (0.15f + 0.14f * f.mass) * (1.0f + _blizzard * 0.55f);
            float flutter = 0.08f + _blizzard * 0.24f;
            float targetVx = gxDir * fallSpeed + swirlVx + sloshX * f.mass + sinf(tSec * 1.7f + f.phase) * flutter;
            float targetVy = gyDir * fallSpeed + swirlVy + sloshY * f.mass + cosf(tSec * 1.3f + f.phase * 1.3f) * (flutter * 0.5f);
            float targetVz = gzDir * fallSpeed + swirlVz + sloshZ * f.mass + cosf(tSec * 1.5f + f.phase * 0.8f) * flutter;

            f.vx = targetVx + (f.vx - targetVx) * drag;
            f.vy = targetVy + (f.vy - targetVy) * drag;
            f.vz = targetVz + (f.vz - targetVz) * drag;

            f.x += f.vx * dtSec;
            f.y += f.vy * dtSec;
            f.z += f.vz * dtSec;

            // Keep inside 3D spherical glass shell (bounce smoothly off curved wall)
            rx = f.x - kGlobeCx;
            ry = f.y - kGlobeCy;
            rz = f.z - kGlobeCz;
            float dist2 = rx * rx + ry * ry + rz * rz;
            if (dist2 > maxR2) {
                float dist = sqrtf(dist2);
                float inv = 1.0f / dist;
                float nx = rx * inv, ny = ry * inv, nz = rz * inv;
                f.x = kGlobeCx + nx * maxR;
                f.y = kGlobeCy + ny * maxR;
                f.z = kGlobeCz + nz * maxR;
                float vn = f.vx * nx + f.vy * ny + f.vz * nz;
                if (vn > 0.0f) {
                    f.vx -= 1.35f * vn * nx;
                    f.vy -= 1.35f * vn * ny;
                    f.vz -= 1.35f * vn * nz;
                }
            }

            // Gravity-aligned snow floor recycling (works at ANY display tilt, roll, or upside-down!)
            rx = f.x - kGlobeCx;
            ry = f.y - kGlobeCy;
            rz = f.z - kGlobeCz;
            float heightUp = rx * _ornU.x + ry * _ornU.y + rz * _ornU.z;
            if (heightUp < kLocalFloorY + 0.02f) {
                // Recycle seamlessly near the gravity-top of the spherical dome so snow always falls downward!
                float ang = rand01() * 6.28318f;
                float rad = sqrtf(rand01()) * (maxR * 0.78f);
                float topH = sqrtf(fmaxf(0.01f, maxR2 - rad * rad)) * (0.65f + rand01() * 0.30f);
                Vec3 spawned = ornPoint(cosf(ang) * rad, topH, sinf(ang) * rad);
                f.x = spawned.x;
                f.y = spawned.y;
                f.z = spawned.z;
                float drop = 0.10f + rand01() * 0.10f;
                f.vx = gxDir * drop;
                f.vy = gyDir * drop;
                f.vz = gzDir * drop;
            }
        }
    }

    // True Off-Axis Head-Coupled Perspective Projection:
    // Ray from viewer eye (_eyeX, _eyeY, _eyeZ) through 3D point (x, y, z) intersects screen z = 0!
    inline bool project(float x, float y, float z, float& sx, float& sy, float& scale) const {
        float denom = _eyeZ - z;
        if (denom <= 0.15f) return false;
        float t = _eyeZ / denom;
        float px = _eyeX + (x - _eyeX) * t;
        float py = _eyeY + (y - _eyeY) * t;
        sx = 160.0f + px * 120.0f;
        sy = 120.0f - py * 120.0f;
        scale = t * 120.0f;
        return true;
    }

    inline float dist2FromEye(float x, float y, float z) const {
        float dx = x - _eyeX;
        float dy = y - _eyeY;
        float dz = z - _eyeZ;
        return dx * dx + dy * dy + dz * dz;
    }

    inline uint16_t shade565(uint8_t r, uint8_t g, uint8_t b, float shade) const {
        if (shade < 0.0f) shade = 0.0f;
        if (shade > 1.35f) shade = 1.35f;
        int rr = static_cast<int>(r * shade);
        int gg = static_cast<int>(g * shade);
        int bb = static_cast<int>(b * shade);
        if (rr > 255) rr = 255;
        if (gg > 255) gg = 255;
        if (bb > 255) bb = 255;
        return _spr.color565(static_cast<uint8_t>(rr), static_cast<uint8_t>(gg), static_cast<uint8_t>(bb));
    }

    void pushTri3D(const Vec3& a, const Vec3& b, const Vec3& c,
                   uint8_t r, uint8_t g, uint8_t bl,
                   bool cullBack = true, float ambient = 0.34f, float depthBias = 0.0f) {
        if (_drawCount >= 358) return;

        // Face normal (b - a) x (c - a)
        float ux = b.x - a.x, uy = b.y - a.y, uz = b.z - a.z;
        float vx = c.x - a.x, vy = c.y - a.y, vz = c.z - a.z;
        float nx = uy * vz - uz * vy;
        float ny = uz * vx - ux * vz;
        float nz = ux * vy - uy * vx;

        float cx = (a.x + b.x + c.x) * (1.0f / 3.0f);
        float cy = (a.y + b.y + c.y) * (1.0f / 3.0f);
        float cz = (a.z + b.z + c.z) * (1.0f / 3.0f);

        // View vector from triangle center to eye
        float ex = _eyeX - cx, ey = _eyeY - cy, ez = _eyeZ - cz;
        float facing = nx * ex + ny * ey + nz * ez;
        if (cullBack && facing <= 0.0f) return;
        if (!cullBack && facing < 0.0f) {
            nx = -nx; ny = -ny; nz = -nz;
        }

        float nLen = sqrtf(nx * nx + ny * ny + nz * nz);
        if (nLen < 1e-5f) return;
        float invN = 1.0f / nLen;
        nx *= invN; ny *= invN; nz *= invN;

        // Warm upper-left-front key light
        float ndl = nx * (-0.38f) + ny * 0.62f + nz * 0.68f;
        if (ndl < 0.0f) ndl = 0.0f;
        float lit = ambient + (1.0f - ambient) * ndl;

        float sx0, sy0, sx1, sy1, sx2, sy2, sc;
        if (!project(a.x, a.y, a.z, sx0, sy0, sc)) return;
        if (!project(b.x, b.y, b.z, sx1, sy1, sc)) return;
        if (!project(c.x, c.y, c.z, sx2, sy2, sc)) return;

        auto& item = _drawList[_drawCount++];
        item.depth2 = (ex * ex + ey * ey + ez * ez) + depthBias;
        item.kind = DRAW_TRI;
        item.x0 = static_cast<int16_t>(lroundf(sx0));
        item.y0 = static_cast<int16_t>(lroundf(sy0));
        item.x1 = static_cast<int16_t>(lroundf(sx1));
        item.y1 = static_cast<int16_t>(lroundf(sy1));
        item.x2 = static_cast<int16_t>(lroundf(sx2));
        item.y2 = static_cast<int16_t>(lroundf(sy2));
        item.color = shade565(r, g, bl, lit);
        item.color2 = 0;
        item.r = 0;
        item.extra = 0;
    }

    void pushQuad3D(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d,
                    uint8_t r, uint8_t g, uint8_t bl,
                    bool cullBack = true, float ambient = 0.34f, float depthBias = 0.0f) {
        pushTri3D(a, b, c, r, g, bl, cullBack, ambient, depthBias);
        pushTri3D(a, c, d, r, g, bl, cullBack, ambient, depthBias);
    }

    void pushOrnBox3D(float cx, float cy, float cz, float hx, float hy, float hz,
                      uint8_t r, uint8_t g, uint8_t b,
                      uint8_t ribR, uint8_t ribG, uint8_t ribB) {
        Vec3 p000 = ornPoint(cx - hx, cy - hy, cz - hz);
        Vec3 p100 = ornPoint(cx + hx, cy - hy, cz - hz);
        Vec3 p110 = ornPoint(cx + hx, cy + hy, cz - hz);
        Vec3 p010 = ornPoint(cx - hx, cy + hy, cz - hz);
        Vec3 p001 = ornPoint(cx - hx, cy - hy, cz + hz);
        Vec3 p101 = ornPoint(cx + hx, cy - hy, cz + hz);
        Vec3 p111 = ornPoint(cx + hx, cy + hy, cz + hz);
        Vec3 p011 = ornPoint(cx - hx, cy + hy, cz + hz);

        // Front (+Z), Back (-Z), Right (+X), Left (-X), Top (+Y), Bottom (-Y)
        pushQuad3D(p001, p101, p111, p011, r, g, b);
        pushQuad3D(p100, p000, p010, p110, r, g, b);
        pushQuad3D(p101, p100, p110, p111, r, g, b);
        pushQuad3D(p000, p001, p011, p010, r, g, b);
        pushQuad3D(p011, p111, p110, p010, r, g, b, true, 0.45f);
        pushQuad3D(p000, p100, p101, p001, r, g, b, true, 0.28f);

        // Ribbon band slightly proud of top & front faces
        float rw = hx * 0.22f;
        float eps = 0.005f;
        pushQuad3D(ornPoint(cx - rw, cy + hy + eps, cz + hz + eps),
                   ornPoint(cx + rw, cy + hy + eps, cz + hz + eps),
                   ornPoint(cx + rw, cy + hy + eps, cz - hz - eps),
                   ornPoint(cx - rw, cy + hy + eps, cz - hz - eps),
                   ribR, ribG, ribB, false, 0.65f, -0.02f);
        pushQuad3D(ornPoint(cx - rw, cy - hy, cz + hz + eps),
                   ornPoint(cx + rw, cy - hy, cz + hz + eps),
                   ornPoint(cx + rw, cy + hy + eps, cz + hz + eps),
                   ornPoint(cx - rw, cy + hy + eps, cz + hz + eps),
                   ribR, ribG, ribB, true, 0.60f, -0.02f);
    }

    void pushSphereDot(float x, float y, float z, float worldR,
                       uint16_t mainCol, uint16_t hiCol = 0, float depthBias = 0.0f) {
        if (_drawCount >= 358) return;
        float sx, sy, sc;
        if (!project(x, y, z, sx, sy, sc)) return;
        int pxR = static_cast<int>(lroundf(worldR * sc));
        if (pxR < 1) pxR = 1;
        if (pxR > 48) pxR = 48;
        auto& item = _drawList[_drawCount++];
        item.depth2 = dist2FromEye(x, y, z) + depthBias;
        item.kind = DRAW_CIRCLE;
        item.x0 = static_cast<int16_t>(lroundf(sx));
        item.y0 = static_cast<int16_t>(lroundf(sy));
        item.color = mainCol;
        item.color2 = hiCol;
        item.r = static_cast<uint8_t>(pxR);
        item.extra = (hiCol != 0) ? 1 : 0;
    }

    // Draw recessed 3D holographic diorama shadow-box from screen plane z=0 back to z=-2.8
    void drawRecessedChamber(uint32_t nowMs) {
        auto& s = _spr;
        s.fillSprite(s.color565(4, 7, 18));

        constexpr float kW2 = 1.3333f;
        constexpr float kH2 = 1.0f;
        constexpr float kBackZ = -2.85f;

        // Project back wall corners
        float bx0, by0, bx1, by1, bx2, by2, bx3, by3, sc;
        project(-kW2,  kH2, kBackZ, bx0, by0, sc); // top-left
        project( kW2,  kH2, kBackZ, bx1, by1, sc); // top-right
        project( kW2, -kH2, kBackZ, bx2, by2, sc); // bot-right
        project(-kW2, -kH2, kBackZ, bx3, by3, sc); // bot-left

        // Subtle warm/deep floor polygon from front screen bottom edge to back floor edge
        uint16_t floorCol = s.color565(12, 18, 36);
        s.fillTriangle(0, kH - 1, kW - 1, kH - 1, static_cast<int>(bx2), static_cast<int>(by2), floorCol);
        s.fillTriangle(0, kH - 1, static_cast<int>(bx2), static_cast<int>(by2), static_cast<int>(bx3), static_cast<int>(by3), floorCol);

        // Recessed depth rings (classic head-coupled perspective depth anchor!)
        static constexpr float kRings[4] = {-0.70f, -1.40f, -2.10f, kBackZ};
        for (int r = 0; r < 4; ++r) {
            float z = kRings[r];
            float x0, y0, x1, y1, x2, y2, x3, y3;
            project(-kW2,  kH2, z, x0, y0, sc);
            project( kW2,  kH2, z, x1, y1, sc);
            project( kW2, -kH2, z, x2, y2, sc);
            project(-kW2, -kH2, z, x3, y3, sc);

            uint8_t br = static_cast<uint8_t>(52 - r * 9);
            uint16_t wallLine = s.color565(br / 2, br, static_cast<uint8_t>(br + 36));
            uint16_t floorLine = s.color565(br, static_cast<uint8_t>(br + 18), static_cast<uint8_t>(br + 54));
            s.drawLine(static_cast<int>(x0), static_cast<int>(y0), static_cast<int>(x1), static_cast<int>(y1), wallLine);
            s.drawLine(static_cast<int>(x1), static_cast<int>(y1), static_cast<int>(x2), static_cast<int>(y2), wallLine);
            s.drawLine(static_cast<int>(x3), static_cast<int>(y3), static_cast<int>(x0), static_cast<int>(y0), wallLine);
            s.drawLine(static_cast<int>(x3), static_cast<int>(y3), static_cast<int>(x2), static_cast<int>(y2), floorLine);
        }

        // Perspective corner rails from screen bezel z=0 to back wall
        uint16_t railCol = s.color565(34, 62, 108);
        s.drawLine(0, 0, static_cast<int>(bx0), static_cast<int>(by0), railCol);
        s.drawLine(kW - 1, 0, static_cast<int>(bx1), static_cast<int>(by1), railCol);
        s.drawLine(kW - 1, kH - 1, static_cast<int>(bx2), static_cast<int>(by2), railCol);
        s.drawLine(0, kH - 1, static_cast<int>(bx3), static_cast<int>(by3), railCol);

        // Floor perspective longitude lines
        uint16_t gridCol = s.color565(28, 52, 92);
        for (int i = -2; i <= 2; ++i) {
            float fx = static_cast<float>(i) * 0.48f;
            float f0x, f0y, f1x, f1y;
            project(fx, -kH2, 0.0f, f0x, f0y, sc);
            project(fx, -kH2, kBackZ, f1x, f1y, sc);
            s.drawLine(static_cast<int>(f0x), static_cast<int>(f0y), static_cast<int>(f1x), static_cast<int>(f1y), gridCol);
        }

        // Distant twinkling stars pinned to back wall z = -2.80
        static constexpr float kStars[16][3] = {
            {-1.10f,  0.76f, 0.0f}, {-0.65f,  0.84f, 1.3f}, {-0.18f,  0.70f, 2.7f}, { 0.42f,  0.86f, 4.1f},
            { 0.96f,  0.74f, 5.2f}, {-1.18f,  0.22f, 0.8f}, {-0.88f, -0.18f, 3.4f}, { 1.12f,  0.30f, 1.9f},
            { 0.92f, -0.22f, 4.6f}, {-0.48f,  0.42f, 2.1f}, { 0.54f,  0.48f, 0.5f}, {-1.05f, -0.58f, 3.9f},
            { 1.08f, -0.54f, 1.1f}, { 0.08f,  0.88f, 2.9f}, {-0.82f,  0.56f, 4.9f}, { 0.78f,  0.60f, 3.1f},
        };
        for (int i = 0; i < 16; ++i) {
            float sx, sy;
            if (project(kStars[i][0], kStars[i][1], kBackZ + 0.04f, sx, sy, sc)) {
                int ix = static_cast<int>(sx), iy = static_cast<int>(sy);
                if (ix >= 1 && ix < kW - 1 && iy >= 1 && iy < kH - 1) {
                    float tw = 0.45f + 0.55f * sinf(nowMs * 0.0024f + kStars[i][2]);
                    uint8_t br = static_cast<uint8_t>(90 + tw * 155);
                    uint16_t col = s.color565(br, static_cast<uint8_t>(br * 0.95f), 255);
                    s.drawPixel(ix, iy, col);
                    if (tw > 0.85f) {
                        s.drawPixel(ix + 1, iy, col);
                    }
                }
            }
        }
    }

    void buildSnowGlobeGeometry(uint32_t nowMs) {
        _drawCount = 0;
        if (!_drawList || !_flakes) return;

        // --------------------------------------------------------------------
        // 1. Gravity-Aligned 3D Mahogany & Gold Pedestal Collar (cradling bottom of snow mound)
        // --------------------------------------------------------------------
        constexpr int kBaseSegs = 10;
        const float yBot = -0.84f;
        const float yMid = -0.70f;
        const float yTop = kLocalFloorY;
        const float rBot = 0.68f;
        const float rTop = 0.65f;
        Vec3 botCenter = ornPoint(0.0f, yBot, 0.0f);

        for (int i = 0; i < kBaseSegs; ++i) {
            float a0 = (i * 6.2831853f) / kBaseSegs;
            float a1 = ((i + 1) * 6.2831853f) / kBaseSegs;
            float c0 = cosf(a0), s0 = sinf(a0);
            float c1 = cosf(a1), s1 = sinf(a1);

            Vec3 b0 = ornPoint(c0 * rBot, yBot, s0 * rBot);
            Vec3 b1 = ornPoint(c1 * rBot, yBot, s1 * rBot);
            Vec3 m0 = ornPoint(c0 * (rBot * 0.94f), yMid, s0 * (rBot * 0.94f));
            Vec3 m1 = ornPoint(c1 * (rBot * 0.94f), yMid, s1 * (rBot * 0.94f));
            Vec3 t0 = ornPoint(c0 * rTop, yTop, s0 * rTop);
            Vec3 t1 = ornPoint(c1 * rTop, yTop, s1 * rTop);

            // Lower mahogany skirt, upper gold collar, and solid underside disc (visible when tilted/viewed from below!)
            pushQuad3D(b0, m0, m1, b1, 128, 62, 34, true, 0.30f);
            pushQuad3D(m0, t0, t1, m1, 178, 126, 48, true, 0.36f);
            pushTri3D(botCenter, b0, b1, 96, 46, 24, true, 0.28f);
        }

        // --------------------------------------------------------------------
        // 2. Gravity-Aligned 3D Snowy Floor Mound inside the glass globe
        // --------------------------------------------------------------------
        constexpr int kSnowSegs = 10;
        const float rSnow = sqrtf(fmaxf(0.01f, kGlobeR * kGlobeR - kLocalFloorY * kLocalFloorY)) - 0.02f;
        Vec3 moundPeak = ornPoint(0.0f, kLocalFloorY + 0.09f, 0.0f);
        for (int i = 0; i < kSnowSegs; ++i) {
            float a0 = (i * 6.2831853f) / kSnowSegs;
            float a1 = ((i + 1) * 6.2831853f) / kSnowSegs;
            Vec3 p0 = ornPoint(cosf(a0) * rSnow, kLocalFloorY, sinf(a0) * rSnow);
            Vec3 p1 = ornPoint(cosf(a1) * rSnow, kLocalFloorY, sinf(a1) * rSnow);
            pushTri3D(moundPeak, p1, p0, 224, 238, 255, false, 0.62f, 0.08f);
        }

        // --------------------------------------------------------------------
        // 3. Gravity-Aligned 3D Layered Christmas Pine Tree
        // --------------------------------------------------------------------
        const float treeX = -0.10f;
        const float treeZ = -0.04f;
        const float trunkBot = kLocalFloorY + 0.04f;
        const float trunkTop = kLocalFloorY + 0.24f;
        const float trunkR = 0.075f;

        for (int i = 0; i < 6; ++i) {
            float a0 = (i * 6.2831853f) / 6.0f;
            float a1 = ((i + 1) * 6.2831853f) / 6.0f;
            Vec3 b0 = ornPoint(treeX + cosf(a0) * trunkR, trunkBot, treeZ + sinf(a0) * trunkR);
            Vec3 b1 = ornPoint(treeX + cosf(a1) * trunkR, trunkBot, treeZ + sinf(a1) * trunkR);
            Vec3 t0 = ornPoint(treeX + cosf(a0) * (trunkR * 0.8f), trunkTop, treeZ + sinf(a0) * (trunkR * 0.8f));
            Vec3 t1 = ornPoint(treeX + cosf(a1) * (trunkR * 0.8f), trunkTop, treeZ + sinf(a1) * (trunkR * 0.8f));
            pushQuad3D(b0, t0, t1, b1, 118, 68, 36, true, 0.34f);
        }

        struct ConeTier { float yBot, yTop, rad; uint8_t r, g, b; };
        static constexpr ConeTier kTiers[4] = {
            { kLocalFloorY + 0.16f, kLocalFloorY + 0.52f, 0.44f, 18, 108, 52 },
            { kLocalFloorY + 0.38f, kLocalFloorY + 0.72f, 0.36f, 22, 122, 58 },
            { kLocalFloorY + 0.58f, kLocalFloorY + 0.90f, 0.27f, 26, 138, 66 },
            { kLocalFloorY + 0.76f, kLocalFloorY + 1.07f, 0.18f, 32, 152, 76 },
        };

        constexpr int kConeSides = 8;
        for (int t = 0; t < 4; ++t) {
            Vec3 apex = ornPoint(treeX, kTiers[t].yTop, treeZ);
            float rotOff = t * 0.39f;
            for (int i = 0; i < kConeSides; ++i) {
                float a0 = rotOff + (i * 6.2831853f) / kConeSides;
                float a1 = rotOff + ((i + 1) * 6.2831853f) / kConeSides;
                Vec3 p0 = ornPoint(treeX + cosf(a0) * kTiers[t].rad, kTiers[t].yBot, treeZ + sinf(a0) * kTiers[t].rad);
                Vec3 p1 = ornPoint(treeX + cosf(a1) * kTiers[t].rad, kTiers[t].yBot, treeZ + sinf(a1) * kTiers[t].rad);
                pushTri3D(apex, p1, p0, kTiers[t].r, kTiers[t].g, kTiers[t].b, true, 0.28f);
            }
        }

        // Glowing 3D Golden Star Topper
        {
            float sx, sy, sc;
            Vec3 starP = ornPoint(treeX, kLocalFloorY + 1.12f, treeZ);
            if (project(starP.x, starP.y, starP.z, sx, sy, sc) && _drawCount < 358) {
                auto& item = _drawList[_drawCount++];
                item.depth2 = dist2FromEye(starP.x, starP.y, starP.z) - 0.04f;
                item.kind = DRAW_STAR;
                item.x0 = static_cast<int16_t>(lroundf(sx));
                item.y0 = static_cast<int16_t>(lroundf(sy));
                item.r = static_cast<uint8_t>(constrain(static_cast<int>(lroundf(0.085f * sc)), 5, 22));
                item.color = _spr.color565(255, 224, 72);
                item.color2 = _spr.color565(255, 245, 190);
                item.extra = static_cast<uint8_t>(140 + static_cast<int>(100.0f * (0.5f + 0.5f * sinf(nowMs * 0.005f))));
            }
        }

        // 24 True-3D Twinkling Fairy Lights spiraled around the tree!
        float twPhase = nowMs * 0.0042f;
        for (int i = 0; i < kNumLights; ++i) {
            if (_drawCount >= 358) break;
            const auto& b = _lights[i];
            Vec3 lp = ornPoint(b.x, b.y, b.z);
            float sx, sy, sc;
            if (!project(lp.x, lp.y, lp.z, sx, sy, sc)) continue;

            float wave = 0.5f + 0.5f * sinf(twPhase + b.phaseOff * 0.55f);
            float br = 0.42f + 0.58f * wave;
            const Rgb& col = kPalette[b.colorIdx];
            auto& item = _drawList[_drawCount++];
            item.depth2 = dist2FromEye(lp.x, lp.y, lp.z) - 0.03f;
            item.kind = DRAW_BULB;
            item.x0 = static_cast<int16_t>(lroundf(sx));
            item.y0 = static_cast<int16_t>(lroundf(sy));
            item.r = static_cast<uint8_t>(constrain(static_cast<int>(lroundf(0.025f * sc)), 2, 6));
            item.color = _spr.color565(
                static_cast<uint8_t>(col.r * br),
                static_cast<uint8_t>(col.g * br),
                static_cast<uint8_t>(col.b * br));
            item.color2 = _spr.color565(
                static_cast<uint8_t>(col.r * 0.45f),
                static_cast<uint8_t>(col.g * 0.45f),
                static_cast<uint8_t>(col.b * 0.45f));
            item.extra = static_cast<uint8_t>(br * 255.0f);
        }

        // --------------------------------------------------------------------
        // 4. Gravity-Aligned Cute 3D Snowman
        // --------------------------------------------------------------------
        const float smX = 0.34f;
        const float smZ = 0.20f;
        const float smY0 = kLocalFloorY + 0.13f;
        const float smY1 = smY0 + 0.19f;
        const float smY2 = smY1 + 0.145f;

        uint16_t snowBody = _spr.color565(212, 228, 248);
        uint16_t snowHi   = _spr.color565(250, 253, 255);
        Vec3 pS0 = ornPoint(smX, smY0, smZ);
        Vec3 pS1 = ornPoint(smX, smY1, smZ);
        Vec3 pS2 = ornPoint(smX, smY2, smZ);
        pushSphereDot(pS0.x, pS0.y, pS0.z, 0.135f, snowBody, snowHi);
        pushSphereDot(pS1.x, pS1.y, pS1.z, 0.100f, snowBody, snowHi);
        pushSphereDot(pS2.x, pS2.y, pS2.z, 0.075f, snowBody, snowHi);

        // Red scarf ring between torso & head
        Vec3 pScarf = ornPoint(smX, smY1 + 0.088f, smZ + 0.02f);
        pushSphereDot(pScarf.x, pScarf.y, pScarf.z, 0.068f, _spr.color565(215, 36, 52), 0, -0.015f);

        // 3D Carrot Nose & coal eyes
        Vec3 noseBaseL = ornPoint(smX - 0.016f, smY2 - 0.008f, smZ + 0.068f);
        Vec3 noseBaseR = ornPoint(smX + 0.016f, smY2 - 0.008f, smZ + 0.068f);
        Vec3 noseBaseT = ornPoint(smX,          smY2 + 0.016f, smZ + 0.068f);
        Vec3 noseTip   = ornPoint(smX + 0.010f, smY2 - 0.005f, smZ + 0.155f);
        pushTri3D(noseBaseL, noseBaseR, noseTip, 255, 132, 24, false, 0.55f, -0.025f);
        pushTri3D(noseBaseR, noseBaseT, noseTip, 255, 152, 36, false, 0.65f, -0.025f);
        pushTri3D(noseBaseT, noseBaseL, noseTip, 235, 112, 18, false, 0.45f, -0.025f);

        Vec3 pEyeL = ornPoint(smX - 0.026f, smY2 + 0.024f, smZ + 0.066f);
        Vec3 pEyeR = ornPoint(smX + 0.026f, smY2 + 0.024f, smZ + 0.066f);
        pushSphereDot(pEyeL.x, pEyeL.y, pEyeL.z, 0.013f, _spr.color565(18, 22, 32), 0, -0.025f);
        pushSphereDot(pEyeR.x, pEyeR.y, pEyeR.z, 0.013f, _spr.color565(18, 22, 32), 0, -0.025f);

        // Cute 3D black top hat
        pushOrnBox3D(smX, smY2 + 0.068f, smZ, 0.082f, 0.012f, 0.082f, 34, 38, 48, 200, 34, 48);
        pushOrnBox3D(smX, smY2 + 0.118f, smZ, 0.052f, 0.044f, 0.052f, 28, 32, 42, 215, 38, 52);

        // --------------------------------------------------------------------
        // 5. Gravity-Aligned 3D Wrapped Christmas Presents on the snow floor
        // --------------------------------------------------------------------
        pushOrnBox3D(-0.34f, kLocalFloorY + 0.095f, 0.25f,
                     0.095f, 0.080f, 0.095f, 212, 36, 52, 255, 214, 58);
        pushOrnBox3D(0.04f, kLocalFloorY + 0.085f, 0.34f,
                     0.085f, 0.070f, 0.085f, 38, 128, 230, 240, 246, 255);

        // --------------------------------------------------------------------
        // 6. 140 True-3D Swirling Snowflakes inside the spherical glass dome!
        // --------------------------------------------------------------------
        for (int i = 0; i < kNumFlakes; ++i) {
            if (_drawCount >= 358) break;
            const auto& f = _flakes[i];
            float sx, sy, sc;
            if (!project(f.x, f.y, f.z, sx, sy, sc)) continue;
            int ix = static_cast<int>(lroundf(sx));
            int iy = static_cast<int>(lroundf(sy));
            if (ix < -4 || ix > kW + 4 || iy < -4 || iy > kH + 4) continue;

            // Depth cue: closer flakes are brighter white & slightly larger; deep flakes are icy blue
            float zNorm = (f.z - (kGlobeCz - kGlobeR)) / (2.0f * kGlobeR); // 0=back .. 1=front
            if (zNorm < 0.0f) zNorm = 0.0f;
            if (zNorm > 1.0f) zNorm = 1.0f;
            uint8_t cr = static_cast<uint8_t>(135 + zNorm * 120);
            uint8_t cg = static_cast<uint8_t>(168 + zNorm * 87);
            uint8_t cb = static_cast<uint8_t>(218 + zNorm * 37);

            float radPx = f.baseR * (sc / 100.0f);
            uint8_t rInt = static_cast<uint8_t>(constrain(static_cast<int>(lroundf(radPx)), 1, 3));

            auto& item = _drawList[_drawCount++];
            item.depth2 = dist2FromEye(f.x, f.y, f.z);
            item.kind = DRAW_CIRCLE;
            item.x0 = static_cast<int16_t>(ix);
            item.y0 = static_cast<int16_t>(iy);
            item.color = _spr.color565(cr, cg, cb);
            item.color2 = 0;
            item.r = rInt;
            item.extra = 0;
        }
    }

    // Draw exact analytical tangent-cone glass dome silhouette + moving specular highlight
    void drawGlassDomeOverlay() {
        auto& s = _spr;

        // Project globe center to screen & compute perspective silhouette radius from eye E
        float dx = kGlobeCx - _eyeX;
        float dy = kGlobeCy - _eyeY;
        float dz = kGlobeCz - _eyeZ;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);
        if (dist <= kGlobeR + 0.1f) return;

        // Tangent cone half-angle: sin(alpha) = R / dist -> apparent radius at plane z = kGlobeCz
        float cosA = sqrtf(fmaxf(0.05f, 1.0f - (kGlobeR * kGlobeR) / (dist * dist)));
        float apparentR = kGlobeR / cosA;

        float gcx, gcy, sc;
        if (!project(kGlobeCx, kGlobeCy, kGlobeCz, gcx, gcy, sc)) return;
        int rx = static_cast<int>(lroundf(apparentR * sc));
        if (rx < 20 || rx > 220) return;

        int icx = static_cast<int>(lroundf(gcx));
        int icy = static_cast<int>(lroundf(gcy));

        // Subtle frosty outer & inner glass rim
        uint16_t rimOuter = s.color565(125, 192, 238);
        uint16_t rimInner = s.color565(58, 108, 152);
        s.drawCircle(icx, icy, rx, rimOuter);
        s.drawCircle(icx, icy, rx - 1, rimInner);

        // Specular reflection arc on front upper-left glass that glides smoothly as viewer moves!
        float specAngBase = -2.35f - _eyeX * 0.16f + _eyeY * 0.12f;
        float specR = rx * 0.84f;
        uint16_t specBright = s.color565(220, 242, 255);
        uint16_t specSoft   = s.color565(118, 172, 215);
        for (int k = 0; k < 10; ++k) {
            float a0 = specAngBase + k * 0.072f;
            float a1 = a0 + 0.072f;
            int x0 = icx + static_cast<int>(cosf(a0) * specR);
            int y0 = icy + static_cast<int>(sinf(a0) * specR);
            int x1 = icx + static_cast<int>(cosf(a1) * specR);
            int y1 = icy + static_cast<int>(sinf(a1) * specR);
            uint16_t c = (k >= 2 && k <= 7) ? specBright : specSoft;
            s.drawLine(x0, y0, x1, y1, c);
            s.drawLine(x0 + 1, y0 + 1, x1 + 1, y1 + 1, specSoft);
        }
    }

    void drawStar2D(int cx, int cy, int outerR, uint16_t gold, uint16_t coreCol, uint8_t glowByte) {
        auto& s = _spr;
        float glow = glowByte * (1.0f / 255.0f);
        if (glow > 0.25f) {
            int rayR = outerR + 3 + static_cast<int>(glow * 5.0f);
            uint16_t rayCol = s.color565(220, 180, 60);
            s.drawFastHLine(cx - rayR, cy, rayR * 2 + 1, rayCol);
            s.drawFastVLine(cx, cy - rayR, rayR * 2 + 1, rayCol);
        }
        int px[10], py[10];
        float innerR = outerR * 0.44f;
        for (int i = 0; i < 10; ++i) {
            float ang = -1.5707963f + i * (3.14159265f / 5.0f);
            float r = (i & 1) ? innerR : static_cast<float>(outerR);
            px[i] = cx + static_cast<int>(lroundf(cosf(ang) * r));
            py[i] = cy + static_cast<int>(lroundf(sinf(ang) * r));
        }
        for (int i = 0; i < 10; ++i) {
            int j = (i + 1) % 10;
            s.fillTriangle(cx, cy, px[i], py[i], px[j], py[j], gold);
        }
        s.fillCircle(cx, cy, 2, coreCol);
    }

    void renderScene3D(const EyeSample& sample, int16_t yawTenths, int16_t pitchTenths,
                       float fps, uint32_t nowMs) {
        auto& s = _spr;

        // 1. Recessed 3D diorama box & distant stars
        drawRecessedChamber(nowMs);

        // 2. Build all 3D Snow Globe primitives and painter-sort back-to-front by distance² to eye
        buildSnowGlobeGeometry(nowMs);
        std::sort(_drawList, _drawList + _drawCount,
                  [](const DrawItem& a, const DrawItem& b) { return a.depth2 > b.depth2; });

        for (int i = 0; i < _drawCount; ++i) {
            const auto& d = _drawList[i];
            switch (d.kind) {
                case DRAW_TRI:
                    s.fillTriangle(d.x0, d.y0, d.x1, d.y1, d.x2, d.y2, d.color);
                    break;
                case DRAW_CIRCLE:
                    if (d.r <= 1) {
                        s.drawPixel(d.x0, d.y0, d.color);
                        if (d.r == 1) {
                            s.drawPixel(d.x0 + 1, d.y0, d.color);
                            s.drawPixel(d.x0, d.y0 + 1, d.color);
                        }
                    } else {
                        s.fillCircle(d.x0, d.y0, d.r, d.color);
                        if (d.extra && d.r >= 5) {
                            int hiR = d.r / 3;
                            if (hiR < 1) hiR = 1;
                            s.fillCircle(d.x0 - d.r / 3, d.y0 - d.r / 3, hiR, d.color2);
                        }
                    }
                    break;
                case DRAW_BULB:
                    if (d.extra > 155) {
                        s.drawCircle(d.x0, d.y0, d.r + 2, d.color2);
                    }
                    s.fillCircle(d.x0, d.y0, d.r, d.color);
                    if (d.extra > 195 && d.r >= 2) {
                        s.drawPixel(d.x0, d.y0, TFT_WHITE);
                    }
                    break;
                case DRAW_STAR:
                    drawStar2D(d.x0, d.y0, d.r, d.color, d.color2, d.extra);
                    break;
            }
        }

        // 3. Analytical 3D glass dome rim & moving specular glare
        drawGlassDomeOverlay();

        // 4. Optional mini camera PIP overlay (bottom-left) showing live eye tracking!
        if (_showPip && _pipBuf) {
            const int px = 6, py = kH - kPipH - 6;
            s.drawRect(px - 1, py - 1, kPipW + 2, kPipH + 2,
                       _faceLockedUi ? s.color565(64, 240, 140) : s.color565(120, 140, 180));
            if (_pipHasFrame) {
                s.pushImage(px, py, kPipW, kPipH, reinterpret_cast<const lgfx::swap565_t*>(_pipBuf));
            } else {
                s.fillRect(px, py, kPipW, kPipH, s.color565(12, 18, 32));
                s.setTextSize(1);
                s.setTextColor(s.color565(160, 190, 220));
                s.setCursor(px + 8, py + 20);
                s.print("WAIT CAM");
            }
            if (_faceLockedUi) {
                auto clampX = [&](int x) { return std::max(px, std::min(px + kPipW - 1, x)); };
                auto clampY = [&](int y) { return std::max(py, std::min(py + kPipH - 1, y)); };
                int bx0 = clampX(px + (sample.box[0] * kPipW) / 160);
                int by0 = clampY(py + (sample.box[1] * kPipH) / 120);
                int bx1 = clampX(px + (sample.box[2] * kPipW) / 160);
                int by1 = clampY(py + (sample.box[3] * kPipH) / 120);
                s.drawRect(bx0, by0, std::max(2, bx1 - bx0), std::max(2, by1 - by0), s.color565(76, 201, 240));
                if (sample.hasEyes) {
                    int lx = clampX(px + (sample.leX * kPipW) / 160);
                    int ly = clampY(py + (sample.leY * kPipH) / 120);
                    int rx = clampX(px + (sample.reX * kPipW) / 160);
                    int ry = clampY(py + (sample.reY * kPipH) / 120);
                    int nx = clampX(px + (sample.noseX * kPipW) / 160);
                    int ny = clampY(py + (sample.noseY * kPipH) / 120);
                    int lmx = clampX(px + (sample.lmX * kPipW) / 160);
                    int lmy = clampY(py + (sample.lmY * kPipH) / 120);
                    int rmx = clampX(px + (sample.rmX * kPipW) / 160);
                    int rmy = clampY(py + (sample.rmY * kPipH) / 120);
                    s.fillCircle(lx, ly, 2, s.color565(56, 255, 110));  // Left eye (green)
                    s.fillCircle(rx, ry, 2, s.color565(56, 255, 110));  // Right eye (green)
                    s.fillCircle(nx, ny, 1, s.color565(255, 224, 64));  // Nose (yellow)
                    s.drawPixel(lmx, lmy, s.color565(255, 110, 170));   // Mouth (pink)
                    s.drawPixel(rmx, rmy, s.color565(255, 110, 170));
                }
            }
            char diagBuf[24] = "SCAN";
            switch (_diagCode) {
                case DIAG_INIT:      snprintf(diagBuf, sizeof(diagBuf), "INIT A:%d", _hwDirty ? 1 : 0); break;
                case DIAG_LOADING:   snprintf(diagBuf, sizeof(diagBuf), "LOAD AI"); break;
                case DIAG_TASK_FAIL: snprintf(diagBuf, sizeof(diagBuf), "TASK ERR"); break;
                case DIAG_MSR_FAIL:  snprintf(diagBuf, sizeof(diagBuf), "MSR ERR"); break;
                case DIAG_MNP_FAIL:  snprintf(diagBuf, sizeof(diagBuf), "MNP ERR"); break;
                case DIAG_NO_FB:     snprintf(diagBuf, sizeof(diagBuf), "NO FRAME"); break;
                case DIAG_CAM_ERR:   snprintf(diagBuf, sizeof(diagBuf), "CAM 0x%X", static_cast<unsigned>(_lastInitErr & 0xFFFF)); break;
                case DIAG_RUNNING:
                    if (_faceLockedUi) snprintf(diagBuf, sizeof(diagBuf), "LOCK %u%% %s", static_cast<unsigned>(_lastFaceProbPct), _lastUsedZoomOut ? ".5x" : "1x");
                    else if (_hasWorldEye) snprintf(diagBuf, sizeof(diagBuf), "MEM Y%+d P%+d", yawTenths / 10, pitchTenths / 10);
                    else               snprintf(diagBuf, sizeof(diagBuf), "SCAN P:%u%%", static_cast<unsigned>(_lastFaceProbPct));
                    break;
            }
            size_t dmaMaxKb = heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_DMA) / 1024;
            s.setTextSize(1);
            s.setTextColor(s.color565(190, 235, 255));
            s.setCursor(px + kPipW + 6, py + 4);
            s.printf("EYE %+.1f %+.1f", _eyeX, _eyeY);
            s.setCursor(px + kPipW + 6, py + 16);
            s.printf("Z:%.1f %.0fHz", _eyeZ, _trackHz);
            s.setCursor(px + kPipW + 6, py + 28);
            s.printf("F:%lu C:%u D:%uK", static_cast<unsigned long>(_camFrames), static_cast<unsigned>(_lastCandCount), static_cast<unsigned>(dmaMaxKb));
            s.setCursor(px + kPipW + 6, py + 40);
            s.print(diagBuf);
        }

        // 5. Minimal HUD: eye-lock status dot top-left (Green=Live Eye, Cyan=Servo Memory, Amber=Scanning) + FPS top-right
        uint16_t dotCol = !_camRunning
            ? s.color565(255, 70, 70)
            : (_faceLockedUi ? s.color565(64, 245, 130)
                             : (_hasWorldEye ? s.color565(76, 210, 255) : s.color565(240, 185, 55)));
        s.fillCircle(10, 11, 3, dotCol);
        s.setTextSize(1);
        s.setTextColor(s.color565(140, 185, 225));
        s.setCursor(18, 8);
        if (!_camRunning) {
            s.printf("CAM ERR 0x%X", static_cast<unsigned>(_lastInitErr & 0xFFFF));
        } else if (nowMs < _calToastUntilMs) {
            s.setTextColor(s.color565(90, 255, 160));
            s.printf("CAL X%+.1f Y%+.1f F%u%%", _camOffX, _camOffY, static_cast<unsigned>(_camFovPct));
        } else if (_faceLockedUi) {
            s.printf("3D EYE %.0fHz", _trackHz);
        } else if (_hasWorldEye) {
            s.printf("3D MEM Y%+d P%+d", yawTenths / 10, pitchTenths / 10);
        } else {
            s.print("3D SNOWGLOBE");
        }

        s.setTextColor(s.color565(120, 255, 170));
        s.setCursor(264, 8);
        s.printf("%4.1f fps", fps);
    }
};
