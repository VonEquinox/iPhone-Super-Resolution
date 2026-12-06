#include "n7v5_internal.h"
#include <simd/simd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <functional>
#include <numeric>
#include <unistd.h>
#include <vector>

namespace n7v5 {

namespace {

constexpr float kRobustFlowCauchyDelta = 0.5f;
constexpr int kRobustFlowIters = 5;
constexpr float kFillFloor = 1e-6f;
constexpr float kCoarseFillMass = 1e-3f;

struct LowpassParams {
    simd_uint4 image;
    simd_int4 region;
    simd_int4 hregion;
};
static_assert(sizeof(LowpassParams) == 48);

struct FrameInputsParams {
    simd_uint4 image;
    simd_uint4 flow_grid;
    simd_uint4 fc_window;
    simd_uint4 q_local;
    simd_int4 exp_origin;
    simd_uint4 order;
    simd_float4 alpha[7];
    simd_float4 beta[7];
    simd_float4 model_k0[7];
    simd_float4 model_k2[7];
};
static_assert(sizeof(FrameInputsParams) == 6 * 16 + 28 * 16);

struct UnfoldParams {
    simd_uint4 image;
    simd_uint4 grid;
    simd_uint4 query;
    simd_uint4 map_org;
    simd_uint4 cfa;
};
static_assert(sizeof(UnfoldParams) == 80);

struct FillDownParams {
    simd_uint4 dims;
};
static_assert(sizeof(FillDownParams) == 16);

struct FillCoarsestParams {
    simd_uint4 dims;
    simd_float4 cfg;
};
static_assert(sizeof(FillCoarsestParams) == 32);

struct FillUpParams {
    simd_uint4 fine;
    simd_uint4 coarse;
    simd_float4 scale;
};
static_assert(sizeof(FillUpParams) == 48);

struct NormParams {
    simd_uint4 dims;
    simd_uint4 image;
    simd_uint4 query;
    simd_uint4 map_dims;
    simd_uint4 cfa;
    simd_uint4 order;
    simd_float4 alpha_rgb;
    simd_float4 beta_rgb;
    simd_float4 white;
};
static_assert(sizeof(NormParams) == 144);

struct ApplyResidualParams {
    simd_uint4 dims;
    simd_float4 sigma_read;
    simd_float4 white;
};
static_assert(sizeof(ApplyResidualParams) == 48);

enum KernelID {
    kLowpassH = 0,
    kLowpassV,
    kFrameInputsF16,
    kFrameInputsF32,
    kUnfold,
    kFillDown,
    kFillCoarsest,
    kFillUp,
    kNormPack,
    kNormBaseAmp,
    kNormStatsF16,
    kNormStatsF32,
    kNormAuxF16,
    kNormAuxF32,
    kApplyResidual,
    kKernelCount
};

constexpr const char *kKernelNames[kKernelCount] = {
    "n7v5_lowpass_h",
    "n7v5_lowpass_v",
    "n7v5_frame_inputs_f16",
    "n7v5_frame_inputs_f32",
    "n7v5_unfold",
    "n7v5_fill_downsample",
    "n7v5_fill_coarsest",
    "n7v5_fill_upsample",
    "n7v5_norm_pack",
    "n7v5_norm_base_amp",
    "n7v5_norm_statistics_f16",
    "n7v5_norm_statistics_f32",
    "n7v5_norm_auxiliary_f16",
    "n7v5_norm_auxiliary_f32",
    "n7v5_apply_residual",
};

struct MetalRunner {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLBuffer> dummy = nil;
    std::array<id<MTLComputePipelineState>, kKernelCount> pipelines;
    uint64_t liveBytes = 0;
    uint64_t peakBytes = 0;
    uint64_t maxBudget = 0;

    MetalRunner(id<MTLDevice> dev, id<MTLLibrary> lib, uint64_t budget) : device(dev), maxBudget(budget) {
        check(dev != nil && lib != nil, 1, "Missing Metal device or N7V5 shader library.");
        queue = [dev newCommandQueue];
        check(queue != nil, 2, "Cannot create N7V5 Metal command queue.");
        for (size_t i = 0; i < kKernelCount; ++i) {
            NSString *name = [NSString stringWithUTF8String:kKernelNames[i]];
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            check(fn != nil, 2, std::string("Missing N7V5 Metal function: ") + kKernelNames[i]);
            NSError *err = nil;
            pipelines[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
            check(pipelines[i] != nil, 2, std::string("Cannot compile N7V5 Metal pipeline: ") + kKernelNames[i]);
        }
        dummy = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        check(dummy != nil, 2, "Cannot allocate N7V5 sentinel buffer.");
        std::memset(dummy.contents, 0, 64);
    }

    id<MTLBuffer> alloc(size_t bytes, NSString *label) {
        size_t actual = std::max<size_t>(bytes, 16);
        check(actual <= device.maxBufferLength, 2, "N7V5 buffer exceeds Metal device limit.");
        id<MTLBuffer> buf = [device newBufferWithLength:actual options:MTLResourceStorageModeShared];
        check(buf != nil, 2, "Cannot allocate N7V5 Metal buffer.");
        buf.label = label;
        liveBytes += buf.length;
        if (liveBytes > peakBytes) peakBytes = liveBytes;
        return buf;
    }

    void trackRelease(id<MTLBuffer> __strong &buf) {
        if (buf != nil) {
            if (liveBytes >= buf.length) liveBytes -= buf.length;
            else liveBytes = 0;
            buf = nil;
        }
    }

    void dispatch2D(id<MTLCommandBuffer> cmd, KernelID kid, uint32_t w, uint32_t h,
                    std::initializer_list<id<MTLBuffer>> buffers, const void *params, size_t paramBytes) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        check(enc != nil, 2, "Cannot create N7V5 compute encoder.");
        enc.label = [NSString stringWithUTF8String:kKernelNames[kid]];
        [enc setComputePipelineState:pipelines[kid]];
        NSUInteger idx = 0;
        for (id<MTLBuffer> b : buffers) {
            [enc setBuffer:(b ? b : dummy) offset:0 atIndex:idx++];
        }
        [enc setBytes:params length:paramBytes atIndex:idx];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake(w, h, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
    }

    void dispatch3D(id<MTLCommandBuffer> cmd, KernelID kid, uint32_t w, uint32_t h, uint32_t d,
                    std::initializer_list<id<MTLBuffer>> buffers, const void *params, size_t paramBytes) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        check(enc != nil, 2, "Cannot create N7V5 compute encoder.");
        enc.label = [NSString stringWithUTF8String:kKernelNames[kid]];
        [enc setComputePipelineState:pipelines[kid]];
        NSUInteger idx = 0;
        for (id<MTLBuffer> b : buffers) {
            [enc setBuffer:(b ? b : dummy) offset:0 atIndex:idx++];
        }
        [enc setBytes:params length:paramBytes atIndex:idx];
        MTLSize tg = MTLSizeMake(16, 16, 1);
        MTLSize grid = MTLSizeMake(w, h, d);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
    }

    void commitAndWait(id<MTLCommandBuffer> cmd) {
        check(cmd != nil, 2, "Cannot create N7V5 Metal command buffer.");
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status == MTLCommandBufferStatusCompleted, 3, "N7V5 Metal command buffer failed.");
    }
};

simd_uint4 canonicalCFAOrder(const uint32_t cfa[4]) {
    uint32_t red = 0, blue = 0;
    for (uint32_t p = 0; p < 4; ++p) {
        if (cfa[p] == 0) red = p;
        if (cfa[p] == 2) blue = p;
    }
    return simd_make_uint4(red, red ^ 1u, blue ^ 1u, blue);
}

void validateConfig(const gc_n7v5_config &c) {
    check(c.width >= 2 && c.height >= 2 && (c.width % 2 == 0) && (c.height % 2 == 0) &&
          c.width <= 16384 && c.height <= 16384, 1, "Invalid N7V5 native image dimensions.");
    check(c.frames >= 1 && c.frames <= 7, 1, "N7V5 requires between 1 and 7 frames.");
    unsigned counts[3] = {0, 0, 0};
    for (int p = 0; p < 4; ++p) {
        check(c.cfa[p] < 3, 1, "Invalid N7V5 CFA code.");
        ++counts[c.cfa[p]];
    }
    check(counts[0] == 1 && counts[1] == 2 && counts[2] == 1, 1, "N7V5 requires a valid RGGB-class Bayer CFA.");
    for (uint32_t f = 0; f < c.frames; ++f) {
        for (int p = 0; p < 4; ++p) {
            check(std::isfinite(c.noise_alpha[f][p]) && c.noise_alpha[f][p] >= 0.0f &&
                  std::isfinite(c.noise_beta[f][p]) && c.noise_beta[f][p] >= 0.0f,
                  1, "Invalid N7V5 noise coefficients.");
        }
    }
    for (int ch = 0; ch < 3; ++ch) {
        check(std::isfinite(c.white[ch]) && c.white[ch] > 0.0f, 1, "Invalid N7V5 white level.");
    }
    check(c.lowpass_radius <= 1, 1, "N7V5 supports lowpass_radius 0 or 1.");
    check(c.fill_levels <= 12, 1, "N7V5 fill_levels out of range.");
}

// Exact port of n7/pipeline.py:_solve_weighted_affine & fit_robust_flow_model.
void solveWeightedAffine(const std::vector<float> &x,
                         const std::vector<float> &y,
                         const float *uv, // [N, 2]
                         const std::vector<float> &weights,
                         float k0[2],
                         float k1[2],
                         float k2[2]) {
    size_t n = x.size();
    double wsum = 0.0;
    for (size_t i = 0; i < n; ++i) wsum += double(weights[i]);
    double denom = std::max(wsum, 1e-12);
    double inv_w = 1.0 / denom;

    double a00 = 0.0, a01 = 0.0, a02 = 0.0, a11 = 0.0, a12 = 0.0, a22 = 0.0;
    double r0[2] = {0.0, 0.0}, r1[2] = {0.0, 0.0}, r2[2] = {0.0, 0.0};
    for (size_t i = 0; i < n; ++i) {
        double wn = double(weights[i]) * inv_w;
        double xi = double(x[i]);
        double yi = double(y[i]);
        double ui = double(uv[i * 2 + 0]);
        double vi = double(uv[i * 2 + 1]);
        a00 += wn;
        a01 += wn * xi;
        a02 += wn * yi;
        a11 += wn * xi * xi;
        a12 += wn * xi * yi;
        a22 += wn * yi * yi;
        r0[0] += wn * ui;      r0[1] += wn * vi;
        r1[0] += wn * xi * ui; r1[1] += wn * xi * vi;
        r2[0] += wn * yi * ui; r2[1] += wn * yi * vi;
    }
    a11 += 1e-8;
    a22 += 1e-8;

    double c00 = a11 * a22 - a12 * a12;
    double c01 = a02 * a12 - a01 * a22;
    double c02 = a01 * a12 - a02 * a11;
    double c11 = a00 * a22 - a02 * a02;
    double c12 = a01 * a02 - a00 * a12;
    double c22 = a00 * a11 - a01 * a01;
    double det = a00 * c00 + a01 * c01 + a02 * c02;
    double inv_det = 1.0 / std::max(det, 1e-24);

    for (int d = 0; d < 2; ++d) {
        k0[d] = float((c00 * r0[d] + c01 * r1[d] + c02 * r2[d]) * inv_det);
        k1[d] = float((c01 * r0[d] + c11 * r1[d] + c12 * r2[d]) * inv_det);
        k2[d] = float((c02 * r0[d] + c12 * r1[d] + c22 * r2[d]) * inv_det);
    }
}

void fitRobustFlowModelImpl(const float *flow,
                            uint32_t frames,
                            uint32_t full_h,
                            uint32_t full_w,
                            uint32_t grid_h,
                            uint32_t grid_w,
                            int32_t source_origin_y,
                            int32_t source_origin_x,
                            float *out_model) {
    check(flow != nullptr && out_model != nullptr && frames >= 1 && grid_h >= 1 && grid_w >= 1,
          1, "Invalid arguments for fit_robust_flow_model.");
    size_t n = size_t(grid_h) * size_t(grid_w);
    float scale = std::max({float(full_h), float(full_w), 1.0f});
    float cy = 0.5f * float(full_h);
    float cx = 0.5f * float(full_w);

    std::vector<float> x(n), y(n);
    for (uint32_t gy = 0; gy < grid_h; ++gy) {
        float yn = (float(source_origin_y) + 16.0f * float(gy) + 7.5f - cy) / scale;
        for (uint32_t gx = 0; gx < grid_w; ++gx) {
            float xn = (float(source_origin_x) + 16.0f * float(gx) + 7.5f - cx) / scale;
            x[size_t(gy) * grid_w + gx] = xn;
            y[size_t(gy) * grid_w + gx] = yn;
        }
    }

    const float inv_d2 = 1.0f / (kRobustFlowCauchyDelta * kRobustFlowCauchyDelta);
    std::vector<float> ones(n, 1.0f);
    std::vector<float> weights(n);
    std::vector<float> r2_ols(n), r2_med(n), r2(n);
    std::vector<float> su(n), sv(n);

    for (uint32_t f = 0; f < frames; ++f) {
        const float *uv = flow + size_t(f) * n * 2;
        float k0_ols[2], k1_ols[2], k2_ols[2];
        solveWeightedAffine(x, y, uv, ones, k0_ols, k1_ols, k2_ols);

        double cost_ols = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float pu = k0_ols[0] + k1_ols[0] * x[i] + k2_ols[0] * y[i];
            float pv = k0_ols[1] + k1_ols[1] * x[i] + k2_ols[1] * y[i];
            float du = uv[i * 2 + 0] - pu;
            float dv = uv[i * 2 + 1] - pv;
            float d2 = du * du + dv * dv;
            r2_ols[i] = d2;
            cost_ols += std::log1p(double(d2) * double(inv_d2));
            su[i] = uv[i * 2 + 0];
            sv[i] = uv[i * 2 + 1];
        }

        std::sort(su.begin(), su.end());
        std::sort(sv.begin(), sv.end());
        size_t mid = (n - 1) / 2;
        float k0_med[2] = {su[mid], sv[mid]};

        double cost_med = 0.0;
        for (size_t i = 0; i < n; ++i) {
            float du = uv[i * 2 + 0] - k0_med[0];
            float dv = uv[i * 2 + 1] - k0_med[1];
            float d2 = du * du + dv * dv;
            r2_med[i] = d2;
            cost_med += std::log1p(double(d2) * double(inv_d2));
        }

        float k0[2], k1[2], k2[2];
        if (cost_med < cost_ols) {
            k0[0] = k0_med[0]; k0[1] = k0_med[1];
            k1[0] = 0.0f; k1[1] = 0.0f;
            k2[0] = 0.0f; k2[1] = 0.0f;
            r2 = r2_med;
        } else {
            k0[0] = k0_ols[0]; k0[1] = k0_ols[1];
            k1[0] = k1_ols[0]; k1[1] = k1_ols[1];
            k2[0] = k2_ols[0]; k2[1] = k2_ols[1];
            r2 = r2_ols;
        }

        for (int iter = 0; iter < kRobustFlowIters; ++iter) {
            for (size_t i = 0; i < n; ++i) {
                weights[i] = 1.0f / (1.0f + r2[i] * inv_d2);
            }
            solveWeightedAffine(x, y, uv, weights, k0, k1, k2);
            for (size_t i = 0; i < n; ++i) {
                float pu = k0[0] + k1[0] * x[i] + k2[0] * y[i];
                float pv = k0[1] + k1[1] * x[i] + k2[1] * y[i];
                float du = uv[i * 2 + 0] - pu;
                float dv = uv[i * 2 + 1] - pv;
                r2[i] = du * du + dv * dv;
            }
        }

        float *dst = out_model + size_t(f) * 6;
        dst[0] = k0[0]; dst[1] = k0[1];
        dst[2] = k1[0]; dst[3] = k1[1];
        dst[4] = k2[0]; dst[5] = k2[1];
    }
}

struct PyramidShape {
    uint32_t h, w;
};

std::vector<PyramidShape> pyramidShapes(uint32_t h, uint32_t w, uint32_t levels) {
    std::vector<PyramidShape> shapes;
    shapes.push_back({h, w});
    for (uint32_t l = 0; l < levels; ++l) {
        auto last = shapes.back();
        if (std::min(last.h, last.w) < 4) break;
        shapes.push_back({(last.h + 1u) / 2u, (last.w + 1u) / 2u});
    }
    return shapes;
}

// Exact port of n7/infer.py:tiling_requirements for N7-M v5.
struct TilingPolicy {
    uint32_t halo_native;
    uint32_t halo_cells;
    uint32_t alignment_native;
    uint32_t alignment_cells;
};

TilingPolicy computeTilingPolicy(uint32_t fill_levels, uint32_t lowpass_radius) {
    constexpr int enc[4] = {2, 2, 4, 4};
    constexpr int middle = 6;
    constexpr int dec[4] = {2, 2, 2, 2};

    std::function<std::pair<int, int>(int, int, int)> encodeFn = [&](int level, int lo, int hi) -> std::pair<int, int> {
        int r = 2 * enc[level];
        lo -= r; hi += r;
        if (level == 0) return {lo - 1, hi + 1};
        return encodeFn(level - 1, 2 * lo, 2 * hi + 1);
    };
    auto floorDiv = [](int a, int b) -> int {
        int q = a / b;
        int rem = a % b;
        if (rem != 0 && ((rem < 0) != (b < 0))) --q;
        return q;
    };
    std::function<std::pair<int, int>(int, int, int)> decodeFn = [&](int level, int lo, int hi) -> std::pair<int, int> {
        int r = 2 * dec[level];
        lo -= r; hi += r;
        auto [a, b] = encodeFn(level, lo, hi);
        std::pair<int, int> cd;
        if (level == 3) {
            int mr = 2 * middle;
            cd = encodeFn(3, 2 * (floorDiv(lo, 2) - mr), 2 * (floorDiv(hi, 2) + mr) + 1);
        } else {
            cd = decodeFn(level + 1, floorDiv(lo, 2), floorDiv(hi, 2));
        }
        return {std::min(a, cd.first), std::max(b, cd.second)};
    };

    int radius = 0;
    for (int j = 0; j < 64; ++j) {
        int j_lo = j - 2, j_hi = j + 2;
        int n_lo = floorDiv(j_lo, 2), n_hi = floorDiv(j_hi, 2);
        int lo = floorDiv(n_lo - 4, 2) - 1;
        int hi = floorDiv(n_hi + 4, 2) + 1;
        auto [dlo, dhi] = decodeFn(0, lo, hi);
        dlo = std::min({dlo, floorDiv(2 * (n_lo - 4), 4), floorDiv(j_lo, 4)});
        dhi = std::max({dhi, floorDiv(2 * (n_hi + 4) + 1, 4), floorDiv(j_hi, 4)});
        int jc = floorDiv(j, 4);
        radius = std::max({radius, jc - dlo, dhi - jc});
    }
    uint32_t bilinear_halo_cells = 1;
    uint32_t fill_sites = 3u * ((1u << fill_levels) - 1u);
    uint32_t fill_align = std::max(1u, (1u << fill_levels) / 2u);
    uint32_t alignment = std::lcm(32u, fill_align);
    uint32_t needed = 2u * (uint32_t(radius) + lowpass_radius + bilinear_halo_cells) + (fill_sites + 4u) / 2u;
    uint32_t halo = ((needed + alignment - 1u) / alignment) * alignment;
    return TilingPolicy{halo, halo / 2u, alignment, alignment / 2u};
}

uint32_t blendMargin(uint32_t halo, uint32_t required, bool exact, bool feather) {
    if (exact || !feather) return 0;
    return halo >= required ? std::min(halo / 2u, halo - required) : (halo / 2u);
}

struct FeatherAxis {
    uint32_t lo, hi; // native pixels
    std::vector<float> weights; // length 2*(hi - lo)
};

FeatherAxis featherAxis(uint32_t start, uint32_t end, uint32_t length, uint32_t margin) {
    uint32_t lo = (start > margin) ? (start - margin) : 0u;
    uint32_t hi = std::min(length, end + margin);
    uint32_t n = 2u * (hi - lo);
    std::vector<float> w(n, 1.0f);
    if (margin > 0) {
        double two_m = double(2u * margin);
        double left_origin = double(2 * int64_t(start) - 2 * int64_t(margin));
        double right_edge = double(2u * (end + margin));
        for (uint32_t i = 0; i < n; ++i) {
            double pos = double(2u * lo + i) + 0.5;
            double left = std::clamp((pos - left_origin) / two_m, 0.0, 1.0);
            double right = std::clamp((right_edge - pos) / two_m, 0.0, 1.0);
            double wl = 0.5 - 0.5 * std::cos(M_PI * left);
            double wr = 0.5 - 0.5 * std::cos(M_PI * right);
            w[i] = float(wl * wr);
        }
    }
    return FeatherAxis{lo, hi, std::move(w)};
}

std::vector<float> axisWeightSum(uint32_t length, uint32_t step, uint32_t margin) {
    std::vector<float> total(size_t(2u) * length, 0.0f);
    for (uint32_t start = 0; start < length; start += step) {
        uint32_t end = std::min(length, start + step);
        auto fa = featherAxis(start, end, length, margin);
        for (size_t i = 0; i < fa.weights.size(); ++i) {
            total[size_t(2u) * fa.lo + i] += fa.weights[i];
        }
    }
    return total;
}

void writeAll(int fd, const void *data, size_t bytes) {
    const uint8_t *cursor = static_cast<const uint8_t *>(data);
    while (bytes > 0) {
        ssize_t n = write(fd, cursor, bytes);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            throw Failure{5, "Cannot write N7V5 output raster.", n < 0 ? errno : EIO};
        }
        cursor += n;
        bytes -= size_t(n);
    }
}

void copyF16OrF32ToFloat(const void *src, float *dst, size_t count, bool isFP16) {
    if (!isFP16) {
        std::memcpy(dst, src, count * sizeof(float));
        return;
    }
    const __fp16 *h = static_cast<const __fp16 *>(src);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(h[i]);
    }
}

// Executes Fill pyramid on Metal using S and W buffers of size [3, h2, w2].
id<MTLBuffer> runFillGPU(MetalRunner &runner,
                         id<MTLCommandBuffer> cmd,
                         id<MTLBuffer> S_buf,
                         id<MTLBuffer> W_buf,
                         uint32_t h2,
                         uint32_t w2,
                         uint32_t full_h2,
                         uint32_t full_w2,
                         uint32_t origin_y2,
                         uint32_t origin_x2,
                         uint32_t levels) {
    auto globalShapes = pyramidShapes(full_h2, full_w2, levels);
    size_t numLevels = globalShapes.size();
    uint32_t alignment = 1u << (numLevels - 1u);
    check((origin_y2 % alignment) == 0 && (origin_x2 % alignment) == 0,
          1, "N7V5 fill origin is not aligned to global pyramid.");

    struct LevelBufs {
        uint32_t h, w;
        id<MTLBuffer> S;
        id<MTLBuffer> W;
    };
    std::vector<LevelBufs> pyr;
    pyr.reserve(numLevels);
    pyr.push_back({h2, w2, S_buf, W_buf});

    for (size_t l = 1; l < numLevels; ++l) {
        const auto &prev = pyr.back();
        uint32_t nh = (prev.h + 1u) / 2u;
        uint32_t nw = (prev.w + 1u) / 2u;
        size_t bytes = size_t(3u) * nh * nw * sizeof(float);
        id<MTLBuffer> ns = runner.alloc(bytes, @"N7V5 fill pyramid S");
        id<MTLBuffer> nwBuf = runner.alloc(bytes, @"N7V5 fill pyramid W");
        FillDownParams dp{simd_make_uint4(prev.w, prev.h, nw, nh)};
        runner.dispatch3D(cmd, kFillDown, nw, nh, 3, {prev.S, prev.W, ns, nwBuf}, &dp, sizeof(dp));
        pyr.push_back({nh, nw, ns, nwBuf});
    }

    const auto &coarsest = pyr.back();
    id<MTLBuffer> est = runner.alloc(size_t(3u) * coarsest.h * coarsest.w * sizeof(float), @"N7V5 fill estimate");
    FillCoarsestParams cp{
        simd_make_uint4(coarsest.w, coarsest.h, numLevels > 1 ? 1u : 0u, 0u),
        simd_make_float4(kFillFloor, std::max(kFillFloor, kCoarseFillMass), 0.0f, 0.0f)
    };
    runner.dispatch3D(cmd, kFillCoarsest, coarsest.w, coarsest.h, 3, {coarsest.S, coarsest.W, est}, &cp, sizeof(cp));

    for (int l = int(numLevels) - 2; l >= 0; --l) {
        const auto &fine = pyr[size_t(l)];
        const auto &coarse = pyr[size_t(l) + 1];
        uint32_t gh = globalShapes[size_t(l)].h;
        uint32_t gw = globalShapes[size_t(l)].w;
        uint32_t ch = globalShapes[size_t(l) + 1].h;
        uint32_t cw = globalShapes[size_t(l) + 1].w;
        uint32_t oy = origin_y2 >> uint32_t(l);
        uint32_t ox = origin_x2 >> uint32_t(l);

        id<MTLBuffer> fineEst = runner.alloc(size_t(3u) * fine.h * fine.w * sizeof(float), @"N7V5 fill upsample");
        FillUpParams up{
            simd_make_uint4(fine.h, fine.w, oy, ox),
            simd_make_uint4(coarse.h, coarse.w, ch, cw),
            simd_make_float4(float(double(ch) / double(gh)), float(double(cw) / double(gw)), kFillFloor, 0.0f)
        };
        runner.dispatch3D(cmd, kFillUp, fine.w, fine.h, 3, {fine.S, fine.W, est, fineEst}, &up, sizeof(up));
        runner.trackRelease(est);
        est = fineEst;
    }

    // Release temporary coarse pyramid buffers (keep level 0 S_buf/W_buf owned by caller).
    for (size_t l = 1; l < numLevels; ++l) {
        runner.trackRelease(pyr[l].S);
        runner.trackRelease(pyr[l].W);
    }
    return est;
}

// Runs Stages 2-4 on one native query window (qy, qx, qh, qw) inside full-frame evidence buffers.
// Returns Metal buffer containing [3, 2*qh, 2*qw] FP32 output.
id<MTLBuffer> runTileWindow(MetalRunner &runner,
                            gc_n7v5_graph *graph,
                            const gc_n7v5_config &cfg,
                            const float *flowModel, // [F, 3, 2]
                            float maxDisplacement,
                            id<MTLBuffer> rawBuf,
                            id<MTLBuffer> kindsBuf,
                            id<MTLBuffer> flowBuf,
                            id<MTLBuffer> relBuf,
                            uint32_t qy,
                            uint32_t qx,
                            uint32_t qh,
                            uint32_t qw,
                            gc_n7v5_stage_outputs *stages) {
    const uint32_t W = cfg.width, H = cfg.height, F = cfg.frames;
    const uint32_t sw = W / 2u, sh = H / 2u;
    const uint32_t GW = (W + 15u) / 16u, GH = (H + 15u) / 16u;
    const bool useFC = (cfg.frame_check != 0);
    const bool useOff = (cfg.offset != 0);
    const bool useFP16 = graph_uses_fp16(graph);
    const size_t netElemBytes = useFP16 ? sizeof(__fp16) : sizeof(float);
    const simd_uint4 order = canonicalCFAOrder(cfg.cfa);

    // Compute FrameCheck window: r = 2 * (frame_layers + frame_gap + 1) = 8 native px when enabled.
    const uint32_t r = useFC ? 8u : 0u;
    const uint32_t fy = (qy > r) ? (qy - r) : 0u;
    const uint32_t fx = (qx > r) ? (qx - r) : 0u;
    const uint32_t fb = std::min(H, qy + qh + r);
    const uint32_t fr = std::min(W, qx + qw + r);
    const uint32_t fh = (fb - fy) / 2u;
    const uint32_t fw = (fr - fx) / 2u;

    const uint32_t ph = qh / 2u;
    const uint32_t pw = qw / 2u;
    const uint32_t ph_pad = ((ph + 15u) / 16u) * 16u;
    const uint32_t pw_pad = ((pw + 15u) / 16u) * 16u;
    const uint32_t h2 = qh * 2u;
    const uint32_t w2 = qw * 2u;
    const uint32_t h2_pad = ph_pad * 4u;
    const uint32_t w2_pad = pw_pad * 4u;

    // -------------------------------------------------------------------------
    // Stage 2: lowpass expected + 17-channel frame_inputs + FrameCheck CNN
    // -------------------------------------------------------------------------
    int32_t dispCells = int32_t(std::ceil(maxDisplacement)) / 2 + 3;
    int32_t cy0 = int32_t(fy / 2u);
    int32_t cx0 = int32_t(fx / 2u);
    int32_t scy0 = std::max(0, cy0 - dispCells);
    int32_t scy1 = std::min(int32_t(sh), cy0 + int32_t(fh) + dispCells);
    int32_t scx0 = std::max(0, cx0 - dispCells);
    int32_t scx1 = std::min(int32_t(sw), cx0 + int32_t(fw) + dispCells);
    uint32_t sc_h = uint32_t(scy1 - scy0);
    uint32_t sc_w = uint32_t(scx1 - scx0);
    int32_t hy0 = std::max(0, scy0 - 4);
    int32_t hy1 = std::min(int32_t(sh), scy1 + 4);
    uint32_t h_rows = uint32_t(hy1 - hy0);

    id<MTLBuffer> horizBuf = runner.alloc(size_t(F) * 4u * h_rows * sc_w * sizeof(simd_float2), @"N7V5 lowpass H");
    id<MTLBuffer> expectedBuf = runner.alloc(size_t(F) * 4u * sc_h * sc_w * sizeof(float), @"N7V5 lowpass expected");
    id<MTLBuffer> fcInputsBuf = (F > 1)
        ? runner.alloc(size_t(F - 1u) * 17u * fh * fw * netElemBytes, @"N7V5 frame_inputs")
        : nil;
    id<MTLBuffer> availBuf = runner.alloc(size_t(F) * 4u * ph * pw * sizeof(float), @"N7V5 available");
    id<MTLBuffer> censBuf  = runner.alloc(size_t(F) * 4u * ph * pw * sizeof(float), @"N7V5 censored");

    {
        id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
        LowpassParams lp{
            simd_make_uint4(W, H, F, 0u),
            simd_make_int4(scx0, scy0, int32_t(sc_w), int32_t(sc_h)),
            simd_make_int4(hy0, int32_t(h_rows), 0, 0)
        };
        runner.dispatch3D(cmd, kLowpassH, sc_w, h_rows, F * 4u, {rawBuf, kindsBuf, horizBuf}, &lp, sizeof(lp));
        runner.dispatch3D(cmd, kLowpassV, sc_w, sc_h, F * 4u, {horizBuf, expectedBuf}, &lp, sizeof(lp));

        FrameInputsParams fp{};
        fp.image = simd_make_uint4(W, H, F, 0u);
        fp.flow_grid = simd_make_uint4(GW, GH, W, H);
        fp.fc_window = simd_make_uint4(uint32_t(cx0), uint32_t(cy0), fw, fh);
        fp.q_local = simd_make_uint4((qx - fx) / 2u, (qy - fy) / 2u, pw, ph);
        fp.exp_origin = simd_make_int4(scx0, scy0, int32_t(sc_w), int32_t(sc_h));
        fp.order = order;
        for (uint32_t f = 0; f < F; ++f) {
            fp.alpha[f] = simd_make_float4(cfg.noise_alpha[f][0], cfg.noise_alpha[f][1],
                                           cfg.noise_alpha[f][2], cfg.noise_alpha[f][3]);
            fp.beta[f]  = simd_make_float4(cfg.noise_beta[f][0], cfg.noise_beta[f][1],
                                           cfg.noise_beta[f][2], cfg.noise_beta[f][3]);
            const float *m = flowModel + size_t(f) * 6u;
            fp.model_k0[f] = simd_make_float4(m[0], m[1], m[2], m[3]);
            fp.model_k2[f] = simd_make_float4(m[4], m[5], 0.0f, 0.0f);
        }
        runner.dispatch2D(cmd, useFP16 ? kFrameInputsF16 : kFrameInputsF32, fw, fh,
                          {rawBuf, kindsBuf, flowBuf, relBuf, expectedBuf, fcInputsBuf, availBuf, censBuf},
                          &fp, sizeof(fp));
        runner.commitAndWait(cmd);
    }

    runner.trackRelease(horizBuf);
    runner.trackRelease(expectedBuf);

    if (stages && stages->frame_inputs && fcInputsBuf != nil) {
        copyF16OrF32ToFloat(fcInputsBuf.contents, stages->frame_inputs,
                            size_t(F - 1u) * 17u * fh * fw, useFP16);
    }

    id<MTLBuffer> confBuf = nil;
    id<MTLBuffer> offBuf = nil;
    if (useFC && F > 1) {
        confBuf = runner.alloc(size_t(F - 1u) * 3u * fh * fw * sizeof(float), @"N7V5 confidence");
        offBuf  = runner.alloc(size_t(F - 1u) * 2u * fh * fw * sizeof(float), @"N7V5 offset");
        graph_run_frame_check(graph, runner.queue, F - 1u, fh, fw, fcInputsBuf, confBuf, offBuf);
    }
    runner.trackRelease(fcInputsBuf);

    if (stages && (stages->confidence || stages->offset)) {
        uint32_t qlx0 = (qx - fx) / 2u;
        uint32_t qly0 = (qy - fy) / 2u;
        size_t qPlane = size_t(ph) * pw;
        if (stages->confidence) {
            std::fill(stages->confidence, stages->confidence + 3u * qPlane, 1.0f);
            for (uint32_t f = 1; f < F; ++f) {
                for (uint32_t c = 0; c < 3; ++c) {
                    float *dst = stages->confidence + (size_t(f) * 3u + c) * qPlane;
                    if (useFC && confBuf != nil) {
                        const float *src = static_cast<const float *>(confBuf.contents)
                                         + (size_t(f - 1u) * 3u + c) * size_t(fh) * fw;
                        for (uint32_t y = 0; y < ph; ++y) {
                            std::memcpy(dst + size_t(y) * pw,
                                        src + size_t(qly0 + y) * fw + qlx0,
                                        size_t(pw) * sizeof(float));
                        }
                    } else {
                        std::fill(dst, dst + qPlane, 1.0f);
                    }
                }
            }
        }
        if (stages->offset) {
            std::fill(stages->offset, stages->offset + 2u * qPlane, 0.0f);
            for (uint32_t f = 1; f < F; ++f) {
                for (uint32_t c = 0; c < 2; ++c) {
                    float *dst = stages->offset + (size_t(f) * 2u + c) * qPlane;
                    if (useFC && useOff && offBuf != nil) {
                        const float *src = static_cast<const float *>(offBuf.contents)
                                         + (size_t(f - 1u) * 2u + c) * size_t(fh) * fw;
                        for (uint32_t y = 0; y < ph; ++y) {
                            std::memcpy(dst + size_t(y) * pw,
                                        src + size_t(qly0 + y) * fw + qlx0,
                                        size_t(pw) * sizeof(float));
                        }
                    } else {
                        std::fill(dst, dst + qPlane, 0.0f);
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Stage 3: Unfold -> 6-level Fill -> Radiometric Normalize
    // -------------------------------------------------------------------------
    size_t rgb2xBytes = size_t(3u) * h2 * w2 * sizeof(float);
    id<MTLBuffer> W_buf  = runner.alloc(rgb2xBytes, @"N7V5 unfold W");
    id<MTLBuffer> S_buf  = runner.alloc(rgb2xBytes, @"N7V5 unfold S");
    id<MTLBuffer> MX_buf = runner.alloc(rgb2xBytes, @"N7V5 unfold MX");
    id<MTLBuffer> MY_buf = runner.alloc(rgb2xBytes, @"N7V5 unfold MY");
    id<MTLBuffer> C_buf  = runner.alloc(rgb2xBytes, @"N7V5 unfold C");

    id<MTLBuffer> physicalBuf = nil;
    id<MTLBuffer> packedBuf = runner.alloc(size_t(3u) * ph * pw * sizeof(float), @"N7V5 norm packed");
    id<MTLBuffer> ampCellBuf = runner.alloc(size_t(ph) * pw * sizeof(float), @"N7V5 norm amp_cell");
    id<MTLBuffer> baseBuf = runner.alloc(size_t(3u) * ph * pw * sizeof(float), @"N7V5 norm base");
    id<MTLBuffer> ampBuf = runner.alloc(size_t(ph) * pw * sizeof(float), @"N7V5 norm amp");
    id<MTLBuffer> sigmaBuf = runner.alloc(size_t(3u) * ph * pw * sizeof(float), @"N7V5 norm sigma");
    id<MTLBuffer> statsBuf = runner.alloc(size_t(18u) * h2_pad * w2_pad * netElemBytes, @"N7V5 statistics");
    id<MTLBuffer> auxBuf = runner.alloc(size_t(24u) * ph_pad * pw_pad * netElemBytes, @"N7V5 auxiliary");
    id<MTLBuffer> uncensBuf = runner.alloc(size_t(3u) * ph * pw, @"N7V5 uncensored_cell");

    // Precompute phase-to-color averaged noise alpha_rgb, beta_rgb, alpha_bar, beta_bar, sigma_read.
    float alphaPhaseMean[4] = {0, 0, 0, 0};
    float betaPhaseMean[4] = {0, 0, 0, 0};
    for (uint32_t f = 0; f < F; ++f) {
        for (int p = 0; p < 4; ++p) {
            alphaPhaseMean[p] += cfg.noise_alpha[f][p];
            betaPhaseMean[p]  += cfg.noise_beta[f][p];
        }
    }
    for (int p = 0; p < 4; ++p) {
        alphaPhaseMean[p] /= float(F);
        betaPhaseMean[p]  /= float(F);
    }
    float alphaRGB[3] = {
        alphaPhaseMean[order.x],
        0.5f * (alphaPhaseMean[order.y] + alphaPhaseMean[order.z]),
        alphaPhaseMean[order.w]
    };
    float betaRGB[3] = {
        betaPhaseMean[order.x],
        0.5f * (betaPhaseMean[order.y] + betaPhaseMean[order.z]),
        betaPhaseMean[order.w]
    };
    float alphaBar = 0.25f * alphaRGB[0] + 0.5f * alphaRGB[1] + 0.25f * alphaRGB[2];
    float betaBar  = 0.25f * betaRGB[0]  + 0.5f * betaRGB[1]  + 0.25f * betaRGB[2];
    float sigmaRead[3] = {
        std::sqrt(std::max(betaRGB[0], 1e-30f)),
        std::sqrt(std::max(betaRGB[1], 1e-30f)),
        std::sqrt(std::max(betaRGB[2], 1e-30f))
    };

    {
        id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
        UnfoldParams up{
            simd_make_uint4(W, H, F, (useFC ? 1u : 0u) | (useOff ? 2u : 0u)),
            simd_make_uint4(GW, GH, fw, fh),
            simd_make_uint4(qx, qy, qw, qh),
            simd_make_uint4(fx, fy, 0u, 0u),
            simd_make_uint4(cfg.cfa[0], cfg.cfa[1], cfg.cfa[2], cfg.cfa[3])
        };
        runner.dispatch2D(cmd, kUnfold, w2, h2,
                          {rawBuf, kindsBuf, flowBuf, confBuf, offBuf, W_buf, S_buf, MX_buf, MY_buf, C_buf},
                          &up, sizeof(up));

        physicalBuf = runFillGPU(runner, cmd, S_buf, W_buf,
                                 h2, w2, H * 2u, W * 2u, qy * 2u, qx * 2u, cfg.fill_levels);

        NormParams np{};
        np.dims = simd_make_uint4(pw, ph, pw_pad, ph_pad);
        np.image = simd_make_uint4(W, H, F, cfg.lowpass_radius);
        np.query = simd_make_uint4(qx, qy, (qx - fx) / 2u, (qy - fy) / 2u);
        np.map_dims = simd_make_uint4(fw, fh, useFC ? 1u : 0u, 0u);
        np.cfa = simd_make_uint4(cfg.cfa[0], cfg.cfa[1], cfg.cfa[2], cfg.cfa[3]);
        np.order = order;
        np.alpha_rgb = simd_make_float4(alphaRGB[0], alphaRGB[1], alphaRGB[2], alphaBar);
        np.beta_rgb  = simd_make_float4(betaRGB[0], betaRGB[1], betaRGB[2], betaBar);
        np.white     = simd_make_float4(cfg.white[0], cfg.white[1], cfg.white[2], 0.0f);

        runner.dispatch2D(cmd, kNormPack, pw, ph, {physicalBuf, packedBuf, ampCellBuf}, &np, sizeof(np));
        runner.dispatch2D(cmd, kNormBaseAmp, pw, ph, {packedBuf, ampCellBuf, baseBuf, ampBuf, sigmaBuf}, &np, sizeof(np));
        runner.dispatch2D(cmd, useFP16 ? kNormStatsF16 : kNormStatsF32, w2_pad, h2_pad,
                          {physicalBuf, W_buf, S_buf, MX_buf, MY_buf, C_buf, baseBuf, ampBuf, statsBuf},
                          &np, sizeof(np));
        runner.dispatch2D(cmd, useFP16 ? kNormAuxF16 : kNormAuxF32, pw_pad, ph_pad,
                          {rawBuf, kindsBuf, relBuf, availBuf, censBuf, confBuf, physicalBuf,
                           baseBuf, ampBuf, sigmaBuf, auxBuf, uncensBuf},
                          &np, sizeof(np));
        runner.commitAndWait(cmd);
    }

    // Optional stage capture before releasing Stage 3 intermediates.
    if (stages) {
        size_t n2x = size_t(3u) * h2 * w2;
        if (stages->W) std::memcpy(stages->W, W_buf.contents, n2x * sizeof(float));
        if (stages->S) std::memcpy(stages->S, S_buf.contents, n2x * sizeof(float));
        if (stages->MX) std::memcpy(stages->MX, MX_buf.contents, n2x * sizeof(float));
        if (stages->MY) std::memcpy(stages->MY, MY_buf.contents, n2x * sizeof(float));
        if (stages->C) std::memcpy(stages->C, C_buf.contents, n2x * sizeof(float));
        if (stages->physical) std::memcpy(stages->physical, physicalBuf.contents, n2x * sizeof(float));
        if (stages->base) std::memcpy(stages->base, baseBuf.contents, size_t(3u) * ph * pw * sizeof(float));
        if (stages->amplitude) std::memcpy(stages->amplitude, ampBuf.contents, size_t(ph) * pw * sizeof(float));
        if (stages->sigma) std::memcpy(stages->sigma, sigmaBuf.contents, size_t(3u) * ph * pw * sizeof(float));
        if (stages->sigma_read) std::memcpy(stages->sigma_read, sigmaRead, 3 * sizeof(float));
        if (stages->uncensored_cell) std::memcpy(stages->uncensored_cell, uncensBuf.contents, size_t(3u) * ph * pw);
        if (stages->statistics) {
            for (uint32_t c = 0; c < 18; ++c) {
                for (uint32_t y = 0; y < h2; ++y) {
                    const uint8_t *srcRow = static_cast<const uint8_t *>(statsBuf.contents)
                                          + ((size_t(c) * h2_pad + y) * w2_pad) * netElemBytes;
                    float *dstRow = stages->statistics + (size_t(c) * h2 + y) * w2;
                    copyF16OrF32ToFloat(srcRow, dstRow, w2, useFP16);
                }
            }
        }
        if (stages->auxiliary) {
            for (uint32_t c = 0; c < 24; ++c) {
                for (uint32_t y = 0; y < ph; ++y) {
                    const uint8_t *srcRow = static_cast<const uint8_t *>(auxBuf.contents)
                                          + ((size_t(c) * ph_pad + y) * pw_pad) * netElemBytes;
                    float *dstRow = stages->auxiliary + (size_t(c) * ph + y) * pw;
                    copyF16OrF32ToFloat(srcRow, dstRow, pw, useFP16);
                }
            }
        }
    }

    // Free Stage 3 buffers before Prior to keep peak GPU RAM well under 2.5 GB.
    runner.trackRelease(W_buf);
    runner.trackRelease(S_buf);
    runner.trackRelease(MX_buf);
    runner.trackRelease(MY_buf);
    runner.trackRelease(C_buf);
    runner.trackRelease(packedBuf);
    runner.trackRelease(ampCellBuf);
    runner.trackRelease(baseBuf);
    runner.trackRelease(availBuf);
    runner.trackRelease(censBuf);
    runner.trackRelease(confBuf);
    runner.trackRelease(offBuf);

    // -------------------------------------------------------------------------
    // Stage 4: Prior CNN (MPSGraph) + Double-sided soft-clamped apply_residual
    // -------------------------------------------------------------------------
    id<MTLBuffer> residualBuf = runner.alloc(size_t(3u) * h2_pad * w2_pad * sizeof(float), @"N7V5 residual");
    graph_run_prior(graph, runner.queue, ph_pad, pw_pad, statsBuf, auxBuf, residualBuf);
    runner.trackRelease(statsBuf);
    runner.trackRelease(auxBuf);

    if (stages && stages->residual) {
        const float *src = static_cast<const float *>(residualBuf.contents);
        for (uint32_t c = 0; c < 3; ++c) {
            for (uint32_t y = 0; y < h2; ++y) {
                std::memcpy(stages->residual + (size_t(c) * h2 + y) * w2,
                            src + (size_t(c) * h2_pad + y) * w2_pad,
                            size_t(w2) * sizeof(float));
            }
        }
    }

    id<MTLBuffer> outBuf = runner.alloc(rgb2xBytes, @"N7V5 tile output");
    id<MTLBuffer> failureBuf = runner.alloc(16, @"N7V5 finite guard");
    std::memset(failureBuf.contents, 0, 16);

    {
        id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
        ApplyResidualParams ap{
            simd_make_uint4(pw, ph, w2_pad, h2_pad),
            simd_make_float4(sigmaRead[0], sigmaRead[1], sigmaRead[2], 0.0f),
            simd_make_float4(cfg.white[0], cfg.white[1], cfg.white[2], 0.0f)
        };
        runner.dispatch3D(cmd, kApplyResidual, w2, h2, 3,
                          {physicalBuf, residualBuf, ampBuf, sigmaBuf, uncensBuf, outBuf, failureBuf},
                          &ap, sizeof(ap));
        runner.commitAndWait(cmd);
    }

    uint32_t failed = *static_cast<const uint32_t *>(failureBuf.contents);
    runner.trackRelease(failureBuf);
    runner.trackRelease(physicalBuf);
    runner.trackRelease(residualBuf);
    runner.trackRelease(ampBuf);
    runner.trackRelease(sigmaBuf);
    runner.trackRelease(uncensBuf);

    check(failed == 0, 3, "Nonfinite N7V5 reconstructed pixel encountered.");
    if (stages && stages->output) {
        std::memcpy(stages->output, outBuf.contents, rgb2xBytes);
    }
    return outBuf;
}

} // namespace

} // namespace n7v5

extern "C" int32_t gc_n7v5_fit_robust_flow_model(const float *flow,
                                                 uint32_t frames,
                                                 uint32_t full_h,
                                                 uint32_t full_w,
                                                 uint32_t grid_h,
                                                 uint32_t grid_w,
                                                 int32_t source_origin_y,
                                                 int32_t source_origin_x,
                                                 float *out_model,
                                                 gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        n7v5::fitRobustFlowModelImpl(flow, frames, full_h, full_w, grid_h, grid_w,
                                     source_origin_y, source_origin_x, out_model);
        return 0;
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}

extern "C" int32_t gc_n7v5_run_window(const gc_n7v5_config *config,
                                      void *devicePtr,
                                      void *libraryPtr,
                                      gc_n7v5_graph *graph,
                                      void *rawPtr,
                                      void *kindsPtr,
                                      void *flowPtr,
                                      void *relPtr,
                                      gc_n7v5_stage_outputs *stages,
                                      gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        @autoreleasepool {
            n7v5::check(config != nullptr && devicePtr != nullptr && libraryPtr != nullptr && graph != nullptr,
                        1, "Invalid N7V5 run_window arguments.");
            n7v5::validateConfig(*config);
            id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
            id<MTLLibrary> lib = (__bridge id<MTLLibrary>)libraryPtr;
            id<MTLBuffer> rawBuf = (__bridge id<MTLBuffer>)rawPtr;
            id<MTLBuffer> kindsBuf = (__bridge id<MTLBuffer>)kindsPtr;
            id<MTLBuffer> flowBuf = (__bridge id<MTLBuffer>)flowPtr;
            id<MTLBuffer> relBuf = (__bridge id<MTLBuffer>)relPtr;

            uint32_t W = config->width, H = config->height, F = config->frames;
            uint32_t GW = (W + 15u) / 16u, GH = (H + 15u) / 16u;
            n7v5::check(rawBuf && kindsBuf && flowBuf && relBuf &&
                        rawBuf.length >= size_t(F) * H * W * sizeof(float) &&
                        kindsBuf.length >= size_t(F) * H * W &&
                        flowBuf.length >= size_t(F) * GH * GW * 8 &&
                        relBuf.length >= size_t(F) * (H / 2u) * (W / 2u) * sizeof(float),
                        1, "Incomplete N7V5 Metal evidence buffers.");

            const float *flowHost = static_cast<const float *>(flowBuf.contents);
            size_t flowElems = size_t(F) * GH * GW * 2u;
            float maxDisp = 0.0f;
            for (size_t i = 0; i < flowElems; ++i) {
                float v = flowHost[i];
                n7v5::check(std::isfinite(v), 3, "Nonfinite N7V5 input flow.");
                maxDisp = std::max(maxDisp, std::fabs(v));
            }
            std::vector<float> flowModel(size_t(F) * 6u, 0.0f);
            n7v5::fitRobustFlowModelImpl(flowHost, F, H, W, GH, GW, 0, 0, flowModel.data());
            if (stages && stages->flow_model) {
                std::memcpy(stages->flow_model, flowModel.data(), flowModel.size() * sizeof(float));
            }

            n7v5::MetalRunner runner(dev, lib, config->maximum_bytes);
            id<MTLBuffer> outBuf = n7v5::runTileWindow(runner, graph, *config, flowModel.data(), maxDisp,
                                                       rawBuf, kindsBuf, flowBuf, relBuf,
                                                       0, 0, H, W, stages);
            runner.trackRelease(outBuf);
            return 0;
        }
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::bad_alloc &) {
        n7v5::record_error(error, 2, "Out of memory running N7V5 window.");
        return 2;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}

extern "C" int32_t gc_n7v5_run_tiled(const gc_n7v5_config *config,
                                     void *devicePtr,
                                     void *libraryPtr,
                                     gc_n7v5_graph *graph,
                                     void *rawPtr,
                                     void *kindsPtr,
                                     void *flowPtr,
                                     void *relPtr,
                                     int output_fd,
                                     const gc_n7v5_callbacks *callbacks,
                                     uint64_t *out_peak_bytes,
                                     gc_n7v5_error *error) {
    if (error) *error = {};
    if (out_peak_bytes) *out_peak_bytes = 0;
    try {
        n7v5::check(config != nullptr && devicePtr != nullptr && libraryPtr != nullptr && graph != nullptr,
                    1, "Invalid N7V5 tiled arguments.");
        n7v5::check(output_fd >= 0, 1, "Invalid N7V5 output file descriptor.");
        n7v5::validateConfig(*config);

        const auto policy = n7v5::computeTilingPolicy(config->fill_levels, config->lowpass_radius);
        const uint32_t tileCells = config->tile_cells ? config->tile_cells : 128u;
        const uint32_t overlapCells = config->overlap_cells;
        n7v5::check(tileCells >= policy.alignment_cells && (tileCells % policy.alignment_cells) == 0 &&
                    (overlapCells % policy.alignment_cells) == 0,
                    1, "N7V5 tile_cells and overlap_cells must align to 16 packed cells.");

        id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
        id<MTLLibrary> lib = (__bridge id<MTLLibrary>)libraryPtr;
        id<MTLBuffer> rawBuf = (__bridge id<MTLBuffer>)rawPtr;
        id<MTLBuffer> kindsBuf = (__bridge id<MTLBuffer>)kindsPtr;
        id<MTLBuffer> flowBuf = (__bridge id<MTLBuffer>)flowPtr;
        id<MTLBuffer> relBuf = (__bridge id<MTLBuffer>)relPtr;

        const uint32_t W = config->width, H = config->height, F = config->frames;
        const uint32_t GW = (W + 15u) / 16u, GH = (H + 15u) / 16u;
        n7v5::check(rawBuf && kindsBuf && flowBuf && relBuf &&
                    rawBuf.length >= size_t(F) * H * W * sizeof(float) &&
                    kindsBuf.length >= size_t(F) * H * W &&
                    flowBuf.length >= size_t(F) * GH * GW * 8 &&
                    relBuf.length >= size_t(F) * (H / 2u) * (W / 2u) * sizeof(float),
                    1, "Incomplete N7V5 Metal evidence buffers.");

        auto checkCancelled = [&]() {
            if (callbacks && callbacks->cancelled && callbacks->cancelled(callbacks->context)) {
                throw n7v5::Failure{4, "N7V5 reconstruction cancelled."};
            }
        };
        checkCancelled();

        // Compute global robust 6-DOF affine flow model ONCE before tiling (tile-exact).
        const float *flowHost = static_cast<const float *>(flowBuf.contents);
        size_t flowElems = size_t(F) * GH * GW * 2u;
        float maxDisp = 0.0f;
        for (size_t i = 0; i < flowElems; ++i) {
            float v = flowHost[i];
            n7v5::check(std::isfinite(v), 3, "Nonfinite N7V5 input flow.");
            maxDisp = std::max(maxDisp, std::fabs(v));
        }
        std::vector<float> flowModel(size_t(F) * 6u, 0.0f);
        n7v5::fitRobustFlowModelImpl(flowHost, F, H, W, GH, GW, 0, 0, flowModel.data());

        const uint32_t step = tileCells * 2u;
        const uint32_t halo = overlapCells * 2u;
        const uint32_t blend = n7v5::blendMargin(halo, policy.halo_native, false, true);
        const std::vector<float> sumY = blend ? n7v5::axisWeightSum(H, step, blend) : std::vector<float>{};
        const std::vector<float> sumX = blend ? n7v5::axisWeightSum(W, step, blend) : std::vector<float>{};

        const uint32_t tileRows = (H + step - 1u) / step;
        const uint32_t tileCols = (W + step - 1u) / step;
        const uint32_t totalTiles = tileRows * tileCols;
        uint32_t completedTiles = 0;

        n7v5::MetalRunner runner(dev, lib, config->maximum_bytes);
        const uint32_t outW = W * 2u;

        // Rolling horizontal strip accumulator (keeps peak RAM <= ~111 MB on 12MP, never full 2H x 2W).
        uint32_t flushedY = 0; // native rows already flushed to output_fd
        uint32_t carryStartY = 0, carryEndY = 0;
        std::vector<float> carryBuf;
        std::vector<float> rgbaRow(size_t(outW) * 4u);
        uint64_t peakHostBytes = 0;

        uint32_t rowIndex = 0;
        for (uint32_t y = 0; y < H; y += step, ++rowIndex) {
            const uint32_t bottom = std::min(H, y + step);
            const auto faY = n7v5::featherAxis(y, bottom, H, blend);
            const uint32_t ey = faY.lo, eb = faY.hi;

            const uint32_t winStartY = flushedY;
            const uint32_t winEndY = std::max(carryEndY, eb);
            const uint32_t stripOutRows = 2u * (winEndY - winStartY);
            std::vector<float> strip(size_t(stripOutRows) * outW * 3u, 0.0f);
            peakHostBytes = std::max<uint64_t>(peakHostBytes,
                                               (strip.size() + carryBuf.size() + rgbaRow.size()) * sizeof(float));

            if (carryEndY > carryStartY) {
                size_t copyOffsetRows = size_t(2u) * (carryStartY - winStartY);
                std::memcpy(strip.data() + copyOffsetRows * outW * 3u,
                            carryBuf.data(),
                            carryBuf.size() * sizeof(float));
                carryBuf.clear();
                carryBuf.shrink_to_fit();
            }

            // Snake column traversal on alternating rows keeps edge/corner shapes warm in the 1-slot MPSGraph cache.
            const bool reverseCols = (2u * blend <= step) && ((rowIndex & 1u) != 0u);
            for (uint32_t colIdx = 0; colIdx < tileCols; ++colIdx) {
                const uint32_t actualCol = reverseCols ? (tileCols - 1u - colIdx) : colIdx;
                const uint32_t x = actualCol * step;
                @autoreleasepool {
                    checkCancelled();
                    const uint32_t right = std::min(W, x + step);
                    const uint32_t qy = (y > halo) ? (y - halo) : 0u;
                    const uint32_t qx = (x > halo) ? (x - halo) : 0u;
                    const uint32_t qb = std::min(H, bottom + halo);
                    const uint32_t qr = std::min(W, right + halo);

                    id<MTLBuffer> tileOut = n7v5::runTileWindow(runner, graph, *config, flowModel.data(), maxDisp,
                                                                rawBuf, kindsBuf, flowBuf, relBuf,
                                                                qy, qx, qb - qy, qr - qx, nullptr);

                    const auto faX = n7v5::featherAxis(x, right, W, blend);
                    const uint32_t ex = faX.lo, er = faX.hi;
                    const uint32_t tileOutW = 2u * (qr - qx);
                    const uint32_t tileOutH = 2u * (qb - qy);
                    const size_t tilePlane = size_t(tileOutH) * tileOutW;
                    const float *src = static_cast<const float *>(tileOut.contents);

                    const uint32_t srcY0 = 2u * (ey - qy);
                    const uint32_t srcX0 = 2u * (ex - qx);
                    const uint32_t emitH = 2u * (eb - ey);
                    const uint32_t emitW = 2u * (er - ex);
                    const uint32_t dstY0 = 2u * (ey - winStartY);
                    const uint32_t dstX0 = 2u * ex;

                    for (uint32_t r = 0; r < emitH; ++r) {
                        const float wy = blend ? faY.weights[r] : 1.0f;
                        const size_t srcRowBase = size_t(srcY0 + r) * tileOutW + srcX0;
                        float *dstRow = strip.data() + (size_t(dstY0 + r) * outW + dstX0) * 3u;
                        if (blend) {
                            for (uint32_t c = 0; c < emitW; ++c) {
                                const float w = wy * faX.weights[c];
                                const size_t sidx = srcRowBase + c;
                                dstRow[c * 3u + 0] += src[sidx] * w;
                                dstRow[c * 3u + 1] += src[tilePlane + sidx] * w;
                                dstRow[c * 3u + 2] += src[2u * tilePlane + sidx] * w;
                            }
                        } else {
                            for (uint32_t c = 0; c < emitW; ++c) {
                                const size_t sidx = srcRowBase + c;
                                dstRow[c * 3u + 0] = src[sidx];
                                dstRow[c * 3u + 1] = src[tilePlane + sidx];
                                dstRow[c * 3u + 2] = src[2u * tilePlane + sidx];
                            }
                        }
                    }

                    runner.trackRelease(tileOut);
                    ++completedTiles;
                    if (callbacks && callbacks->progress) {
                        callbacks->progress(callbacks->context, double(completedTiles) / double(totalTiles));
                    }
                }
            }

            // Flush all rows that no subsequent tile row will touch.
            const uint32_t nextFlushedY = (bottom == H)
                ? H
                : std::max(flushedY, (y + step > blend) ? std::min(H, (y + step) - blend) : 0u);
            const uint32_t flushRows = 2u * (nextFlushedY - flushedY);
            for (uint32_t r = 0; r < flushRows; ++r) {
                const uint32_t outY = 2u * flushedY + r;
                const float *srcRow = strip.data() + size_t(r) * outW * 3u;
                if (blend) {
                    const float sy = sumY[outY];
                    for (uint32_t cx = 0; cx < outW; ++cx) {
                        const float invW = 1.0f / (sy * sumX[cx]);
                        const float rv = srcRow[cx * 3u + 0] * invW;
                        const float gv = srcRow[cx * 3u + 1] * invW;
                        const float bv = srcRow[cx * 3u + 2] * invW;
                        n7v5::check(std::isfinite(rv) && std::isfinite(gv) && std::isfinite(bv),
                                    3, "Nonfinite stitched N7V5 pixel.");
                        rgbaRow[cx * 4u + 0] = rv;
                        rgbaRow[cx * 4u + 1] = gv;
                        rgbaRow[cx * 4u + 2] = bv;
                        rgbaRow[cx * 4u + 3] = 1.0f;
                    }
                } else {
                    for (uint32_t cx = 0; cx < outW; ++cx) {
                        const float rv = srcRow[cx * 3u + 0];
                        const float gv = srcRow[cx * 3u + 1];
                        const float bv = srcRow[cx * 3u + 2];
                        n7v5::check(std::isfinite(rv) && std::isfinite(gv) && std::isfinite(bv),
                                    3, "Nonfinite stitched N7V5 pixel.");
                        rgbaRow[cx * 4u + 0] = rv;
                        rgbaRow[cx * 4u + 1] = gv;
                        rgbaRow[cx * 4u + 2] = bv;
                        rgbaRow[cx * 4u + 3] = 1.0f;
                    }
                }
                n7v5::writeAll(output_fd, rgbaRow.data(), rgbaRow.size() * sizeof(float));
            }

            // Preserve unfinished overlap band for next tile row.
            const uint32_t remainNative = winEndY - nextFlushedY;
            if (remainNative > 0) {
                size_t remRows = size_t(2u) * remainNative;
                carryBuf.resize(remRows * outW * 3u);
                std::memcpy(carryBuf.data(),
                            strip.data() + size_t(flushRows) * outW * 3u,
                            carryBuf.size() * sizeof(float));
                carryStartY = nextFlushedY;
                carryEndY = winEndY;
            } else {
                carryStartY = nextFlushedY;
                carryEndY = nextFlushedY;
            }
            flushedY = nextFlushedY;
        }

        n7v5::check(flushedY == H, 3, "N7V5 tiled output row count mismatch.");
        if (out_peak_bytes) {
            *out_peak_bytes = runner.peakBytes + peakHostBytes;
        }
        return 0;
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::bad_alloc &) {
        n7v5::record_error(error, 2, "Out of memory during N7V5 tiled inference.");
        return 2;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}

// -----------------------------------------------------------------------------
// Standalone Metal kernel entry points for behavioral unit tests
// -----------------------------------------------------------------------------
extern "C" int32_t gc_n7v5_test_unfold(void *devicePtr,
                                       void *libraryPtr,
                                       uint32_t width,
                                       uint32_t height,
                                       uint32_t frames,
                                       const uint32_t cfa[4],
                                       const float *raw,
                                       const uint8_t *kinds,
                                       const float *flow,
                                       const float *confidence,
                                       const float *offset,
                                       float *out_W,
                                       float *out_S,
                                       float *out_MX,
                                       float *out_MY,
                                       float *out_C,
                                       gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        @autoreleasepool {
            n7v5::check(devicePtr && libraryPtr && cfa && raw && kinds && flow &&
                        out_W && out_S && out_MX && out_MY && out_C &&
                        width >= 2 && height >= 2 && (width % 2 == 0) && (height % 2 == 0) &&
                        frames >= 1 && frames <= 7,
                        1, "Invalid N7V5 test_unfold arguments.");
            id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
            id<MTLLibrary> lib = (__bridge id<MTLLibrary>)libraryPtr;
            n7v5::MetalRunner runner(dev, lib, 0);

            uint32_t GW = (width + 15u) / 16u, GH = (height + 15u) / 16u;
            uint32_t fw = width / 2u, fh = height / 2u;
            uint32_t w2 = width * 2u, h2 = height * 2u;

            id<MTLBuffer> rawBuf = runner.alloc(size_t(frames) * height * width * sizeof(float), @"test raw");
            id<MTLBuffer> kindsBuf = runner.alloc(size_t(frames) * height * width, @"test kinds");
            id<MTLBuffer> flowBuf = runner.alloc(size_t(frames) * GH * GW * 8u, @"test flow");
            std::memcpy(rawBuf.contents, raw, size_t(frames) * height * width * sizeof(float));
            std::memcpy(kindsBuf.contents, kinds, size_t(frames) * height * width);
            std::memcpy(flowBuf.contents, flow, size_t(frames) * GH * GW * 8u);

            id<MTLBuffer> confBuf = nil, offBuf = nil;
            if (confidence && frames > 1) {
                size_t bytes = size_t(frames - 1u) * 3u * fh * fw * sizeof(float);
                confBuf = runner.alloc(bytes, @"test conf");
                std::memcpy(confBuf.contents, confidence, bytes);
            }
            if (offset && frames > 1) {
                size_t bytes = size_t(frames - 1u) * 2u * fh * fw * sizeof(float);
                offBuf = runner.alloc(bytes, @"test off");
                std::memcpy(offBuf.contents, offset, bytes);
            }

            size_t outBytes = size_t(3u) * h2 * w2 * sizeof(float);
            id<MTLBuffer> Wb = runner.alloc(outBytes, @"test W");
            id<MTLBuffer> Sb = runner.alloc(outBytes, @"test S");
            id<MTLBuffer> MXb = runner.alloc(outBytes, @"test MX");
            id<MTLBuffer> MYb = runner.alloc(outBytes, @"test MY");
            id<MTLBuffer> Cb = runner.alloc(outBytes, @"test C");

            id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
            n7v5::UnfoldParams up{
                simd_make_uint4(width, height, frames, (confidence ? 1u : 0u) | (offset ? 2u : 0u)),
                simd_make_uint4(GW, GH, fw, fh),
                simd_make_uint4(0u, 0u, width, height),
                simd_make_uint4(0u, 0u, 0u, 0u),
                simd_make_uint4(cfa[0], cfa[1], cfa[2], cfa[3])
            };
            runner.dispatch2D(cmd, n7v5::kUnfold, w2, h2,
                              {rawBuf, kindsBuf, flowBuf, confBuf, offBuf, Wb, Sb, MXb, MYb, Cb},
                              &up, sizeof(up));
            runner.commitAndWait(cmd);

            std::memcpy(out_W, Wb.contents, outBytes);
            std::memcpy(out_S, Sb.contents, outBytes);
            std::memcpy(out_MX, MXb.contents, outBytes);
            std::memcpy(out_MY, MYb.contents, outBytes);
            std::memcpy(out_C, Cb.contents, outBytes);
            return 0;
        }
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}

extern "C" int32_t gc_n7v5_test_fill(void *devicePtr,
                                     void *libraryPtr,
                                     uint32_t width_2x,
                                     uint32_t height_2x,
                                     uint32_t full_width_2x,
                                     uint32_t full_height_2x,
                                     uint32_t origin_x_2x,
                                     uint32_t origin_y_2x,
                                     uint32_t levels,
                                     const float *S,
                                     const float *W,
                                     float *out_physical,
                                     gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        @autoreleasepool {
            n7v5::check(devicePtr && libraryPtr && S && W && out_physical && width_2x > 0 && height_2x > 0,
                        1, "Invalid N7V5 test_fill arguments.");
            id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
            id<MTLLibrary> lib = (__bridge id<MTLLibrary>)libraryPtr;
            n7v5::MetalRunner runner(dev, lib, 0);

            size_t bytes = size_t(3u) * height_2x * width_2x * sizeof(float);
            id<MTLBuffer> Sb = runner.alloc(bytes, @"test fill S");
            id<MTLBuffer> Wb = runner.alloc(bytes, @"test fill W");
            std::memcpy(Sb.contents, S, bytes);
            std::memcpy(Wb.contents, W, bytes);

            id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
            id<MTLBuffer> phys = n7v5::runFillGPU(runner, cmd, Sb, Wb,
                                                  height_2x, width_2x, full_height_2x, full_width_2x,
                                                  origin_y_2x, origin_x_2x, levels);
            runner.commitAndWait(cmd);
            std::memcpy(out_physical, phys.contents, bytes);
            return 0;
        }
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}

extern "C" int32_t gc_n7v5_test_apply_residual(void *devicePtr,
                                               void *libraryPtr,
                                               uint32_t ph,
                                               uint32_t pw,
                                               const float *physical,
                                               const float *residual,
                                               const float *amplitude,
                                               const float *sigma,
                                               const float sigma_read[3],
                                               const float white[3],
                                               const uint8_t *uncensored,
                                               float *out_rgb,
                                               gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        @autoreleasepool {
            n7v5::check(devicePtr && libraryPtr && physical && residual && amplitude && sigma &&
                        sigma_read && white && uncensored && out_rgb && ph > 0 && pw > 0,
                        1, "Invalid N7V5 test_apply_residual arguments.");
            id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
            id<MTLLibrary> lib = (__bridge id<MTLLibrary>)libraryPtr;
            n7v5::MetalRunner runner(dev, lib, 0);

            uint32_t h2 = ph * 4u, w2 = pw * 4u;
            size_t rgbBytes = size_t(3u) * h2 * w2 * sizeof(float);
            id<MTLBuffer> physBuf = runner.alloc(rgbBytes, @"test phys");
            id<MTLBuffer> resBuf  = runner.alloc(rgbBytes, @"test res");
            id<MTLBuffer> ampBuf  = runner.alloc(size_t(ph) * pw * sizeof(float), @"test amp");
            id<MTLBuffer> sigBuf  = runner.alloc(size_t(3u) * ph * pw * sizeof(float), @"test sig");
            id<MTLBuffer> uncBuf  = runner.alloc(size_t(3u) * ph * pw, @"test uncens");
            id<MTLBuffer> outBuf  = runner.alloc(rgbBytes, @"test out");
            id<MTLBuffer> failBuf = runner.alloc(16, @"test fail");

            std::memcpy(physBuf.contents, physical, rgbBytes);
            std::memcpy(resBuf.contents, residual, rgbBytes);
            std::memcpy(ampBuf.contents, amplitude, size_t(ph) * pw * sizeof(float));
            std::memcpy(sigBuf.contents, sigma, size_t(3u) * ph * pw * sizeof(float));
            std::memcpy(uncBuf.contents, uncensored, size_t(3u) * ph * pw);
            std::memset(failBuf.contents, 0, 16);

            id<MTLCommandBuffer> cmd = [runner.queue commandBuffer];
            n7v5::ApplyResidualParams ap{
                simd_make_uint4(pw, ph, w2, h2),
                simd_make_float4(sigma_read[0], sigma_read[1], sigma_read[2], 0.0f),
                simd_make_float4(white[0], white[1], white[2], 0.0f)
            };
            runner.dispatch3D(cmd, n7v5::kApplyResidual, w2, h2, 3,
                              {physBuf, resBuf, ampBuf, sigBuf, uncBuf, outBuf, failBuf},
                              &ap, sizeof(ap));
            runner.commitAndWait(cmd);

            uint32_t failed = *static_cast<const uint32_t *>(failBuf.contents);
            n7v5::check(failed == 0, 3, "Nonfinite value in N7V5 apply_residual output.");
            std::memcpy(out_rgb, outBuf.contents, rgbBytes);
            return 0;
        }
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
        return f.status;
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
        return 1;
    }
}
