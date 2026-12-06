#include <metal_stdlib>
using namespace metal;

// Native FP32 sensor-domain kernels for N7-M v5 ("n7-camera-linear-2x-v5").
// Every symbol carries the n7v5_ prefix to prevent collisions with F5Kernels.metal
// when both sources are linked into default.metallib.

constant constexpr float N7V5_FEATURE_LIMIT = 1024.0f;
constant constexpr float N7V5_WEIGHT_SMOOTHING = 0.25f;
constant constexpr float N7V5_TAYLOR_POS_SIGMA_SQ = 0.25f;
constant constexpr float N7V5_LN2 = 0.69314718055994530942f;

// Apple Silicon Metal GPU tanh(x) returns 0 at 44 and NaN at >=45 due to exp(2x) overflow.
// This helper preserves full precision near 0 and stays provably finite for all inputs.
static inline float n7v5_safe_tanh(float x) {
    float ax = abs(x);
    if (ax < 0.5f) {
        return tanh(x);
    }
    float a = clamp(ax, 0.0f, 15.0f);
    float e = exp(-2.0f * a);
    float t = (1.0f - e) / (1.0f + e);
    return x < 0.0f ? -t : t;
}

static inline float n7v5_safe_asinh(float z) {
    float a = abs(z);
    float r = a > 1e6f ? (log(a) + N7V5_LN2) : asinh(a);
    return z < 0.0f ? -r : r;
}

static inline float n7v5_log1p(float x) {
    if (x <= 0.0f) return 0.0f;
    float u = 1.0f + x;
    return (u == 1.0f) ? x : (log(u) * (x / (u - 1.0f)));
}

static inline float2 n7v5_flow_at(device const float2 *flow, uint f, float gx_nat, float gy_nat,
                                  uint grid_h, uint grid_w) {
    float fx = clamp((gx_nat + 0.5f) / 16.0f - 0.5f, 0.0f, float(grid_w - 1));
    float fy = clamp((gy_nat + 0.5f) / 16.0f - 0.5f, 0.0f, float(grid_h - 1));
    int x0 = min(int(floor(fx)), max(int(grid_w) - 2, 0));
    int y0 = min(int(floor(fy)), max(int(grid_h) - 2, 0));
    int x1 = min(x0 + 1, int(grid_w) - 1);
    int y1 = min(y0 + 1, int(grid_h) - 1);
    float ax = fx - float(x0);
    float ay = fy - float(y0);
    uint base = f * grid_h * grid_w;
    float2 v00 = flow[base + uint(y0) * grid_w + uint(x0)];
    float2 v10 = flow[base + uint(y0) * grid_w + uint(x1)];
    float2 v01 = flow[base + uint(y1) * grid_w + uint(x0)];
    float2 v11 = flow[base + uint(y1) * grid_w + uint(x1)];
    float2 top = v00 * (1.0f - ax) + v10 * ax;
    float2 bot = v01 * (1.0f - ax) + v11 * ax;
    return top * (1.0f - ay) + bot * ay;
}

// -----------------------------------------------------------------------------
// Stage 2a: Separable 9x9 valid-tap box lowpass (radius=4 packed cells)
// -----------------------------------------------------------------------------
struct N7V5LowpassParams {
    uint4 image;    // (W, H, F, 0)
    int4 region;    // (scx0, scy0, sc_w, sc_h)
    int4 hregion;   // (hy0, h_rows, 0, 0)
};

kernel void n7v5_lowpass_h(device const float *raw [[buffer(0)]],
                           device const uchar *kinds [[buffer(1)]],
                           device float2 *horiz [[buffer(2)]],
                           constant N7V5LowpassParams &p [[buffer(3)]],
                           uint3 gid [[thread_position_in_grid]]) {
    uint lx = gid.x;
    uint ly = gid.y;
    uint fp = gid.z; // f * 4 + phase
    uint sc_w = uint(p.region.z);
    uint h_rows = uint(p.hregion.y);
    uint F = p.image.z;
    if (lx >= sc_w || ly >= h_rows || fp >= F * 4) return;

    uint W = p.image.x, H = p.image.y;
    int sw = int(W >> 1);
    uint f = fp >> 2;
    uint phase = fp & 3u;
    uint py = phase >> 1;
    uint px = phase & 1u;

    int gy = p.hregion.x + int(ly);
    int gx = p.region.x + int(lx);
    uint row_base = (f * H + uint(gy) * 2u + py) * W;

    float sum_val = 0.0f;
    float sum_valid = 0.0f;
    for (int dx = -4; dx <= 4; ++dx) {
        int rx = clamp(gx + dx, 0, sw - 1);
        uint idx = row_base + uint(rx) * 2u + px;
        uchar k = kinds[idx];
        if (k <= 2) {
            sum_val += raw[idx];
            sum_valid += 1.0f;
        }
    }
    horiz[(fp * h_rows + ly) * sc_w + lx] = float2(sum_val, sum_valid);
}

kernel void n7v5_lowpass_v(device const float2 *horiz [[buffer(0)]],
                           device float *expected [[buffer(1)]],
                           constant N7V5LowpassParams &p [[buffer(2)]],
                           uint3 gid [[thread_position_in_grid]]) {
    uint lx = gid.x;
    uint ly = gid.y;
    uint fp = gid.z;
    uint sc_w = uint(p.region.z);
    uint sc_h = uint(p.region.w);
    uint F = p.image.z;
    if (lx >= sc_w || ly >= sc_h || fp >= F * 4) return;

    int sh = int(p.image.y >> 1);
    uint h_rows = uint(p.hregion.y);
    int hy0 = p.hregion.x;
    int gy = p.region.y + int(ly);

    float2 total = float2(0.0f);
    for (int dy = -4; dy <= 4; ++dy) {
        int ry = clamp(gy + dy, 0, sh - 1);
        uint hly = uint(ry - hy0);
        total += horiz[(fp * h_rows + hly) * sc_w + lx];
    }
    float mass = total.y / 81.0f;
    float denom = max(mass, 1e-6f);
    expected[(fp * sc_h + ly) * sc_w + lx] = (total.x / 81.0f) / denom;
}

// -----------------------------------------------------------------------------
// Stage 2b: 17-channel FrameCheck inputs + per-frame availability/censoring
// -----------------------------------------------------------------------------
struct N7V5FrameInputsParams {
    uint4 image;        // (W, H, F, 0)
    uint4 flow_grid;    // (GW, GH, full_W, full_H)
    uint4 fc_window;    // (cx0, cy0, fw, fh) in packed cells
    uint4 q_local;      // (q_lx0, q_ly0, q_pw, q_ph) query slice inside fc_window
    int4 exp_origin;    // (scx0, scy0, sc_w, sc_h) expected buffer origin & dims
    uint4 order;        // canonical_cfa_order: [red, red^1, blue^1, blue]
    float4 alpha[7];    // per-frame noise_alpha in physical phase order
    float4 beta[7];     // per-frame noise_beta in physical phase order
    float4 model_k0[7]; // (k0.x, k0.y, k1.x, k1.y)
    float4 model_k2[7]; // (k2.x, k2.y, 0, 0)
};

template <typename OutT, bool ClampFP16>
static inline void n7v5_frame_inputs_impl(device const float *raw,
                                          device const uchar *kinds,
                                          device const float2 *flow,
                                          device const float *reliability,
                                          device const float *expected,
                                          device OutT *inputs,
                                          device float *out_available,
                                          device float *out_censored,
                                          constant N7V5FrameInputsParams &p,
                                          uint2 gid) {
    uint lx = gid.x;
    uint ly = gid.y;
    uint fw = p.fc_window.z;
    uint fh = p.fc_window.w;
    if (lx >= fw || ly >= fh) return;

    uint W = p.image.x, H = p.image.y, F = p.image.z;
    int sw = int(W >> 1), sh = int(H >> 1);
    uint GW = p.flow_grid.x, GH = p.flow_grid.y;
    int cx = int(p.fc_window.x + lx);
    int cy = int(p.fc_window.y + ly);
    uint nx = uint(cx) * 2u;
    uint ny = uint(cy) * 2u;
    int scx0 = p.exp_origin.x, scy0 = p.exp_origin.y;
    int sc_w = p.exp_origin.z, sc_h = p.exp_origin.w;

    // Reference 4 physical phases, base lowpass, and reference spatial gradient squared.
    float ref_val[4];
    uchar ref_kind[4];
    bool ref_valid[4];
    float base[4];
    float grad_sq_ref[4];

    int cxl = max(cx - 1, 0), cxr = min(cx + 1, sw - 1);
    int cyu = max(cy - 1, 0), cyd = min(cy + 1, sh - 1);

    for (uint ph = 0; ph < 4; ++ph) {
        uint py = ph >> 1;
        uint px = ph & 1u;
        uint r_idx = (ny + py) * W + (nx + px);
        uchar rk = kinds[r_idx];
        ref_kind[ph] = rk;
        bool rv = (rk <= 2);
        ref_valid[ph] = rv;
        float rc = rv ? raw[r_idx] : 0.0f;
        ref_val[ph] = rc;

        uint e_idx = (ph * uint(sc_h) + uint(cy - scy0)) * uint(sc_w) + uint(cx - scx0);
        base[ph] = expected[e_idx];

        uint idx_r = (uint(cy) * 2u + py) * W + (uint(cxr) * 2u + px);
        uint idx_l = (uint(cy) * 2u + py) * W + (uint(cxl) * 2u + px);
        uint idx_d = (uint(cyd) * 2u + py) * W + (uint(cx) * 2u + px);
        uint idx_u = (uint(cyu) * 2u + py) * W + (uint(cx) * 2u + px);
        float vr = (kinds[idx_r] <= 2) ? 1.0f : 0.0f;
        float vl = (kinds[idx_l] <= 2) ? 1.0f : 0.0f;
        float vd = (kinds[idx_d] <= 2) ? 1.0f : 0.0f;
        float vu = (kinds[idx_u] <= 2) ? 1.0f : 0.0f;
        float rr = (vr > 0.0f) ? raw[idx_r] : 0.0f;
        float rl = (vl > 0.0f) ? raw[idx_l] : 0.0f;
        float rd = (vd > 0.0f) ? raw[idx_d] : 0.0f;
        float ru = (vu > 0.0f) ? raw[idx_u] : 0.0f;
        float dr = rr - rc;
        float dl = rc - rl;
        float dd = rd - rc;
        float du = rc - ru;
        float wx = max(vr + vl, 1.0f);
        float wy = max(vd + vu, 1.0f);
        grad_sq_ref[ph] = rv ? (0.25f * ((dr * dr * vr + dl * dl * vl) / wx +
                                         (dd * dd * vd + du * du * vu) / wy)) : 0.0f;
    }

    float base_mean = 0.25f * (base[0] + base[1] + base[2] + base[3]);
    float a0_mean = 0.25f * (p.alpha[0].x + p.alpha[0].y + p.alpha[0].z + p.alpha[0].w);
    float b0_mean = 0.25f * (p.beta[0].x + p.beta[0].y + p.beta[0].z + p.beta[0].w);
    float b_pos = max(base_mean, 0.0f);
    float amplitude = b_pos + 2.0f * sqrt(max(a0_mean * b_pos + b0_mean, 1e-16f));

    bool in_query = (lx >= p.q_local.x && lx < p.q_local.x + p.q_local.z &&
                     ly >= p.q_local.y && ly < p.q_local.y + p.q_local.w);
    uint qlx = lx - p.q_local.x;
    uint qly = ly - p.q_local.y;
    uint q_pw = p.q_local.z;
    uint q_ph = p.q_local.w;

    float f_full_w = float(p.flow_grid.z);
    float f_full_h = float(p.flow_grid.w);
    float f_scale = max(max(f_full_h, f_full_w), 1.0f);
    float fx_c = float(nx) + 0.5f;
    float fy_c = float(ny) + 0.5f;
    float xn_c = (fx_c - 0.5f * f_full_w) / f_scale;
    float yn_c = (fy_c - 0.5f * f_full_h) / f_scale;

    for (uint f = 0; f < F; ++f) {
        float val_norm[4];
        float ref_norm[4];
        float diff_ch[4];
        float zt_sq[4];
        float avail_p[4];
        float paired_count = 0.0f;

        for (uint ph = 0; ph < 4; ++ph) {
            uint py = ph >> 1;
            uint px = ph & 1u;
            float2 shift = n7v5_flow_at(flow, f, float(nx + px), float(ny + py), GH, GW);
            float sx = ((float(nx + px) + shift.x) - float(px)) * 0.5f;
            float sy = ((float(ny + py) + shift.y) - float(py)) * 0.5f;
            float x0 = floor(sx);
            float y0 = floor(sy);
            float fx = sx - x0;
            float fy = sy - y0;

            float tap_w[4] = {
                (1.0f - fx) * (1.0f - fy),
                fx * (1.0f - fy),
                (1.0f - fx) * fy,
                fx * fy
            };
            int tap_dx[4] = {0, 1, 0, 1};
            int tap_dy[4] = {0, 0, 1, 1};

            float mass = 0.0f, total = 0.0f, clipped = 0.0f, propagated = 0.0f;
            float afp = p.alpha[f][ph];
            float bfp = p.beta[f][ph];
            uint exp_plane_base = (f * 4u + ph) * uint(sc_h) * uint(sc_w);

            for (uint t = 0; t < 4; ++t) {
                int ix = int(x0) + tap_dx[t];
                int iy = int(y0) + tap_dy[t];
                bool inside = (ix >= 0 && ix < sw && iy >= 0 && iy < sh);
                int c_ix = clamp(ix, 0, sw - 1);
                int c_iy = clamp(iy, 0, sh - 1);
                uint raw_idx = (f * H + uint(c_iy) * 2u + py) * W + (uint(c_ix) * 2u + px);
                uchar k = kinds[raw_idx];
                bool valid = inside && (k <= 2);
                float share = valid ? tap_w[t] : 0.0f;
                float v = valid ? raw[raw_idx] : 0.0f;
                mass += share;
                total += share * v;
                if (k == 1 || k == 2) {
                    clipped += share;
                }
                int e_ix = clamp(c_ix - scx0, 0, sc_w - 1);
                int e_iy = clamp(c_iy - scy0, 0, sc_h - 1);
                float exp_v = expected[exp_plane_base + uint(e_iy) * uint(sc_w) + uint(e_ix)];
                float var_tap = afp * max(exp_v, 0.0f) + bfp;
                propagated += (share * share) * var_tap;
            }

            float denom = max(mass, 1e-6f);
            float value = total / denom;
            float seen = mass;
            float cens_p = clipped / denom;
            float source_var = propagated / (denom * denom);

            if (in_query) {
                uint obs_idx = ((f * 4u + ph) * q_ph + qly) * q_pw + qlx;
                out_available[obs_idx] = seen;
                out_censored[obs_idx] = cens_p;
            }

            if (f >= 1) {
                float a0p = p.alpha[0][ph];
                float b0p = p.beta[0][ph];
                float bp = max(base[ph], 0.0f);
                float sigma_base = sqrt(max(a0p * bp + b0p, 1e-16f));
                float ref_signal = (ref_kind[ph] == 0)
                    ? min(bp, max(ref_val[ph], 0.0f) + 3.0f * sigma_base)
                    : bp;
                float ref_var = a0p * ref_signal + b0p;

                bool paired = (seen > 0.0f) && ref_valid[ph];
                float raw_diff = value - ref_val[ph];
                diff_ch[ph] = paired ? (raw_diff / sqrt(max(source_var + ref_var, 1e-16f))) : 0.0f;
                float taylor_var = source_var + ref_var + N7V5_TAYLOR_POS_SIGMA_SQ * grad_sq_ref[ph];
                zt_sq[ph] = paired ? ((raw_diff * raw_diff) / max(taylor_var, 1e-16f)) : 0.0f;
                val_norm[ph] = paired ? ((value - base[ph]) / amplitude) : 0.0f;
                ref_norm[ph] = paired ? ((ref_val[ph] - base[ph]) / amplitude) : 0.0f;
                avail_p[ph] = seen;
                if (paired) paired_count += 1.0f;
            }
        }

        if (f >= 1) {
            float mask = 0.25f * (avail_p[0] * (ref_valid[0] ? 1.0f : 0.0f) +
                                  avail_p[1] * (ref_valid[1] ? 1.0f : 0.0f) +
                                  avail_p[2] * (ref_valid[2] ? 1.0f : 0.0f) +
                                  avail_p[3] * (ref_valid[3] ? 1.0f : 0.0f));
            bool has_paired = (mask > 0.0f);
            float rel = clamp(reliability[(f * uint(sh) + uint(cy)) * uint(sw) + uint(cx)], 0.0f, 1.0f);

            float2 f_center = n7v5_flow_at(flow, f, fx_c, fy_c, GH, GW);
            float2 f_dx = n7v5_flow_at(flow, f, fx_c + 8.0f, fy_c, GH, GW)
                        - n7v5_flow_at(flow, f, fx_c - 8.0f, fy_c, GH, GW);
            float2 f_dy = n7v5_flow_at(flow, f, fx_c, fy_c + 8.0f, GH, GW)
                        - n7v5_flow_at(flow, f, fx_c, fy_c - 8.0f, GH, GW);
            float grad_sq = dot(f_dx, f_dx) + dot(f_dy, f_dy);
            float flow_grad = has_paired ? n7v5_log1p(grad_sq > 0.0f ? sqrt(max(grad_sq, 1e-24f)) : 0.0f) : 0.0f;

            float2 f_lap = n7v5_flow_at(flow, f, fx_c + 16.0f, fy_c, GH, GW)
                         + n7v5_flow_at(flow, f, fx_c - 16.0f, fy_c, GH, GW)
                         + n7v5_flow_at(flow, f, fx_c, fy_c + 16.0f, GH, GW)
                         + n7v5_flow_at(flow, f, fx_c, fy_c - 16.0f, GH, GW)
                         - 4.0f * f_center;
            float lap_sq = dot(f_lap, f_lap);
            float flow_lap = has_paired ? n7v5_log1p(lap_sq > 0.0f ? sqrt(max(lap_sq, 1e-24f)) : 0.0f) : 0.0f;

            float2 k0 = p.model_k0[f].xy;
            float2 k1 = p.model_k0[f].zw;
            float2 k2 = p.model_k2[f].xy;
            float2 h_pred = k0 + k1 * xn_c + k2 * yn_c;
            float2 out_d = f_center - h_pred;
            float out_sq = dot(out_d, out_d);
            float flow_outlier = has_paired ? n7v5_log1p(out_sq > 0.0f ? sqrt(max(out_sq, 1e-24f)) : 0.0f) : 0.0f;

            float z_mean_sq = (zt_sq[0] + zt_sq[1] + zt_sq[2] + zt_sq[3]) / max(paired_count, 1.0f);
            float z_taylor = has_paired ? n7v5_log1p(z_mean_sq > 0.0f ? sqrt(max(z_mean_sq, 1e-24f)) : 0.0f) : 0.0f;

            float ch[17];
            for (uint k = 0; k < 4; ++k) {
                uint ph = p.order[k];
                ch[k]      = val_norm[ph];
                ch[4 + k]  = ref_norm[ph];
                ch[8 + k]  = diff_ch[ph];
            }
            ch[12] = rel * mask;
            ch[13] = flow_grad;
            ch[14] = flow_lap;
            ch[15] = flow_outlier;
            ch[16] = z_taylor;

            uint plane_stride = fh * fw;
            uint frame_base = (f - 1u) * 17u * plane_stride + ly * fw + lx;
            for (uint c = 0; c < 17; ++c) {
                float v = ch[c];
                if (ClampFP16) {
                    v = clamp(v, -N7V5_FEATURE_LIMIT, N7V5_FEATURE_LIMIT);
                }
                inputs[frame_base + c * plane_stride] = OutT(v);
            }
        }
    }
}

kernel void n7v5_frame_inputs_f16(device const float *raw [[buffer(0)]],
                                  device const uchar *kinds [[buffer(1)]],
                                  device const float2 *flow [[buffer(2)]],
                                  device const float *reliability [[buffer(3)]],
                                  device const float *expected [[buffer(4)]],
                                  device half *inputs [[buffer(5)]],
                                  device float *out_available [[buffer(6)]],
                                  device float *out_censored [[buffer(7)]],
                                  constant N7V5FrameInputsParams &p [[buffer(8)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    n7v5_frame_inputs_impl<half, true>(raw, kinds, flow, reliability, expected,
                                       inputs, out_available, out_censored, p, gid);
}

kernel void n7v5_frame_inputs_f32(device const float *raw [[buffer(0)]],
                                  device const uchar *kinds [[buffer(1)]],
                                  device const float2 *flow [[buffer(2)]],
                                  device const float *reliability [[buffer(3)]],
                                  device const float *expected [[buffer(4)]],
                                  device float *inputs [[buffer(5)]],
                                  device float *out_available [[buffer(6)]],
                                  device float *out_censored [[buffer(7)]],
                                  constant N7V5FrameInputsParams &p [[buffer(8)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    n7v5_frame_inputs_impl<float, false>(raw, kinds, flow, reliability, expected,
                                         inputs, out_available, out_censored, p, gid);
}

// -----------------------------------------------------------------------------
// Stage 3a: 2x Lattice Unfold (with V4/V5 uncensored-priority upper-censor decay)
// -----------------------------------------------------------------------------
struct N7V5UnfoldParams {
    uint4 image;    // (W, H, F, flags: bit0=frame_check, bit1=offset)
    uint4 grid;     // (GW, GH, map_fw, map_fh)
    uint4 query;    // (qx, qy, qw, qh) in native pixels
    uint4 map_org;  // (fx, fy, 0, 0) map_origin in native pixels
    uint4 cfa;      // physical phase -> RGB channel (0,1,2)
};

kernel void n7v5_unfold(device const float *raw [[buffer(0)]],
                        device const uchar *kinds [[buffer(1)]],
                        device const float2 *flow [[buffer(2)]],
                        device const float *confidence [[buffer(3)]], // [F-1, 3, fh, fw] (support frames)
                        device const float *offset [[buffer(4)]],     // [F-1, 2, fh, fw] (support frames)
                        device float *out_W [[buffer(5)]],
                        device float *out_S [[buffer(6)]],
                        device float *out_MX [[buffer(7)]],
                        device float *out_MY [[buffer(8)]],
                        device float *out_C [[buffer(9)]],
                        constant N7V5UnfoldParams &p [[buffer(10)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint out_w = p.query.z * 2u;
    uint out_h = p.query.w * 2u;
    if (gid.x >= out_w || gid.y >= out_h) return;

    uint W = p.image.x, H = p.image.y, F = p.image.z;
    bool use_fc = (p.image.w & 1u) != 0u;
    bool use_off = (p.image.w & 2u) != 0u;
    uint GW = p.grid.x, GH = p.grid.y;
    uint map_fw = p.grid.z, map_fh = p.grid.w;

    uint jx = p.query.x * 2u + gid.x;
    uint jy = p.query.y * 2u + gid.y;
    float qx = float(jx) * 0.5f - 0.25f;
    float qy = float(jy) * 0.5f - 0.25f;

    // Bilinear cell coordinates for confidence & offset maps.
    float yc = clamp((float(jy) + 0.5f) * 0.25f - 0.5f - float(p.map_org.y) * 0.5f,
                     0.0f, float(max(int(map_fh) - 1, 0)));
    float xc = clamp((float(jx) + 0.5f) * 0.25f - 0.5f - float(p.map_org.x) * 0.5f,
                     0.0f, float(max(int(map_fw) - 1, 0)));
    int y0_i = min(int(floor(yc)), max(int(map_fh) - 2, 0));
    int x0_i = min(int(floor(xc)), max(int(map_fw) - 2, 0));
    int y1_i = min(y0_i + 1, int(map_fh) - 1);
    int x1_i = min(x0_i + 1, int(map_fw) - 1);
    float wy = yc - float(y0_i);
    float wx = xc - float(x0_i);
    uint map_plane = map_fh * map_fw;

    float f_rs[7];
    float f_val[7];
    float f_ox[7];
    float f_oy[7];
    uchar f_kind[7];
    uint f_col[7];
    float3 w_uncens = float3(0.0f);

    for (uint f = 0; f < F; ++f) {
        float2 shift = n7v5_flow_at(flow, f, qx, qy, GH, GW);
        if (f >= 1 && use_fc && use_off) {
            uint ob0 = ((f - 1u) * 2u) * map_plane;
            uint ob1 = ob0 + map_plane;
            float ox_top = offset[ob0 + uint(y0_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                         + offset[ob0 + uint(y0_i) * map_fw + uint(x1_i)] * wx;
            float ox_bot = offset[ob0 + uint(y1_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                         + offset[ob0 + uint(y1_i) * map_fw + uint(x1_i)] * wx;
            float oy_top = offset[ob1 + uint(y0_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                         + offset[ob1 + uint(y0_i) * map_fw + uint(x1_i)] * wx;
            float oy_bot = offset[ob1 + uint(y1_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                         + offset[ob1 + uint(y1_i) * map_fw + uint(x1_i)] * wx;
            shift.x += ox_top * (1.0f - wy) + ox_bot * wy;
            shift.y += oy_top * (1.0f - wy) + oy_bot * wy;
        }
        float sx = qx + shift.x;
        float sy = qy + shift.y;
        float px = rint(sx);
        float py = rint(sy);
        float ox = px - sx;
        float oy = py - sy;
        float tx = 1.0f - 2.0f * abs(ox);
        float ty = 1.0f - 2.0f * abs(oy);
        float weight = (tx > 0.0f ? tx : 0.0f) * (ty > 0.0f ? ty : 0.0f);

        int ix_raw = int(px);
        int iy_raw = int(py);
        bool inside = (ix_raw >= 0 && ix_raw < int(W) && iy_raw >= 0 && iy_raw < int(H));
        uint ix = uint(clamp(ix_raw, 0, int(W) - 1));
        uint iy = uint(clamp(iy_raw, 0, int(H) - 1));
        uint idx = (f * H + iy) * W + ix;
        uchar kind = kinds[idx];
        bool valid = inside && (kind <= 2);
        float val = valid ? raw[idx] : 0.0f;
        weight = valid ? weight : 0.0f;

        uint phase = ((iy & 1u) << 1u) | (ix & 1u);
        uint col = p.cfa[phase];

        float conf = 1.0f;
        if (f >= 1 && use_fc) {
            uint cb = ((f - 1u) * 3u + col) * map_plane;
            float c_top = confidence[cb + uint(y0_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                        + confidence[cb + uint(y0_i) * map_fw + uint(x1_i)] * wx;
            float c_bot = confidence[cb + uint(y1_i) * map_fw + uint(x0_i)] * (1.0f - wx)
                        + confidence[cb + uint(y1_i) * map_fw + uint(x1_i)] * wx;
            conf = c_top * (1.0f - wy) + c_bot * wy;
        }
        float rs = weight * conf;
        f_rs[f] = rs;
        f_val[f] = val;
        f_ox[f] = ox;
        f_oy[f] = oy;
        f_kind[f] = kind;
        f_col[f] = col;
        if (kind == 0) {
            w_uncens[col] += rs;
        }
    }

    float3 decay;
    decay.x = (w_uncens.x > 0.25f) ? exp(-4.0f * w_uncens.x) : 1.0f;
    decay.y = (w_uncens.y > 0.25f) ? exp(-4.0f * w_uncens.y) : 1.0f;
    decay.z = (w_uncens.z > 0.25f) ? exp(-4.0f * w_uncens.z) : 1.0f;

    float3 acc_W = float3(0.0f);
    float3 acc_S = float3(0.0f);
    float3 acc_MX = float3(0.0f);
    float3 acc_MY = float3(0.0f);
    float3 acc_C = float3(0.0f);

    for (uint f = 0; f < F; ++f) {
        uint col = f_col[f];
        float rs = f_rs[f];
        uchar kind = f_kind[f];
        bool upper_support = (f >= 1) && (kind == 1);
        float share = upper_support ? (rs * decay[col]) : rs;
        acc_W[col]  += share;
        acc_S[col]  += share * f_val[f];
        acc_MX[col] += share * (f_ox[f] * 2.0f);
        acc_MY[col] += share * (f_oy[f] * 2.0f);
        if (kind == 1 || kind == 2) {
            acc_C[col] += rs;
        }
    }

    uint plane_stride = out_h * out_w;
    uint pos = gid.y * out_w + gid.x;
    for (uint c = 0; c < 3; ++c) {
        uint idx = c * plane_stride + pos;
        out_W[idx]  = acc_W[c];
        out_S[idx]  = acc_S[c];
        out_MX[idx] = acc_MX[c];
        out_MY[idx] = acc_MY[c];
        out_C[idx]  = acc_C[c];
    }
}

// -----------------------------------------------------------------------------
// Stage 3b: 6-level hole-free physical fill pyramid
// -----------------------------------------------------------------------------
struct N7V5FillDownParams {
    uint4 dims; // (in_w, in_h, out_w, out_h)
};

kernel void n7v5_fill_downsample(device const float *in_S [[buffer(0)]],
                                 device const float *in_W [[buffer(1)]],
                                 device float *out_S [[buffer(2)]],
                                 device float *out_W [[buffer(3)]],
                                 constant N7V5FillDownParams &p [[buffer(4)]],
                                 uint3 gid [[thread_position_in_grid]]) {
    uint x = gid.x, y = gid.y, c = gid.z;
    uint in_w = p.dims.x, in_h = p.dims.y, out_w = p.dims.z, out_h = p.dims.w;
    if (x >= out_w || y >= out_h || c >= 3) return;

    uint in_plane = in_h * in_w;
    uint base = c * in_plane;
    float s_sum = 0.0f, w_sum = 0.0f;
    for (uint dy = 0; dy < 2; ++dy) {
        uint sy = y * 2u + dy;
        if (sy >= in_h) continue;
        for (uint dx = 0; dx < 2; ++dx) {
            uint sx = x * 2u + dx;
            if (sx >= in_w) continue;
            uint idx = base + sy * in_w + sx;
            s_sum += in_S[idx];
            w_sum += in_W[idx];
        }
    }
    uint out_idx = (c * out_h + y) * out_w + x;
    out_S[out_idx] = s_sum;
    out_W[out_idx] = w_sum;
}

struct N7V5FillCoarsestParams {
    uint4 dims; // (w, h, has_pyramid, 0)
    float4 cfg; // (floor, min_mass, 0, 0)
};

kernel void n7v5_fill_coarsest(device const float *in_S [[buffer(0)]],
                               device const float *in_W [[buffer(1)]],
                               device float *out_est [[buffer(2)]],
                               constant N7V5FillCoarsestParams &p [[buffer(3)]],
                               uint3 gid [[thread_position_in_grid]]) {
    uint x = gid.x, y = gid.y, c = gid.z;
    uint w = p.dims.x, h = p.dims.y;
    if (x >= w || y >= h || c >= 3) return;

    uint idx = (c * h + y) * w + x;
    float sv = in_S[idx];
    float wv = in_W[idx];
    if (p.dims.z == 0u) {
        out_est[idx] = sv / max(wv, p.cfg.x);
        return;
    }
    float min_mass = p.cfg.y;
    bool sparse = (wv < min_mass);
    float denom = sparse ? min_mass : wv;
    float frac = sparse ? (wv / min_mass) : 1.0f;
    out_est[idx] = (sv / denom) * (frac * (3.0f - 2.0f * frac));
}

struct N7V5FillUpParams {
    uint4 fine;   // (lh, lw, oy, ox)
    uint4 coarse; // (clh, clw, ch, cw)
    float4 scale; // (ch/gh, cw/gw, floor, 0)
};

kernel void n7v5_fill_upsample(device const float *fine_S [[buffer(0)]],
                               device const float *fine_W [[buffer(1)]],
                               device const float *coarse_est [[buffer(2)]],
                               device float *fine_est [[buffer(3)]],
                               constant N7V5FillUpParams &p [[buffer(4)]],
                               uint3 gid [[thread_position_in_grid]]) {
    uint x = gid.x, y = gid.y, c = gid.z;
    uint lh = p.fine.x, lw = p.fine.y;
    if (x >= lw || y >= lh || c >= 3) return;

    uint oy = p.fine.z, ox = p.fine.w;
    uint clh = p.coarse.x, clw = p.coarse.y;
    uint ch = p.coarse.z, cw = p.coarse.w;

    float yy_g = (float(oy + y) + 0.5f) * p.scale.x - 0.5f;
    float xx_g = (float(ox + x) + 0.5f) * p.scale.y - 0.5f;
    float yy = clamp(clamp(yy_g, 0.0f, float(ch - 1)) - float(oy >> 1), 0.0f, float(clh - 1));
    float xx = clamp(clamp(xx_g, 0.0f, float(cw - 1)) - float(ox >> 1), 0.0f, float(clw - 1));

    int y0 = min(int(floor(yy)), max(int(clh) - 2, 0));
    int x0 = min(int(floor(xx)), max(int(clw) - 2, 0));
    int y1 = min(y0 + 1, int(clh) - 1);
    int x1 = min(x0 + 1, int(clw) - 1);
    float fy = yy - float(y0);
    float fx = xx - float(x0);

    uint cbase = c * clh * clw;
    float v00 = coarse_est[cbase + uint(y0) * clw + uint(x0)];
    float v10 = coarse_est[cbase + uint(y0) * clw + uint(x1)];
    float v01 = coarse_est[cbase + uint(y1) * clw + uint(x0)];
    float v11 = coarse_est[cbase + uint(y1) * clw + uint(x1)];
    float top = v00 * (1.0f - fx) + v10 * fx;
    float bot = v01 * (1.0f - fx) + v11 * fx;
    float coarse = top * (1.0f - fy) + bot * fy;

    uint idx = (c * lh + y) * lw + x;
    float sv = fine_S[idx];
    float wv = fine_W[idx];
    float trust = (wv < 1.0f) ? wv : 1.0f;
    fine_est[idx] = trust * (sv / max(wv, p.scale.z)) + (1.0f - trust) * coarse;
}

// -----------------------------------------------------------------------------
// Stage 3c: Local radiometric normalization (base, amplitude, statistics, auxiliary)
// -----------------------------------------------------------------------------
struct N7V5NormParams {
    uint4 dims;      // (pw, ph, pw_pad, ph_pad) in packed cells
    uint4 image;     // (W, H, F, lowpass_radius)
    uint4 query;     // (qx, qy, q_fc_lx0, q_fc_ly0) qx/qy native; q_fc_l* in map cells
    uint4 map_dims;  // (map_fw, map_fh, frame_check_enabled, 0)
    uint4 cfa;       // physical phase -> RGB (0,1,2)
    uint4 order;     // canonical_cfa_order: [red, red^1, blue^1, blue]
    float4 alpha_rgb;// (aR, aG, aB, alpha_bar)
    float4 beta_rgb; // (bR, bG, bB, beta_bar)
    float4 white;    // (wR, wG, wB, 0)
};

kernel void n7v5_norm_pack(device const float *physical [[buffer(0)]],
                           device float *packed [[buffer(1)]],
                           device float *amp_cell [[buffer(2)]],
                           constant N7V5NormParams &p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint cx = gid.x, cy = gid.y;
    uint pw = p.dims.x, ph = p.dims.y;
    if (cx >= pw || cy >= ph) return;

    uint w2 = pw * 4u, h2 = ph * 4u;
    uint plane2 = h2 * w2;
    uint cell_plane = ph * pw;

    float3 avg = float3(0.0f);
    for (uint c = 0; c < 3; ++c) {
        float sum = 0.0f;
        uint cbase = c * plane2;
        for (uint dy = 0; dy < 4; ++dy) {
            uint row = cbase + (cy * 4u + dy) * w2 + cx * 4u;
            sum += physical[row] + physical[row + 1] + physical[row + 2] + physical[row + 3];
        }
        float v = sum * 0.0625f;
        avg[c] = v;
        packed[c * cell_plane + cy * pw + cx] = v;
    }

    float bright = max(0.25f * avg.x + 0.5f * avg.y + 0.25f * avg.z, 0.0f);
    float a_cell = bright + 2.0f * sqrt(max(p.alpha_rgb.w * bright + p.beta_rgb.w, 1e-16f));
    amp_cell[cy * pw + cx] = a_cell;
}

kernel void n7v5_norm_base_amp(device const float *packed [[buffer(0)]],
                               device const float *amp_cell [[buffer(1)]],
                               device float *out_base [[buffer(2)]],
                               device float *out_amp [[buffer(3)]],
                               device float *out_sigma [[buffer(4)]],
                               constant N7V5NormParams &p [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    uint cx = gid.x, cy = gid.y;
    uint pw = p.dims.x, ph = p.dims.y;
    if (cx >= pw || cy >= ph) return;

    uint cell_plane = ph * pw;
    uint pos = cy * pw + cx;

    float3 base_rgb;
    float amp;

    if (p.image.w == 0u) {
        base_rgb = float3(packed[pos], packed[cell_plane + pos], packed[2u * cell_plane + pos]);
        amp = amp_cell[pos];
    } else {
        // radius == 1: Weber-compatibility bilateral lowpass for base,
        // separable [0.25, 0.5, 0.25] log-domain Gaussian lowpass for amplitude.
        const float w1d[3] = {0.25f, 0.5f, 0.25f};
        float a_c = max(amp_cell[pos], 1e-24f);
        float w_sum = 0.0f;
        float3 acc = float3(0.0f);
        float log_acc = 0.0f;

        for (int dy = -1; dy <= 1; ++dy) {
            uint ny = uint(clamp(int(cy) + dy, 0, int(ph) - 1));
            float wy = w1d[dy + 1];
            for (int dx = -1; dx <= 1; ++dx) {
                uint nx = uint(clamp(int(cx) + dx, 0, int(pw) - 1));
                float w2d = wy * w1d[dx + 1];
                uint npos = ny * pw + nx;
                float a_raw = amp_cell[npos];
                log_acc += w2d * log(max(a_raw, 1e-12f));

                float compat = 1.0f;
                if (dy != 0 || dx != 0) {
                    float a_n = max(a_raw, 1e-24f);
                    float r = min(a_c, a_n) / max(a_c, a_n);
                    float t = (2.0f * r) / (1.0f + r * r);
                    compat = t * t;
                }
                float wk = w2d * compat;
                w_sum += wk;
                acc.x += wk * packed[npos];
                acc.y += wk * packed[cell_plane + npos];
                acc.z += wk * packed[2u * cell_plane + npos];
            }
        }
        base_rgb = acc / w_sum;
        amp = exp(log_acc);
    }

    out_amp[pos] = amp;
    for (uint c = 0; c < 3; ++c) {
        out_base[c * cell_plane + pos] = base_rgb[c];
        float sig = sqrt(max(p.alpha_rgb[c] * max(base_rgb[c], 0.0f) + p.beta_rgb[c], 1e-30f));
        out_sigma[c * cell_plane + pos] = sig;
    }
}

template <typename OutT, bool ClampFP16>
static inline void n7v5_norm_statistics_impl(device const float *physical,
                                             device const float *W_buf,
                                             device const float *S_buf,
                                             device const float *MX_buf,
                                             device const float *MY_buf,
                                             device const float *C_buf,
                                             device const float *base_buf,
                                             device const float *amp_buf,
                                             device OutT *out_stats,
                                             constant N7V5NormParams &p,
                                             uint2 gid) {
    uint pw = p.dims.x, ph = p.dims.y;
    uint pw_pad = p.dims.z, ph_pad = p.dims.w;
    uint w2_pad = pw_pad * 4u, h2_pad = ph_pad * 4u;
    if (gid.x >= w2_pad || gid.y >= h2_pad) return;

    uint w2 = pw * 4u, h2 = ph * 4u;
    uint sx = min(gid.x, w2 - 1u);
    uint sy = min(gid.y, h2 - 1u);

    // Bilinear align_corners=False upsampling of base and amplitude from [ph, pw] -> [4*ph, 4*pw].
    float yc = clamp((float(sy) + 0.5f) * 0.25f - 0.5f, 0.0f, float(ph - 1u));
    float xc = clamp((float(sx) + 0.5f) * 0.25f - 0.5f, 0.0f, float(pw - 1u));
    int y0 = min(int(floor(yc)), max(int(ph) - 2, 0));
    int x0 = min(int(floor(xc)), max(int(pw) - 2, 0));
    int y1 = min(y0 + 1, int(ph) - 1);
    int x1 = min(x0 + 1, int(pw) - 1);
    float fy = yc - float(y0);
    float fx = xc - float(x0);

    uint i00 = uint(y0) * pw + uint(x0);
    uint i10 = uint(y0) * pw + uint(x1);
    uint i01 = uint(y1) * pw + uint(x0);
    uint i11 = uint(y1) * pw + uint(x1);

    float a_top = amp_buf[i00] * (1.0f - fx) + amp_buf[i10] * fx;
    float a_bot = amp_buf[i01] * (1.0f - fx) + amp_buf[i11] * fx;
    float amp_2x = a_top * (1.0f - fy) + a_bot * fy;

    uint cell_plane = ph * pw;
    uint in_plane = h2 * w2;
    uint in_pos = sy * w2 + sx;
    uint out_plane = h2_pad * w2_pad;
    uint out_pos = gid.y * w2_pad + gid.x;

    for (uint c = 0; c < 3; ++c) {
        uint cb = c * cell_plane;
        float b_top = base_buf[cb + i00] * (1.0f - fx) + base_buf[cb + i10] * fx;
        float b_bot = base_buf[cb + i01] * (1.0f - fx) + base_buf[cb + i11] * fx;
        float base_2x = b_top * (1.0f - fy) + b_bot * fy;

        uint idx = c * in_plane + in_pos;
        float phys = physical[idx];
        float w = W_buf[idx];
        float s = S_buf[idx];
        float mx = MX_buf[idx];
        float my = MY_buf[idx];
        float cc = C_buf[idx];
        float denom = w + N7V5_WEIGHT_SMOOTHING;

        float f[6];
        f[0] = (phys - base_2x) / amp_2x;
        f[1] = (s - w * base_2x) / (denom * amp_2x);
        f[2] = n7v5_log1p(w) / N7V5_LN2;
        f[3] = mx / denom;
        f[4] = my / denom;
        f[5] = cc / denom;

        for (uint k = 0; k < 6; ++k) {
            float v = f[k];
            if (ClampFP16) {
                v = clamp(v, -N7V5_FEATURE_LIMIT, N7V5_FEATURE_LIMIT);
            }
            out_stats[(c * 6u + k) * out_plane + out_pos] = OutT(v);
        }
    }
}

kernel void n7v5_norm_statistics_f16(device const float *physical [[buffer(0)]],
                                     device const float *W_buf [[buffer(1)]],
                                     device const float *S_buf [[buffer(2)]],
                                     device const float *MX_buf [[buffer(3)]],
                                     device const float *MY_buf [[buffer(4)]],
                                     device const float *C_buf [[buffer(5)]],
                                     device const float *base_buf [[buffer(6)]],
                                     device const float *amp_buf [[buffer(7)]],
                                     device half *out_stats [[buffer(8)]],
                                     constant N7V5NormParams &p [[buffer(9)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    n7v5_norm_statistics_impl<half, true>(physical, W_buf, S_buf, MX_buf, MY_buf, C_buf,
                                          base_buf, amp_buf, out_stats, p, gid);
}

kernel void n7v5_norm_statistics_f32(device const float *physical [[buffer(0)]],
                                     device const float *W_buf [[buffer(1)]],
                                     device const float *S_buf [[buffer(2)]],
                                     device const float *MX_buf [[buffer(3)]],
                                     device const float *MY_buf [[buffer(4)]],
                                     device const float *C_buf [[buffer(5)]],
                                     device const float *base_buf [[buffer(6)]],
                                     device const float *amp_buf [[buffer(7)]],
                                     device float *out_stats [[buffer(8)]],
                                     constant N7V5NormParams &p [[buffer(9)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    n7v5_norm_statistics_impl<float, false>(physical, W_buf, S_buf, MX_buf, MY_buf, C_buf,
                                            base_buf, amp_buf, out_stats, p, gid);
}

template <typename OutT, bool ClampFP16>
static inline void n7v5_norm_auxiliary_impl(device const float *raw,
                                            device const uchar *kinds,
                                            device const float *reliability,
                                            device const float *available,  // [F, 4, ph, pw]
                                            device const float *censored,   // [F, 4, ph, pw]
                                            device const float *confidence, // [F-1, 3, map_fh, map_fw]
                                            device const float *physical,   // [3, 4*ph, 4*pw]
                                            device const float *base_buf,   // [3, ph, pw]
                                            device const float *amp_buf,    // [ph, pw]
                                            device const float *sigma_buf,  // [3, ph, pw]
                                            device OutT *out_aux,           // [24, ph_pad, pw_pad]
                                            device uchar *out_uncensored,   // [3, ph, pw]
                                            constant N7V5NormParams &p,
                                            uint2 gid) {
    uint pw = p.dims.x, ph = p.dims.y;
    uint pw_pad = p.dims.z, ph_pad = p.dims.w;
    if (gid.x >= pw_pad || gid.y >= ph_pad) return;

    uint cx = min(gid.x, pw - 1u);
    uint cy = min(gid.y, ph - 1u);
    uint W = p.image.x, H = p.image.y, F = p.image.z;
    uint sw = W >> 1, sh = H >> 1;
    uint gcx = (p.query.x >> 1) + cx;
    uint gcy = (p.query.y >> 1) + cy;

    uint cell_plane = ph * pw;
    uint pos = cy * pw + cx;

    float3 base_rgb = float3(base_buf[pos], base_buf[cell_plane + pos], base_buf[2u * cell_plane + pos]);
    float amp = amp_buf[pos];
    float3 sig_rgb = float3(sigma_buf[pos], sigma_buf[cell_plane + pos], sigma_buf[2u * cell_plane + pos]);

    float aux[24];

    // 0:4 canonical [R, Gr, Gb, B] reference
    for (uint k = 0; k < 4; ++k) {
        uint ph_idx = p.order[k];
        uint py = ph_idx >> 1;
        uint px = ph_idx & 1u;
        uint r_idx = (gcy * 2u + py) * W + (gcx * 2u + px);
        uchar rk = kinds[r_idx];
        uint col = p.cfa[ph_idx];
        aux[k] = (rk <= 2) ? ((raw[r_idx] - base_rgb[col]) / amp) : 0.0f;
    }

    // 4:8 canonical censored fraction & 8:11 support
    float avail_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float cens_num[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float3 support = float3(0.0f);

    uint fcx = p.query.z + cx;
    uint fcy = p.query.w + cy;
    uint map_fw = p.map_dims.x, map_fh = p.map_dims.y;
    uint map_plane = map_fh * map_fw;
    bool use_fc = (p.map_dims.z != 0u);

    float rel_sum = 0.0f;
    for (uint f = 0; f < F; ++f) {
        float ap[4];
        for (uint ph_idx = 0; ph_idx < 4; ++ph_idx) {
            uint oidx = (f * 4u + ph_idx) * cell_plane + pos;
            float a = available[oidx];
            ap[ph_idx] = a;
            avail_sum[ph_idx] += a;
            cens_num[ph_idx] += censored[oidx] * a;
        }
        float3 avail_col = float3(
            ap[p.order.x],
            0.5f * (ap[p.order.y] + ap[p.order.z]),
            ap[p.order.w]
        );
        float3 conf_f = float3(1.0f);
        if (f >= 1 && use_fc) {
            uint mpos = fcy * map_fw + fcx;
            conf_f.x = confidence[((f - 1u) * 3u + 0u) * map_plane + mpos];
            conf_f.y = confidence[((f - 1u) * 3u + 1u) * map_plane + mpos];
            conf_f.z = confidence[((f - 1u) * 3u + 2u) * map_plane + mpos];
        }
        support += avail_col * conf_f;
        rel_sum += clamp(reliability[(f * sh + gcy) * sw + gcx], 0.0f, 1.0f);
    }

    float cens_phase[4];
    for (uint ph_idx = 0; ph_idx < 4; ++ph_idx) {
        cens_phase[ph_idx] = cens_num[ph_idx] / max(avail_sum[ph_idx], 1e-6f);
    }
    for (uint k = 0; k < 4; ++k) {
        aux[4 + k] = cens_phase[p.order[k]];
    }

    float3 cens_col = float3(
        cens_phase[p.order.x],
        0.5f * (cens_phase[p.order.y] + cens_phase[p.order.z]),
        cens_phase[p.order.w]
    );
    if (gid.x < pw && gid.y < ph) {
        for (uint c = 0; c < 3; ++c) {
            out_uncensored[c * cell_plane + pos] = (cens_col[c] < 0.05f && support[c] > 0.5f) ? 1 : 0;
        }
    }

    aux[8]  = support.x;
    aux[9]  = support.y;
    aux[10] = support.z;
    aux[11] = rel_sum / float(F);
    aux[12] = log2(amp) * 0.125f;
    aux[13] = sig_rgb.x / amp;
    aux[14] = sig_rgb.y / amp;
    aux[15] = sig_rgb.z / amp;
    aux[16] = float(p.order.x >> 1);
    aux[17] = float(p.order.x & 1u);

    float amp_safe = max(amp, 1e-24f);
    aux[18] = n7v5_safe_asinh(max(p.white.x - base_rgb.x, 0.0f) / amp_safe);
    aux[19] = n7v5_safe_asinh(max(p.white.y - base_rgb.y, 0.0f) / amp_safe);
    aux[20] = n7v5_safe_asinh(max(p.white.z - base_rgb.z, 0.0f) / amp_safe);

    // 21:24 1x-cell detrended G plane slopes and guarded residual energy
    uint w2 = pw * 4u, h2 = ph * 4u;
    uint g_base = h2 * w2; // channel 1 (G)
    const float coords[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
    float gvals[16];
    float gmean = 0.0f;
    for (uint dy = 0; dy < 4; ++dy) {
        uint row = g_base + (cy * 4u + dy) * w2 + cx * 4u;
        for (uint dx = 0; dx < 4; ++dx) {
            float gv = physical[row + dx];
            gvals[dy * 4u + dx] = gv;
            gmean += gv;
        }
    }
    gmean *= 0.0625f;
    float gx_sum = 0.0f, gy_sum = 0.0f;
    for (uint dy = 0; dy < 4; ++dy) {
        for (uint dx = 0; dx < 4; ++dx) {
            float centered = gvals[dy * 4u + dx] - gmean;
            gx_sum += centered * coords[dx];
            gy_sum += centered * coords[dy];
        }
    }
    float gx = gx_sum / 20.0f;
    float gy = gy_sum / 20.0f;
    float res_sq_sum = 0.0f;
    for (uint dy = 0; dy < 4; ++dy) {
        for (uint dx = 0; dx < 4; ++dx) {
            float pr = (gvals[dy * 4u + dx] - gmean) - gx * coords[dx] - gy * coords[dy];
            res_sq_sum += pr * pr;
        }
    }
    float var_res = res_sq_sum * 0.0625f;
    float a_floor = 1e-4f * amp_safe;
    float denom_var = max(max(sig_rgb.y * sig_rgb.y, a_floor * a_floor), 1e-24f);
    aux[21] = gx / amp_safe;
    aux[22] = gy / amp_safe;
    aux[23] = n7v5_log1p(var_res / denom_var);

    uint out_plane = ph_pad * pw_pad;
    uint out_pos = gid.y * pw_pad + gid.x;
    for (uint k = 0; k < 24; ++k) {
        float v = aux[k];
        if (ClampFP16) {
            v = clamp(v, -N7V5_FEATURE_LIMIT, N7V5_FEATURE_LIMIT);
        }
        out_aux[k * out_plane + out_pos] = OutT(v);
    }
}

kernel void n7v5_norm_auxiliary_f16(device const float *raw [[buffer(0)]],
                                    device const uchar *kinds [[buffer(1)]],
                                    device const float *reliability [[buffer(2)]],
                                    device const float *available [[buffer(3)]],
                                    device const float *censored [[buffer(4)]],
                                    device const float *confidence [[buffer(5)]],
                                    device const float *physical [[buffer(6)]],
                                    device const float *base_buf [[buffer(7)]],
                                    device const float *amp_buf [[buffer(8)]],
                                    device const float *sigma_buf [[buffer(9)]],
                                    device half *out_aux [[buffer(10)]],
                                    device uchar *out_uncensored [[buffer(11)]],
                                    constant N7V5NormParams &p [[buffer(12)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    n7v5_norm_auxiliary_impl<half, true>(raw, kinds, reliability, available, censored, confidence,
                                         physical, base_buf, amp_buf, sigma_buf,
                                         out_aux, out_uncensored, p, gid);
}

kernel void n7v5_norm_auxiliary_f32(device const float *raw [[buffer(0)]],
                                    device const uchar *kinds [[buffer(1)]],
                                    device const float *reliability [[buffer(2)]],
                                    device const float *available [[buffer(3)]],
                                    device const float *censored [[buffer(4)]],
                                    device const float *confidence [[buffer(5)]],
                                    device const float *physical [[buffer(6)]],
                                    device const float *base_buf [[buffer(7)]],
                                    device const float *amp_buf [[buffer(8)]],
                                    device const float *sigma_buf [[buffer(9)]],
                                    device float *out_aux [[buffer(10)]],
                                    device uchar *out_uncensored [[buffer(11)]],
                                    constant N7V5NormParams &p [[buffer(12)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    n7v5_norm_auxiliary_impl<float, false>(raw, kinds, reliability, available, censored, confidence,
                                           physical, base_buf, amp_buf, sigma_buf,
                                           out_aux, out_uncensored, p, gid);
}

// -----------------------------------------------------------------------------
// Stage 4b: Double-sided soft-clamped physical residual application (FP32)
// -----------------------------------------------------------------------------
struct N7V5ApplyResidualParams {
    uint4 dims;       // (pw, ph, res_w2, res_h2)
    float4 sigma_read;// (srR, srG, srB, 0)
    float4 white;     // (wR, wG, wB, 0)
};

kernel void n7v5_apply_residual(device const float *physical [[buffer(0)]],
                                device const float *residual [[buffer(1)]],
                                device const float *amplitude [[buffer(2)]],
                                device const float *sigma [[buffer(3)]],
                                device const uchar *uncensored [[buffer(4)]],
                                device float *out_rgb [[buffer(5)]],
                                device atomic_uint *failure [[buffer(6)]],
                                constant N7V5ApplyResidualParams &p [[buffer(7)]],
                                uint3 gid [[thread_position_in_grid]]) {
    uint x = gid.x, y = gid.y, c = gid.z;
    uint pw = p.dims.x, ph = p.dims.y;
    uint w2 = pw * 4u, h2 = ph * 4u;
    if (x >= w2 || y >= h2 || c >= 3) return;

    float yc = clamp((float(y) + 0.5f) * 0.25f - 0.5f, 0.0f, float(ph - 1u));
    float xc = clamp((float(x) + 0.5f) * 0.25f - 0.5f, 0.0f, float(pw - 1u));
    int y0 = min(int(floor(yc)), max(int(ph) - 2, 0));
    int x0 = min(int(floor(xc)), max(int(pw) - 2, 0));
    int y1 = min(y0 + 1, int(ph) - 1);
    int x1 = min(x0 + 1, int(pw) - 1);
    float fy = yc - float(y0);
    float fx = xc - float(x0);

    uint i00 = uint(y0) * pw + uint(x0);
    uint i10 = uint(y0) * pw + uint(x1);
    uint i01 = uint(y1) * pw + uint(x0);
    uint i11 = uint(y1) * pw + uint(x1);

    float scale = (amplitude[i00] * (1.0f - fx) + amplitude[i10] * fx) * (1.0f - fy)
                + (amplitude[i01] * (1.0f - fx) + amplitude[i11] * fx) * fy;

    uint cell_plane = ph * pw;
    uint sb = c * cell_plane;
    float sigma_2x = (sigma[sb + i00] * (1.0f - fx) + sigma[sb + i10] * fx) * (1.0f - fy)
                   + (sigma[sb + i01] * (1.0f - fx) + sigma[sb + i11] * fx) * fy;
    sigma_2x = max(sigma_2x, 1e-24f);
    float sigma_lo = max(p.sigma_read[c], 1e-24f);

    uint out_idx = (c * h2 + y) * w2 + x;
    uint res_idx = (c * p.dims.w + y) * p.dims.z + x;
    float phys = physical[out_idx];
    float res = residual[res_idx];
    float raw_out = phys + res * scale;

    // Lower bound: -3*sigma_read knee, -4*sigma_read asymptote, anchored at min(phys, -3*sigma_read).
    float floor_val = min(phys, -3.0f * sigma_lo);
    float excess_lo = raw_out - floor_val;
    float out_val = raw_out;
    if (excess_lo < 0.0f) {
        float scaled_lo = max(excess_lo / sigma_lo, -1e6f);
        out_val = floor_val + sigma_lo * n7v5_safe_tanh(n7v5_safe_asinh(scaled_lo));
    }

    // Upper bound: white + 2*sigma_2x knee, gated by nearest-upsampled uncensored_cell.
    uchar gate = uncensored[sb + (y >> 2) * pw + (x >> 2)];
    if (gate != 0) {
        float ceil_val = max(phys, p.white[c] + 2.0f * sigma_2x);
        float excess_hi = out_val - ceil_val;
        if (excess_hi > 0.0f) {
            float scaled_hi = min(excess_hi / sigma_2x, 1e6f);
            out_val = ceil_val + sigma_2x * n7v5_safe_tanh(n7v5_safe_asinh(scaled_hi));
        }
    }

    if (!isfinite(out_val)) {
        atomic_fetch_or_explicit(failure, 1u, memory_order_relaxed);
    }
    out_rgb[out_idx] = out_val;
}
