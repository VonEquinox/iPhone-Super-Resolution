#ifndef GLASSCAM_N7V5_H
#define GLASSCAM_N7V5_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    // 0 success, 1 invalid input, 2 memory, 3 numerical, 4 cancellation, 5 I/O.
    int32_t status, system_error;
    char message[256];
} gc_n7v5_error;

typedef int32_t (*gc_n7v5_cancel_fn)(void *context);
typedef void (*gc_n7v5_progress_fn)(void *context, double fraction);

typedef struct {
    void *context;
    gc_n7v5_cancel_fn cancelled;
    gc_n7v5_progress_fn progress;
} gc_n7v5_callbacks;

// Validated memory-mapped N7-M v5 FP16 weight archive (184 tensors).
typedef struct gc_n7v5_weights gc_n7v5_weights;

gc_n7v5_weights *gc_n7v5_weights_load(const char *path, gc_n7v5_error *error);
void gc_n7v5_weights_destroy(gc_n7v5_weights *weights);
uint32_t gc_n7v5_weights_tensor_count(const gc_n7v5_weights *weights);
uint64_t gc_n7v5_weights_payload_bytes(const gc_n7v5_weights *weights);

// Compiled MPSGraph runner (FrameCheck + Prior) with bounded executable cache.
typedef struct gc_n7v5_graph gc_n7v5_graph;

// Borrows Objective-C id<MTLDevice> and retains weights' backing storage.
// use_fp16 != 0 uses production FP16 network weights/activations (with FP32 heads);
// use_fp16 == 0 runs full FP32 network arithmetic for reference validation.
gc_n7v5_graph *gc_n7v5_graph_create(void *device,
                                    const gc_n7v5_weights *weights,
                                    uint32_t use_fp16,
                                    gc_n7v5_error *error);
void gc_n7v5_graph_destroy(gc_n7v5_graph *graph);

// Burst evidence configuration shared by tiled and single-window execution.
// Noise arrays use physical Bayer phase order (0,0),(0,1),(1,0),(1,1) for up to 7 frames.
typedef struct {
    uint32_t width, height, frames;
    uint32_t cfa[4];
    float noise_alpha[7][4];
    float noise_beta[7][4];
    float white[3];
    uint32_t tile_cells;     // e.g. 256 (multiple of 16)
    uint32_t overlap_cells;  // e.g. 32  (multiple of 16)
    uint32_t use_fp16;       // 1 = production FP16 CNNs, 0 = FP32 CNNs
    uint32_t frame_check;    // 1 = enabled (default), 0 = geometric only
    uint32_t offset;         // 1 = enabled (default), 0 = zero sub-pixel offset
    uint32_t fill_levels;    // 6 (default)
    uint32_t lowpass_radius; // 1 (default)
    uint64_t maximum_bytes;  // optional budget guard (0 = default 2.5 GiB)
} gc_n7v5_config;

// Full-frame 6-DOF redescending Cauchy-IRLS affine flow model (FP32).
// flow: [frames, grid_h, grid_w, 2] float32; out_model: [frames, 3, 2] float32.
int32_t gc_n7v5_fit_robust_flow_model(const float *flow,
                                      uint32_t frames,
                                      uint32_t full_h,
                                      uint32_t full_w,
                                      uint32_t grid_h,
                                      uint32_t grid_w,
                                      int32_t source_origin_y,
                                      int32_t source_origin_x,
                                      float *out_model,
                                      gc_n7v5_error *error);

// Full tiled N7V5 inference streaming top-to-bottom 2H x 2W RGBAf (A = 1.0)
// into output_fd (caller owns descriptor). Never allocates full-frame 2x RGB in RAM.
// raw/kinds/flow/reliability are borrowed id<MTLBuffer> objects matching Stage 1 layouts.
int32_t gc_n7v5_run_tiled(const gc_n7v5_config *config,
                          void *device,
                          void *n7v5_library,
                          gc_n7v5_graph *graph,
                          void *raw_buffer,
                          void *kinds_buffer,
                          void *flow_buffer,
                          void *reliability_buffer,
                          int output_fd,
                          const gc_n7v5_callbacks *callbacks,
                          uint64_t *out_peak_bytes,
                          gc_n7v5_error *error);

// Optional stage outputs for single-window validation and parity tests.
// Any non-NULL pointer receives the exact stage tensor (C row-major layout).
typedef struct {
    float *flow_model;       // [F, 3, 2]
    float *frame_inputs;     // [(F-1), 17, fh, fw] (converted to float32)
    float *confidence;       // [F, 3, ph, pw] (query region)
    float *offset;           // [F, 2, ph, pw] (query region)
    float *W;                // [3, 2*qh, 2*qw]
    float *S;                // [3, 2*qh, 2*qw]
    float *MX;               // [3, 2*qh, 2*qw]
    float *MY;               // [3, 2*qh, 2*qw]
    float *C;                // [3, 2*qh, 2*qw]
    float *physical;         // [3, 2*qh, 2*qw]
    float *base;             // [3, ph, pw]
    float *amplitude;        // [1, ph, pw]
    float *sigma;            // [3, ph, pw]
    float *sigma_read;       // [3]
    uint8_t *uncensored_cell;// [3, ph, pw]
    float *statistics;       // [18, 2*qh, 2*qw] (unpadded query region, float32)
    float *auxiliary;        // [24, ph, pw] (unpadded query region, float32)
    float *residual;         // [3, 2*qh, 2*qw]
    float *output;           // [3, 2*qh, 2*qw]
} gc_n7v5_stage_outputs;

// Runs a single untiled window (origin=(0,0), size=(H,W)) through the exact
// production kernels + MPSGraph and populates any non-NULL fields in `stages`.
int32_t gc_n7v5_run_window(const gc_n7v5_config *config,
                           void *device,
                           void *n7v5_library,
                           gc_n7v5_graph *graph,
                           void *raw_buffer,
                           void *kinds_buffer,
                           void *flow_buffer,
                           void *reliability_buffer,
                           gc_n7v5_stage_outputs *stages,
                           gc_n7v5_error *error);

// Standalone Metal kernel entry points for behavioral unit tests (unfold, fill, apply_residual).
int32_t gc_n7v5_test_unfold(void *device,
                            void *n7v5_library,
                            uint32_t width,
                            uint32_t height,
                            uint32_t frames,
                            const uint32_t cfa[4],
                            const float *raw,
                            const uint8_t *kinds,
                            const float *flow,
                            const float *confidence, // optional [F-1, 3, H/2, W/2]
                            const float *offset,     // optional [F-1, 2, H/2, W/2]
                            float *out_W,
                            float *out_S,
                            float *out_MX,
                            float *out_MY,
                            float *out_C,
                            gc_n7v5_error *error);

int32_t gc_n7v5_test_fill(void *device,
                          void *n7v5_library,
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
                          gc_n7v5_error *error);

int32_t gc_n7v5_test_apply_residual(void *device,
                                    void *n7v5_library,
                                    uint32_t ph,
                                    uint32_t pw,
                                    const float *physical,       // [3, 4*ph, 4*pw]
                                    const float *residual,       // [3, 4*ph, 4*pw]
                                    const float *amplitude,      // [ph, pw]
                                    const float *sigma,          // [3, ph, pw]
                                    const float sigma_read[3],
                                    const float white[3],
                                    const uint8_t *uncensored,   // [3, ph, pw]
                                    float *out_rgb,              // [3, 4*ph, 4*pw]
                                    gc_n7v5_error *error);

#ifdef __cplusplus
}
#endif

#endif
