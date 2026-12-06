#ifndef GLASSCAM_N7V5_INTERNAL_H
#define GLASSCAM_N7V5_INTERNAL_H

#include "include/n7v5.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace n7v5 {

struct Failure {
    int32_t status;
    std::string message;
    int32_t sys_err = 0;
};

inline void check(bool ok, int32_t status, const std::string &message, int32_t sys_err = 0) {
    if (!ok) {
        throw Failure{status, message, sys_err};
    }
}

inline void record_error(gc_n7v5_error *error, int32_t status, const std::string &message, int32_t sys_err = 0) {
    if (!error) return;
    error->status = status;
    error->system_error = sys_err;
    std::snprintf(error->message, sizeof(error->message), "%s", message.c_str());
}

struct TensorEntry {
    std::string name;
    std::vector<int64_t> shape;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
};

struct MappedWeightsArchive {
    const uint8_t *mapped = nullptr;
    size_t file_size = 0;
    uint64_t payload_offset = 0;
    uint64_t payload_bytes = 0;
    std::unordered_map<std::string, TensorEntry> tensors;

    ~MappedWeightsArchive();
    MappedWeightsArchive() = default;
    MappedWeightsArchive(const MappedWeightsArchive &) = delete;
    MappedWeightsArchive &operator=(const MappedWeightsArchive &) = delete;

    const TensorEntry &requireTensor(const std::string &name) const {
        auto it = tensors.find(name);
        check(it != tensors.end(), 1, "Missing N7V5 tensor: " + name);
        return it->second;
    }
};

// Internal C++ entry points on gc_n7v5_graph for zero-copy Metal <-> MPSGraph execution.
void graph_run_frame_check(gc_n7v5_graph *graph,
                           id<MTLCommandQueue> queue,
                           uint32_t batch,
                           uint32_t fh,
                           uint32_t fw,
                           id<MTLBuffer> inputs_buf,
                           id<MTLBuffer> out_conf_buf,
                           id<MTLBuffer> out_offset_buf);

void graph_run_prior(gc_n7v5_graph *graph,
                     id<MTLCommandQueue> queue,
                     uint32_t ph_pad,
                     uint32_t pw_pad,
                     id<MTLBuffer> stats_buf,
                     id<MTLBuffer> aux_buf,
                     id<MTLBuffer> out_residual_buf);

bool graph_uses_fp16(const gc_n7v5_graph *graph);

} // namespace n7v5

struct gc_n7v5_weights {
    std::shared_ptr<n7v5::MappedWeightsArchive> archive;
};

#endif
