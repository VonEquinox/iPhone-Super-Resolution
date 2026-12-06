#include "include/n7v5.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <unistd.h>

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 7) {
            fprintf(stderr, "Usage: n7v5-metal EVIDENCE WEIGHTS SHADER OUTPUT_RGBA TILE_CELLS OVERLAP_CELLS\n");
            return 2;
        }
        try {
            NSString *root = @(argv[1]);
            NSError *error = nil;
            NSData *header = [NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:@"metadata.json"]];
            if (!header) throw std::runtime_error("Missing metadata.json");
            NSDictionary *meta = [NSJSONSerialization JSONObjectWithData:header options:0 error:&error];
            if (![meta[@"schema"] isEqual:@"glasscam-route-b-evidence-v1"])
                throw std::runtime_error("Unsupported evidence schema");
            gc_n7v5_config config{};
            config.width = [meta[@"width"] unsignedIntValue];
            config.height = [meta[@"height"] unsignedIntValue];
            config.frames = [meta[@"frames"] unsignedIntValue];
            config.tile_cells = unsigned(strtoul(argv[5], nullptr, 10));
            config.overlap_cells = unsigned(strtoul(argv[6], nullptr, 10));
            config.use_fp16 = config.frame_check = config.offset = config.lowpass_radius = 1;
            config.fill_levels = 6;
            config.white[0] = config.white[1] = config.white[2] = 1;
            if (config.frames != 7 || !config.width || !config.height || config.width > 8192 || config.height > 8192
                || config.width % 2 || config.height % 2 || [meta[@"cfa"] count] != 4)
                throw std::runtime_error("Expected seven Bayer frames with even dimensions up to 8192");
            for (unsigned f = 0; f < 7; ++f) {
                NSArray *alpha = meta[@"noise_alpha"][f];
                NSArray *beta = meta[@"noise_beta"][f];
                if (alpha.count != 4 || beta.count != 4) throw std::runtime_error("Missing four-phase noise profile");
                for (unsigned phase = 0; phase < 4; ++phase) {
                    config.cfa[phase] = [meta[@"cfa"][phase] unsignedIntValue];
                    config.noise_alpha[f][phase] = [alpha[phase] floatValue];
                    config.noise_beta[f][phase] = [beta[phase] floatValue];
                }
            }
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (!device) throw std::runtime_error("No Metal device");
            const size_t sites = size_t(config.width) * config.height * 7;
            auto load = [&](NSString *name, size_t count) {
                @autoreleasepool {
                    NSString *path = meta[@"arrays"][name][@"path"];
                    if (!path || ![path isEqualToString:path.lastPathComponent])
                        throw std::runtime_error("Invalid evidence payload path");
                    NSData *data = [NSData dataWithContentsOfFile:[root stringByAppendingPathComponent:path]
                                                         options:NSDataReadingMappedIfSafe error:nil];
                    if (data.length != count) throw std::runtime_error("Wrong evidence payload size");
                    id<MTLBuffer> buffer = [device newBufferWithBytes:data.bytes length:count options:MTLResourceStorageModeShared];
                    if (!buffer) throw std::runtime_error("Metal evidence allocation failed");
                    return buffer;
                }
            };
            id<MTLBuffer> raw = load(@"raw", sites*4);
            id<MTLBuffer> kinds = load(@"kinds", sites);
            id<MTLBuffer> flow = load(@"flow", size_t(7)*((config.height+15)/16)*((config.width+15)/16)*8);
            id<MTLBuffer> reliability = load(@"reliability", sites);
            NSString *source = [NSString stringWithContentsOfFile:@(argv[3]) encoding:NSUTF8StringEncoding error:&error];
            if (!source) throw std::runtime_error(error.localizedDescription.UTF8String);
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            id<MTLLibrary> lib = [device newLibraryWithSource:source options:options error:&error];
            if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
            gc_n7v5_error status{};
            std::unique_ptr<gc_n7v5_weights, decltype(&gc_n7v5_weights_destroy)> weights(
                gc_n7v5_weights_load(argv[2], &status), gc_n7v5_weights_destroy);
            if (!weights) throw std::runtime_error(status.message);
            std::unique_ptr<gc_n7v5_graph, decltype(&gc_n7v5_graph_destroy)> graph(
                gc_n7v5_graph_create((__bridge void *)device, weights.get(), 1, &status), gc_n7v5_graph_destroy);
            if (!graph) throw std::runtime_error(status.message);
            int fd = open(argv[4], O_WRONLY|O_CREAT|O_EXCL, 0644);
            if (fd < 0) throw std::runtime_error("Cannot create new output file");
            uint64_t peak = 0;
            int result = gc_n7v5_run_tiled(&config, (__bridge void *)device, (__bridge void *)lib, graph.get(),
                (__bridge void *)raw, (__bridge void *)kinds, (__bridge void *)flow, (__bridge void *)reliability,
                fd, nullptr, &peak, &status);
            int close_status = close(fd);
            if (result || close_status) {
                unlink(argv[4]);
                throw std::runtime_error(result ? status.message : "Could not close output");
            }
            printf("%u x %u RGBA Float32. Native working buffer peak %llu bytes.\n",
                2*config.width, 2*config.height, static_cast<unsigned long long>(peak));
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
