// Research transport for the unchanged, frozen F5 Metal implementation.
#include "f5_curvature.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <simd/simd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {
constexpr uint64_t Budget = 2ULL << 30;
using U4 = simd_uint4;
using F4 = simd_float4;
struct RawUniforms {
    U4 shape, active, cfa;
    F4 scale, kappa, readSigma, low, high, gain, blackResidual;
    U4 censorLow, censorHigh, black, tables, extras, extra2;
};
static_assert(sizeof(RawUniforms) == 256);
void require(bool value, const std::string &message) {
    if (!value) throw std::runtime_error(message);
}
double seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
template<class T> T read(std::istream &stream) {
    T value{};
    require(bool(stream.read(reinterpret_cast<char *>(&value), sizeof(value))), "Truncated binary input");
    return value;
}
void readBytes(std::istream &stream, void *out, size_t bytes) {
    require(bool(stream.read(static_cast<char *>(out), bytes)), "Truncated binary payload");
}
std::string stringField(std::istream &stream) {
    uint32_t size = read<uint32_t>(stream);
    require(size > 0 && size < 16384, "Invalid binary path length");
    std::string value(size, '\0');
    readBytes(stream, value.data(), size);
    return value;
}
NSString *text(const std::string &value) { return [NSString stringWithUTF8String:value.c_str()]; }
std::string pathAt(NSString *root, NSString *relative) {
    require([relative isKindOfClass:NSString.class], "Missing payload path");
    return (relative.isAbsolutePath ? relative : [root stringByAppendingPathComponent:relative]).fileSystemRepresentation;
}
NSDictionary *json(const std::string &path) {
    NSError *error = nil;
    NSData *data = [NSData dataWithContentsOfFile:text(path) options:0 error:&error];
    require(data != nil, "Cannot read JSON: " + path);
    id result = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
    require([result isKindOfClass:NSDictionary.class], "Invalid JSON object: " + path);
    return result;
}
class File {
public:
    int fd;
    File(const std::string &path, bool input = false)
        : fd(open(path.c_str(), input ? O_RDONLY : O_CREAT | O_EXCL | O_RDWR, 0600)) {
        require(fd >= 0, "Cannot open " + path + ": " + strerror(errno));
    }
    ~File() { if (fd >= 0) close(fd); }
    File(const File &) = delete;
    void write(const void *bytes, size_t count) {
        auto position = static_cast<const char *>(bytes);
        while (count) {
            ssize_t wrote = ::write(fd, position, count);
            if (wrote < 0 && errno == EINTR) continue;
            require(wrote > 0, "Output write failed");
            position += wrote; count -= size_t(wrote);
        }
    }
};
void saveJSON(const std::string &path, NSDictionary *value) {
    NSError *error = nil;
    NSData *data = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingPrettyPrinted | NSJSONWritingSortedKeys error:&error];
    require(data != nil, "Cannot serialize metadata");
    File file(path);
    file.write(data.bytes, data.length);
    file.write("\n", 1);
}
struct Engine {
    id<MTLDevice> device;
    id<MTLLibrary> library;
    explicit Engine(const std::string &shader) {
        device = MTLCreateSystemDefaultDevice();
        require(device != nil, "Metal device is unavailable");
        NSError *error = nil;
        if ([text(shader).pathExtension isEqualToString:@"metallib"]) {
            library = [device newLibraryWithURL:[NSURL fileURLWithPath:text(shader)] error:&error];
        } else {
            NSString *source = [NSString stringWithContentsOfFile:text(shader) encoding:NSUTF8StringEncoding error:&error];
            require(source != nil, "Cannot read frozen Metal source");
            MTLCompileOptions *options = [MTLCompileOptions new];
            options.mathMode = MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            options.languageVersion = MTLLanguageVersion3_1;
            library = [device newLibraryWithSource:source options:options error:&error];
        }
        require(library != nil, error ? error.localizedDescription.UTF8String : "Metal compilation failed");
    }
    id<MTLBuffer> buffer(size_t size) {
        require(size > 0 && size <= Budget && size <= device.maxBufferLength, "Buffer size exceeds export budget");
        id<MTLBuffer> result = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        require(result != nil, "Cannot allocate shared Metal buffer");
        return result;
    }
    id<MTLBuffer> buffer(std::istream &stream, size_t size) {
        auto result = buffer(size);
        readBytes(stream, result.contents, size);
        return result;
    }
    id<MTLBuffer> fileBuffer(const std::string &path, size_t size) {
        std::ifstream stream(path, std::ios::binary);
        require(bool(stream), "Cannot read payload " + path);
        auto result = buffer(stream, size);
        require(stream.peek() == EOF, "Payload has unexpected trailing data: " + path);
        return result;
    }
};
struct Burst {
    unsigned width = 0, height = 0;
    std::array<uint32_t, 4> cfa{};
    std::array<float, 4> registrationAlpha{}, registrationBeta{};
    std::array<std::array<float, 4>, 7> alpha{}, beta{};
    std::array<float, 7> exposure{};
    id<MTLBuffer> raw = nil, kinds = nil, flow = nil, reliability = nil;
    NSMutableDictionary *render = [NSMutableDictionary dictionary];
    NSMutableDictionary *source = [NSMutableDictionary dictionary];
};
void validate(const Burst &b) {
    require(b.width >= 32 && b.height >= 32 && b.width <= 8192 && b.height <= 8192 && !(b.width % 2) && !(b.height % 2), "Invalid Bayer dimensions");
    std::array<unsigned, 3> colors{};
    for (auto c : b.cfa) { require(c < 3, "Invalid CFA color"); ++colors[c]; }
    require(colors == std::array<unsigned, 3>{1, 2, 1}, "Invalid Bayer arrangement");
    for (unsigned frame = 0; frame < 7; ++frame) {
        require(std::isfinite(b.exposure[frame]) && b.exposure[frame] > 0, "Invalid relative exposure");
        for (unsigned phase = 0; phase < 4; ++phase) {
            require(std::isfinite(b.alpha[frame][phase]) && b.alpha[frame][phase] >= 0 &&
                    std::isfinite(b.beta[frame][phase]) && b.beta[frame][phase] > 0, "Invalid normalized per-frame noise");
        }
    }
}
NSMutableArray *array4(const std::array<float, 4> &row) {
    return [NSMutableArray arrayWithArray:@[@(row[0]), @(row[1]), @(row[2]), @(row[3])]];
}
void defaultRender(Burst &b) {
    b.render[@"native_width"] = @(b.width); b.render[@"native_height"] = @(b.height);
    b.render[@"scale"] = @2;
    if (!b.render[@"out_width"]) b.render[@"out_width"] = @(2 * b.width);
    if (!b.render[@"out_height"]) b.render[@"out_height"] = @(2 * b.height);
    if (!b.render[@"crop_x"]) b.render[@"crop_x"] = @0;
    if (!b.render[@"crop_y"]) b.render[@"crop_y"] = @0;
    if (!b.render[@"post_op_count"]) b.render[@"post_op_count"] = @0;
    if (!b.render[@"post_values"]) b.render[@"post_values"] = @[];
    if (!b.render[@"camera_to_linear_srgb"]) b.render[@"camera_to_linear_srgb"] = @[@1,@0,@0,@0,@1,@0,@0,@0,@1];
}
Burst loadSpec(Engine &e, const std::string &path) {
    std::ifstream stream(path, std::ios::binary);
    require(read<uint32_t>(stream) == 0x46355352 && read<uint32_t>(stream) == 7 && read<uint32_t>(stream) == 2,
            "Expected a seven-frame 2x F5 specification");
    Burst b;
    b.render[@"out_width"] = @(read<uint32_t>(stream)); b.render[@"out_height"] = @(read<uint32_t>(stream));
    b.render[@"crop_x"] = @(read<float>(stream)); b.render[@"crop_y"] = @(read<float>(stream));
    NSMutableArray *matrix = [NSMutableArray array];
    for (unsigned i = 0; i < 9; ++i) [matrix addObject:@(read<float>(stream))];
    b.render[@"camera_to_linear_srgb"] = matrix;
    for (auto &v : b.cfa) v = read<uint32_t>(stream);
    for (auto &v : b.registrationAlpha) v = read<float>(stream);
    for (auto &v : b.registrationBeta) v = read<float>(stream);
    unsigned ops = read<uint32_t>(stream), count = read<uint32_t>(stream);
    require(ops <= 128 && count < (1 << 24), "Invalid Stage3 operations");
    NSMutableArray *post = [NSMutableArray arrayWithCapacity:count];
    for (unsigned i = 0; i < count; ++i) [post addObject:@(read<float>(stream))];
    b.render[@"post_op_count"] = @(ops); b.render[@"post_values"] = post;
    gc_f5_curve_error error{};
    std::unique_ptr<gc_f5_curve_raw, decltype(&gc_f5_curve_raw_destroy)> decoder(nullptr, gc_f5_curve_raw_destroy);
    NSMutableArray *frames = [NSMutableArray array];
    for (unsigned frame = 0; frame < 7; ++frame) @autoreleasepool {
        std::string filename = stringField(stream);
        RawUniforms u = read<RawUniforms>(stream);
        require(u.shape.z % 2 == 0, "RAW stride is not UInt16 aligned");
        u.shape.z /= 2;
        unsigned tableCount = read<uint32_t>(stream);
        require(tableCount < (1 << 24) && u.scale.x > 0 && u.scale.y > 0 && u.extra2.w > 0, "Invalid RAW tables");
        auto table = e.buffer(std::max<size_t>(16, size_t(tableCount) * 4));
        std::memset(table.contents, 0, table.length);
        if (tableCount) readBytes(stream, table.contents, size_t(tableCount) * 4);
        if (frame == 0) {
            b.width = u.active.z; b.height = u.active.w;
            gc_f5_curve_raw_config config{b.width, b.height, 7, Budget};
            decoder.reset(gc_f5_curve_raw_create(&config, (__bridge void *)e.device, (__bridge void *)e.library, &error));
            require(decoder != nullptr, error.message);
        }
        require(u.active.z == b.width && u.active.w == b.height, "Inconsistent frame geometry");
        b.exposure[frame] = u.scale.x;
        double step = 1.0 / (double(u.scale.y) * u.extra2.w);
        for (unsigned phase = 0; phase < 4; ++phase) {
            unsigned site = u.cfa[phase];
            require(site < 4, "Invalid canonical RAW phase");
            double response = double(u.scale.x) * u.gain[site];
            require(response > 0, "Invalid normalized RAW response");
            b.alpha[frame][phase] = float(u.kappa[site] / response);
            b.beta[frame][phase] = float((double(u.readSigma[site]) * u.readSigma[site] + step * step / 12) / (response * response));
        }
        auto pixels = e.fileBuffer(filename, size_t(u.shape.y) * u.shape.z * 2);
        require(gc_f5_curve_raw_decode(decoder.get(), frame, (__bridge void *)pixels, (__bridge void *)table, &u, sizeof(u), &error) == 0, error.message);
        [frames addObject:@{@"raw_path":text(filename), @"relative_exposure":@(u.scale.x),
                           @"stage2_spatial_gain_count":@(u.tables.w), @"linearization_entries":@(u.tables.z)}];
    }
    require(stream.peek() == EOF, "Trailing F5 specification bytes");
    require(gc_f5_curve_raw_repair(decoder.get(), &error) == 0, error.message);
    b.raw = (__bridge id<MTLBuffer>)gc_f5_curve_raw_values(decoder.get());
    b.kinds = (__bridge id<MTLBuffer>)gc_f5_curve_raw_kinds(decoder.get());
    b.source[@"kind"] = @"f5-integer-spec"; b.source[@"frames"] = frames;
    b.source[@"noise_approximation"] = @"Scalar CFA noise includes nominal ADC variance and fixed phase response; nonlinear code spacing and spatial Stage2 gain noise are not spatially propagated.";
    defaultRender(b); validate(b);
    return b;
}
Burst loadJSON(Engine &e, const std::string &path, bool provided) {
    NSDictionary *h = json(path);
    require([h[@"frames"] unsignedIntValue] == 7, "Expected seven normalized RAW frames");
    Burst b; b.width = [h[@"width"] unsignedIntValue]; b.height = [h[@"height"] unsignedIntValue];
    require([h[@"cfa"] count] == 4, "Missing CFA");
    for (unsigned p = 0; p < 4; ++p) b.cfa[p] = [h[@"cfa"][p] unsignedIntValue];
    NSArray *alpha = h[@"noise_alpha"], *beta = h[@"noise_beta"];
    if (alpha || beta) require(alpha.count == 7 && beta.count == 7, "Per-frame noise requires seven rows");
    else require([h[@"alpha"] count] == 4 && [h[@"beta"] count] == 4, "Missing normalized noise model");
    NSArray *exposures = h[@"exposure_ratios"];
    if (exposures) require(exposures.count == 7, "Relative exposure requires seven values");
    for (unsigned f = 0; f < 7; ++f) {
        NSArray *a = alpha ? alpha[f] : h[@"alpha"], *v = beta ? beta[f] : h[@"beta"];
        require(a.count == 4 && v.count == 4, "Noise rows require four physical phases");
        b.exposure[f] = exposures ? [exposures[f] floatValue] : 1;
        for (unsigned p = 0; p < 4; ++p) { b.alpha[f][p] = [a[p] floatValue]; b.beta[f][p] = [v[p] floatValue]; }
    }
    b.registrationAlpha = b.alpha[0]; b.registrationBeta = b.beta[0];
    if (h[@"render"]) [b.render addEntriesFromDictionary:h[@"render"]];
    defaultRender(b); validate(b);
    NSString *root = text(path).stringByDeletingLastPathComponent;
    auto payload = [&](NSString *name, size_t size) {
        NSDictionary *row = h[@"payloads"][name];
        if ([name isEqualToString:@"kinds"] && !row && h[@"kinds"]) return e.fileBuffer(pathAt(root, h[@"kinds"]), size);
        require([row[@"bytes"] unsignedLongLongValue] == size, "Payload byte count mismatch");
        return e.fileBuffer(pathAt(root, row[@"path"]), size);
    };
    b.raw = payload(@"raw", size_t(7) * b.width * b.height * 4);
    b.kinds = payload(@"kinds", size_t(7) * b.width * b.height);
    if (provided) {
        b.flow = payload(@"flow", size_t(7) * ((b.width+15)/16) * ((b.height+15)/16) * 8);
        b.reliability = payload(@"reliability", size_t(7) * (b.width/2) * (b.height/2) * 4);
    }
    b.source[@"kind"] = @"normalized-bayer-json";
    b.source[@"normalization"] = @"Caller provides black-corrected, exposure/Stage2-normalized signed Bayer values and already-normalized noise; no decoder or extra quantization term is applied.";
    return b;
}
void registerBurst(Engine &e, Burst &b) {
    gc_f5_curve_registration_config config{};
    config.width = b.width; config.height = b.height; config.frames = 7; config.maximum_bytes = Budget;
    std::copy(b.cfa.begin(), b.cfa.end(), config.cfa);
    std::copy(b.registrationAlpha.begin(), b.registrationAlpha.end(), config.alpha);
    std::copy(b.registrationBeta.begin(), b.registrationBeta.end(), config.beta);
    gc_f5_curve_error error{};
    std::unique_ptr<gc_f5_curve_registration, decltype(&gc_f5_curve_registration_destroy)> context(
        gc_f5_curve_registration_create(&config, (__bridge void *)e.device, (__bridge void *)e.library,
                                       (__bridge void *)b.raw, (__bridge void *)b.kinds, &error), gc_f5_curve_registration_destroy);
    require(context != nullptr, error.message);
    require(gc_f5_curve_registration_run(context.get(), nullptr, &error) == 0, error.message);
    b.flow = (__bridge id<MTLBuffer>)gc_f5_curve_registration_flow(context.get());
    b.reliability = (__bridge id<MTLBuffer>)gc_f5_curve_registration_reliability(context.get());
}
void reconstruct(Engine &e, const Burst &b, int fd) {
    gc_f5_curve_source_config config{b.width, b.height, 7, 16, (b.width+15)/16, (b.height+15)/16, {}, {}, {}, Budget};
    std::copy(b.cfa.begin(), b.cfa.end(), config.cfa);
    std::copy(b.registrationAlpha.begin(), b.registrationAlpha.end(), config.alpha);
    std::copy(b.registrationBeta.begin(), b.registrationBeta.end(), config.beta);
    gc_f5_curve_error error{};
    std::unique_ptr<gc_f5_curve_source, decltype(&gc_f5_curve_source_destroy)> source(
        gc_f5_curve_source_create(&config, (__bridge void *)e.device, (__bridge void *)e.library,
                                 (__bridge void *)b.raw, (__bridge void *)b.flow, (__bridge void *)b.reliability, &error), gc_f5_curve_source_destroy);
    require(source != nullptr, error.message);
    gc_f5_curve_config cfg{b.width,b.height,2,std::min(128u,b.width/16+1),28,2,Budget,1};
    std::unique_ptr<gc_f5_curvature, decltype(&gc_f5_curvature_destroy)> curve(
        gc_f5_curvature_create(&cfg, (__bridge void *)e.device, (__bridge void *)e.library, &error), gc_f5_curvature_destroy);
    require(curve != nullptr, error.message);
    struct Context { gc_f5_curve_source *source; gc_f5_curve_error error{}; } context{source.get()};
    gc_f5_curve_callbacks callbacks{&context, [](void *opaque,const gc_f5_curve_origin *origins,uint32_t count,gc_f5_curve_input *input) -> int32_t {
        auto &c = *static_cast<Context *>(opaque);
        return gc_f5_curve_source_prepare(c.source,origins,count,input,&c.error);
    },nullptr,nullptr};
    require(gc_f5_curvature_raster(curve.get(),fd,&callbacks,&error) == 0,
            context.error.status ? context.error.message : error.message);
}
NSDictionary *payload(const std::string &name, NSString *dtype, NSArray *shape, uint64_t bytes) {
    return @{@"path":text(name),@"dtype":dtype,@"shape":shape,@"bytes":@(bytes),@"order":@"C"};
}
void exportBurst(Engine &e,const std::string &input,const std::string &output,bool provided,bool noBase) {
    double start = seconds();
    Burst b = [text(input).pathExtension isEqualToString:@"json"] ? loadJSON(e,input,provided) : loadSpec(e,input);
    double decoded = seconds();
    require(!provided || b.flow != nil, "Provided alignment is available only for normalized JSON input");
    if (!provided) registerBurst(e,b);
    double registered = seconds();
    require(mkdir(output.c_str(),0700) == 0, "Export needs a nonexistent output directory");
    NSMutableDictionary *arrays = [NSMutableDictionary dictionary];
    auto save = [&](const std::string &key,const std::string &name,id<MTLBuffer> buffer,NSString *dtype,NSArray *shape,size_t bytes) {
        require(buffer != nil && buffer.length >= bytes, "Incomplete native output buffer");
        File file(output+"/"+name); file.write(buffer.contents,bytes);
        arrays[text(key)] = payload(name,dtype,shape,bytes);
    };
    save("raw","raw.f32",b.raw,@"<f4",@[@7,@(b.height),@(b.width)],size_t(7)*b.width*b.height*4);
    save("kinds","kinds.u8",b.kinds,@"|u1",@[@7,@(b.height),@(b.width)],size_t(7)*b.width*b.height);
    save("flow","flow.f32",b.flow,@"<f4",@[@7,@((b.height+15)/16),@((b.width+15)/16),@2],size_t(7)*((b.width+15)/16)*((b.height+15)/16)*8);
    save("reliability","reliability.f32",b.reliability,@"<f4",@[@7,@(b.height/2),@(b.width/2)],size_t(7)*b.width*b.height);
    double written = seconds();
    if (!noBase) {
        File file(output+"/base-camera.f32");
        reconstruct(e,b,file.fd);
        arrays[@"base"] = payload("base-camera.f32",@"<f4",@[@(b.height*2),@(b.width*2),@4],uint64_t(b.width)*b.height*64);
    }
    double reconstructed = seconds();
    NSMutableArray *alpha = [NSMutableArray array],*beta = [NSMutableArray array],*exposure = [NSMutableArray array];
    for (unsigned f=0;f<7;++f) { [alpha addObject:array4(b.alpha[f])];[beta addObject:array4(b.beta[f])];[exposure addObject:@(b.exposure[f])]; }
    struct rusage usage{}; getrusage(RUSAGE_SELF,&usage);
    b.source[@"input_path"] = text(input);
    NSDictionary *metadata = @{
        @"schema":@"glasscam-route-b-evidence-v1",@"width":@(b.width),@"height":@(b.height),@"frames":@7,
        @"cfa":@[@(b.cfa[0]),@(b.cfa[1]),@(b.cfa[2]),@(b.cfa[3])],@"reference_frame":@0,
        @"arrays":arrays,@"noise_alpha":alpha,@"noise_beta":beta,@"exposure_ratios":exposure,
        @"noise_domain":@"physical-CFA-order; normalized camera variance = alpha*max(mean,0)+beta; beta includes quantization",
        @"raw_domain":@"signed camera linear, exposure and Stage2 normalized, before white balance and Stage3",
        @"base_domain":@"2x signed camera RGB with opaque alpha, before white balance and Stage3",
        @"kind_meanings":@{@"0":@"uncensored interval",@"1":@"upper censored",@"2":@"lower censored",@"3+":@"invalid or repaired invalid"},
        @"flow_convention":@"reference-to-source dx,dy in native pixels; query source=p+flow; grid node i at native 16*i+7.5; bilinear lookup (p+0.5)/16-0.5 with clamped borders",
        @"reliability_convention":@"frame-major float32 for 2x2 CFA cells centred at native 2*i+0.5; frozen gather indexes floor(p/2) for integer p",
        @"coordinate_convention":@"native RAW centres are integer; 2x output index j corresponds to native j/2-0.25; x right and y down",
        @"registration":@{@"actual_native":@(!provided),@"alpha":array4(b.registrationAlpha),@"beta":array4(b.registrationBeta),
                            @"noise_policy":@"Frozen F5 ABI uses one four-phase noise model for registration and curvature; per-frame models are exported separately for Route B."},
        @"render":b.render,@"source":b.source,@"device":e.device.name,
        @"timing_seconds":@{@"decode":@(decoded-start),@"registration":@(registered-decoded),@"evidence_io":@(written-registered),@"base_and_io":@(reconstructed-written),@"total":@(reconstructed-start)},
        @"maximum_rss_bytes":@(usage.ru_maxrss),@"metal_live_bytes_at_end":@(e.device.currentAllocatedSize)
    };
    saveJSON(output+"/metadata.json",metadata);
    std::cout << "EXPORTED " << b.width << " " << b.height << " " << (reconstructed-start) << " seconds\n";
}
void render(Engine &e,const std::string &metadataPath,const std::string &input,const std::string &linear,const std::string &camera) {
    NSDictionary *r = json(metadataPath)[@"render"];
    require(r != nil, "Missing render metadata");
    gc_f5_curve_output_config config{};
    config.width = [r[@"native_width"] unsignedIntValue];config.height = [r[@"native_height"] unsignedIntValue];
    config.scale = [r[@"scale"] unsignedIntValue];config.output_width = [r[@"out_width"] unsignedIntValue];config.output_height = [r[@"out_height"] unsignedIntValue];
    config.operations = [r[@"post_op_count"] unsignedIntValue];config.crop_x = [r[@"crop_x"] floatValue];config.crop_y = [r[@"crop_y"] floatValue];config.maximum_bytes = Budget;
    NSArray *matrix = r[@"camera_to_linear_srgb"],*values = r[@"post_values"];
    require(matrix.count == 9 && config.scale == 2, "Invalid common output contract");
    for (unsigned i=0;i<9;++i) { config.camera_to_linear[i] = [matrix[i] floatValue]; require(std::isfinite(config.camera_to_linear[i]),"Nonfinite color matrix"); }
    auto operations = e.buffer(std::max<size_t>(128,values.count*4));
    std::memset(operations.contents,0,operations.length);
    for (NSUInteger i=0;i<values.count;++i) static_cast<float *>(operations.contents)[i] = [values[i] floatValue];
    gc_f5_curve_error error{};
    std::unique_ptr<gc_f5_curve_output,decltype(&gc_f5_curve_output_destroy)> context(
        gc_f5_curve_output_create(&config,(__bridge void*)e.device,(__bridge void*)e.library,(__bridge void*)operations,&error),gc_f5_curve_output_destroy);
    require(context != nullptr,error.message);
    File source(input,true),out(linear);
    std::unique_ptr<File> cameraOut(camera.empty() ? nullptr : new File(camera));
    require(gc_f5_curve_output_write(context.get(),source.fd,cameraOut ? cameraOut->fd : -1,out.fd,nullptr,&error) == 0,error.message);
    std::cout << "RENDERED " << config.output_width << " " << config.output_height << "\n";
}
} // namespace
int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            require(argc>=2,"usage: route-b-native export INPUT SHADER NEW_DIRECTORY [--provided-alignment] [--with-base|--no-base]\n       route-b-native render METADATA SHADER CAMERA_INPUT LINEAR_OUTPUT [CAMERA_OUTPUT]");
            std::string command=argv[1];
            if(command=="export") {
                require(argc>=5 && argc<=7,"Invalid export arguments");
                bool provided=false,noBase=true;
                for(int i=5;i<argc;++i) {std::string flag=argv[i];require(flag=="--provided-alignment"||flag=="--no-base"||flag=="--with-base","Unknown export option");provided|=flag=="--provided-alignment";if(flag=="--with-base")noBase=false;if(flag=="--no-base")noBase=true;}
                Engine engine(argv[3]);exportBurst(engine,argv[2],argv[4],provided,noBase);
            } else if(command=="render") {
                require(argc==6 || argc==7,"Invalid render arguments");
                Engine engine(argv[3]);render(engine,argv[2],argv[4],argv[5],argc==7?argv[6]:"");
            } else throw std::runtime_error("Unknown native command");
            return 0;
        } catch(const std::exception &error) { std::cerr << "route-b-native: " << error.what() << "\n"; return 1; }
    }
}
