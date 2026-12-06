#include "n7v5_internal.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <cmath>
#include <cstring>
#include <list>
#include <mutex>

namespace n7v5 {

namespace {

constexpr double kDecoderUpScale = 0.85;
constexpr double kDecoderSkipScale = 0.5267826876426369; // sqrt(1 - 0.85^2)
constexpr double kInvLn8 = 1.0 / 2.0794415416798357;     // 1 / ln(8)
constexpr size_t kMaxCachedPriorGraphs = 1;
constexpr size_t kMaxCachedFrameCheckGraphs = 1;

NSArray<NSNumber *> *makeShape(const std::vector<int64_t> &dims) {
    NSMutableArray<NSNumber *> *arr = [NSMutableArray arrayWithCapacity:dims.size()];
    for (int64_t d : dims) {
        [arr addObject:@(d)];
    }
    return arr;
}

MPSGraphTensor *weightConstant(MPSGraph *graph,
                               const std::shared_ptr<MappedWeightsArchive> &archive,
                               const std::string &name,
                               bool useFP16,
                               NSArray<NSNumber *> *overrideShape = nil) {
    const TensorEntry &entry = archive->requireTensor(name);
    NSArray<NSNumber *> *shape = overrideShape ? overrideShape : makeShape(entry.shape);
    const uint8_t *ptr = archive->mapped + entry.offset;

    if (useFP16) {
        // Retain archive in deallocator so zero-copy NSData stays valid for MPSGraph's full lifetime.
        auto retained = archive;
        NSData *data = [[NSData alloc] initWithBytesNoCopy:const_cast<uint8_t *>(ptr)
                                                    length:static_cast<NSUInteger>(entry.nbytes)
                                               deallocator:^(__unused void *bytes, __unused NSUInteger length) {
                                                   (void)retained;
                                               }];
        return [graph constantWithData:data shape:shape dataType:MPSDataTypeFloat16];
    }

    size_t count = static_cast<size_t>(entry.nbytes / 2ULL);
    NSMutableData *f32Data = [NSMutableData dataWithLength:count * sizeof(float)];
    float *dst = static_cast<float *>(f32Data.mutableBytes);
    const __fp16 *src = reinterpret_cast<const __fp16 *>(ptr);
    for (size_t i = 0; i < count; ++i) {
        dst[i] = static_cast<float>(src[i]);
    }
    return [graph constantWithData:f32Data shape:shape dataType:MPSDataTypeFloat32];
}

MPSGraphTensor *silu(MPSGraph *graph, MPSGraphTensor *x) {
    MPSGraphTensor *sig = [graph sigmoidWithTensor:x name:nil];
    return [graph multiplicationWithPrimaryTensor:x secondaryTensor:sig name:nil];
}

MPSGraphTensor *replicatePad1(MPSGraph *graph, MPSGraphTensor *x) {
    return [graph padTensor:x
            withPaddingMode:MPSGraphPaddingModeClampToEdge
                leftPadding:@[@0, @0, @1, @1]
               rightPadding:@[@0, @0, @1, @1]
              constantValue:0.0
                       name:nil];
}

MPSGraphTensor *conv2d(MPSGraph *graph,
                       const std::shared_ptr<MappedWeightsArchive> &archive,
                       MPSGraphTensor *x,
                       const std::string &prefix,
                       bool useFP16,
                       NSUInteger pad,
                       NSUInteger stride = 1) {
    const TensorEntry &bEntry = archive->requireTensor(prefix + ".bias");
    int64_t outC = bEntry.shape[0];
    MPSGraphTensor *w = weightConstant(graph, archive, prefix + ".weight", useFP16);
    MPSGraphTensor *b = weightConstant(graph, archive, prefix + ".bias", useFP16, @[@1, @(outC), @1, @1]);

    MPSGraphConvolution2DOpDescriptor *desc =
        [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:stride
                                                         strideInY:stride
                                                   dilationRateInX:1
                                                   dilationRateInY:1
                                                            groups:1
                                                       paddingLeft:pad
                                                      paddingRight:pad
                                                        paddingTop:pad
                                                     paddingBottom:pad
                                                      paddingStyle:MPSGraphPaddingStyleExplicit
                                                        dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                     weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
    MPSGraphTensor *y = [graph convolution2DWithSourceTensor:x weightsTensor:w descriptor:desc name:nil];
    return [graph additionWithPrimaryTensor:y secondaryTensor:b name:nil];
}

MPSGraphTensor *resBlock(MPSGraph *graph,
                         const std::shared_ptr<MappedWeightsArchive> &archive,
                         MPSGraphTensor *x,
                         const std::string &prefix,
                         bool useFP16) {
    MPSGraphTensor *h = silu(graph, x);
    h = conv2d(graph, archive, h, prefix + ".first", useFP16, 1, 1);
    h = silu(graph, h);
    h = conv2d(graph, archive, h, prefix + ".second", useFP16, 1, 1);
    MPSGraphTensor *scale = weightConstant(graph, archive, prefix + ".scale", useFP16);
    MPSGraphTensor *scaled = [graph multiplicationWithPrimaryTensor:scale secondaryTensor:h name:nil];
    return [graph additionWithPrimaryTensor:x secondaryTensor:scaled name:nil];
}

MPSGraphTensor *avgPool2d(MPSGraph *graph, MPSGraphTensor *x, NSUInteger k) {
    MPSGraphPooling2DOpDescriptor *desc =
        [MPSGraphPooling2DOpDescriptor descriptorWithKernelWidth:k
                                                    kernelHeight:k
                                                       strideInX:k
                                                       strideInY:k
                                                 dilationRateInX:1
                                                 dilationRateInY:1
                                                     paddingLeft:0
                                                    paddingRight:0
                                                      paddingTop:0
                                                   paddingBottom:0
                                                    paddingStyle:MPSGraphPaddingStyleExplicit
                                                      dataLayout:MPSGraphTensorNamedDataLayoutNCHW];
    return [graph avgPooling2DWithSourceTensor:x descriptor:desc name:nil];
}

MPSGraphTensor *pixelShuffle(MPSGraph *graph, MPSGraphTensor *x, NSUInteger r) {
    return [graph depthToSpace2DTensor:x
                             widthAxis:3
                            heightAxis:2
                             depthAxis:1
                             blockSize:r
                  usePixelShuffleOrder:YES
                                  name:nil];
}

MPSGraphTensor *pixelUnshuffle(MPSGraph *graph, MPSGraphTensor *x, NSUInteger r) {
    return [graph spaceToDepth2DTensor:x
                             widthAxis:3
                            heightAxis:2
                             depthAxis:1
                             blockSize:r
                  usePixelShuffleOrder:YES
                                  name:nil];
}

MPSGraphTensor *opponentToRGB(MPSGraph *graph, MPSGraphTensor *opp) {
    MPSGraphTensor *dg  = [graph sliceTensor:opp dimension:1 start:0 length:1 name:nil];
    MPSGraphTensor *drg = [graph sliceTensor:opp dimension:1 start:1 length:1 name:nil];
    MPSGraphTensor *dbg = [graph sliceTensor:opp dimension:1 start:2 length:1 name:nil];
    MPSGraphTensor *dr = [graph additionWithPrimaryTensor:dg secondaryTensor:drg name:nil];
    MPSGraphTensor *db = [graph additionWithPrimaryTensor:dg secondaryTensor:dbg name:nil];
    return [graph concatTensors:@[dr, dg, db] dimension:1 name:nil];
}

MPSGraphTensor *safeTanh(MPSGraph *graph, MPSGraphTensor *x, double limit, MPSDataType dtype) {
    MPSGraphTensor *lo = [graph constantWithScalar:-limit dataType:dtype];
    MPSGraphTensor *hi = [graph constantWithScalar:limit dataType:dtype];
    MPSGraphTensor *clamped = [graph clampWithTensor:x minValueTensor:lo maxValueTensor:hi name:nil];
    return [graph tanhWithTensor:clamped name:nil];
}

struct FrameCheckKey {
    uint32_t batch, fh, fw;
    bool operator==(const FrameCheckKey &o) const {
        return batch == o.batch && fh == o.fh && fw == o.fw;
    }
};

struct FrameCheckCompiled {
    FrameCheckKey key;
    MPSGraphExecutable *executable = nil;
};

struct PriorKey {
    uint32_t ph_pad, pw_pad;
    bool operator==(const PriorKey &o) const {
        return ph_pad == o.ph_pad && pw_pad == o.pw_pad;
    }
};

struct PriorCompiled {
    PriorKey key;
    MPSGraphExecutable *executable = nil;
    bool statsFirst = true;
};

} // namespace

} // namespace n7v5

struct gc_n7v5_graph {
    id<MTLDevice> device = nil;
    MPSGraphDevice *graphDevice = nil;
    std::shared_ptr<n7v5::MappedWeightsArchive> archive;
    bool useFP16 = true;

    std::mutex mutex;
    std::list<n7v5::FrameCheckCompiled> frameCheckLRU;
    std::list<n7v5::PriorCompiled> priorLRU;

    n7v5::FrameCheckCompiled compileFrameCheck(const n7v5::FrameCheckKey &key) {
        using namespace n7v5;
        @autoreleasepool {
            MPSDataType dtype = useFP16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            MPSGraph *graph = [[MPSGraph alloc] init];
            NSArray<NSNumber *> *inShape = @[@(key.batch), @17, @(key.fh), @(key.fw)];
            MPSGraphTensor *x = [graph placeholderWithShape:inShape dataType:dtype name:@"fc_in"];

            MPSGraphTensor *h = conv2d(graph, archive, x, "frame_check.body.0", useFP16, 1, 1);
            h = silu(graph, h);
            h = conv2d(graph, archive, h, "frame_check.body.2", useFP16, 1, 1);
            h = silu(graph, h);
            h = conv2d(graph, archive, h, "frame_check.body.4", useFP16, 1, 1);
            h = silu(graph, h);
            MPSGraphTensor *y = conv2d(graph, archive, h, "frame_check.head", useFP16, 0, 1);
            if (useFP16) {
                y = [graph castTensor:y toType:MPSDataTypeFloat32 name:nil];
            }

            MPSGraphTensor *y0 = [graph sliceTensor:y dimension:1 start:0 length:1 name:nil];
            MPSGraphTensor *conf1 = [graph sigmoidWithTensor:y0 name:nil];
            MPSGraphTensor *conf3 = [graph broadcastTensor:conf1
                                                   toShape:@[@(key.batch), @3, @(key.fh), @(key.fw)]
                                                      name:@"fc_conf"];

            MPSGraphTensor *y12 = [graph sliceTensor:y dimension:1 start:1 length:2 name:nil];
            // Clamp to [-15, 15] before tanh (Apple Metal tanh(45)==NaN; tanh(15)==1.0 in FP32).
            MPSGraphTensor *t12 = safeTanh(graph, y12, 15.0, MPSDataTypeFloat32);
            MPSGraphTensor *halfConst = [graph constantWithScalar:0.5 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *offset = [graph multiplicationWithPrimaryTensor:halfConst secondaryTensor:t12 name:@"fc_off"];

            MPSGraphShapedType *inType = [[MPSGraphShapedType alloc] initWithShape:inShape dataType:dtype];
            MPSGraphExecutable *exec = [graph compileWithDevice:graphDevice
                                                          feeds:@{x: inType}
                                                  targetTensors:@[conf3, offset]
                                               targetOperations:nil
                                          compilationDescriptor:nil];
            check(exec != nil, 2, "Failed to compile N7V5 FrameCheck MPSGraphExecutable.");
            return FrameCheckCompiled{key, exec};
        }
    }

    n7v5::PriorCompiled compilePrior(const n7v5::PriorKey &key) {
        using namespace n7v5;
        @autoreleasepool {
            MPSDataType dtype = useFP16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
            MPSGraph *graph = [[MPSGraph alloc] init];
            uint32_t h = key.ph_pad, w = key.pw_pad;
            NSArray<NSNumber *> *statsShape = @[@1, @18, @(4u * h), @(4u * w)];
            NSArray<NSNumber *> *auxShape   = @[@1, @24, @(h), @(w)];

            MPSGraphTensor *statistics = [graph placeholderWithShape:statsShape dataType:dtype name:@"statistics"];
            MPSGraphTensor *auxiliary  = [graph placeholderWithShape:auxShape   dataType:dtype name:@"auxiliary"];

            // cond = auxiliary[:, 12:16]
            MPSGraphTensor *cond = [graph sliceTensor:auxiliary dimension:1 start:12 length:4 name:nil];

            // sup_norm = log1p(clamp_min(auxiliary[:, 8:11], 0)) / ln(8)
            MPSGraphTensor *supRaw = [graph sliceTensor:auxiliary dimension:1 start:8 length:3 name:nil];
            MPSGraphTensor *supF32 = useFP16 ? [graph castTensor:supRaw toType:MPSDataTypeFloat32 name:nil] : supRaw;
            MPSGraphTensor *zeroF32 = [graph constantWithScalar:0.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *oneF32  = [graph constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *invLn8  = [graph constantWithScalar:kInvLn8 dataType:MPSDataTypeFloat32];
            MPSGraphTensor *supPos  = [graph maximumWithPrimaryTensor:supF32 secondaryTensor:zeroF32 name:nil];
            MPSGraphTensor *supLog  = [graph logarithmWithTensor:[graph additionWithPrimaryTensor:supPos secondaryTensor:oneF32 name:nil] name:nil];
            MPSGraphTensor *supNormF32 = [graph multiplicationWithPrimaryTensor:supLog secondaryTensor:invLn8 name:nil];
            MPSGraphTensor *supNorm = useFP16 ? [graph castTensor:supNormF32 toType:MPSDataTypeFloat16 name:nil] : supNormF32;

            // packed_in = cat(pixel_unshuffle(statistics, 4), auxiliary) -> [1, 312, h, w]
            MPSGraphTensor *unshuf4 = pixelUnshuffle(graph, statistics, 4);
            MPSGraphTensor *packedIn = [graph concatTensors:@[unshuf4, auxiliary] dimension:1 name:nil];
            MPSGraphTensor *first = conv2d(graph, archive, replicatePad1(graph, packedIn), "prior.stem", useFP16, 0, 1);

            // Encoder levels 0..3
            constexpr int encoderBlocks[4] = {2, 2, 4, 4};
            MPSGraphTensor *skips[4];
            MPSGraphTensor *y = first;
            for (int l = 0; l < 4; ++l) {
                for (int b = 0; b < encoderBlocks[l]; ++b) {
                    y = resBlock(graph, archive, y, "prior.encode." + std::to_string(l) + "." + std::to_string(b), useFP16);
                }
                skips[l] = y;
                y = conv2d(graph, archive, y, "prior.down." + std::to_string(l), useFP16, 0, 2);
            }

            // Middle FiLM + 6 residual blocks
            MPSGraphTensor *oneC     = [graph constantWithScalar:1.0 dataType:dtype];
            MPSGraphTensor *quarterC = [graph constantWithScalar:0.25 dataType:dtype];
            MPSGraphTensor *upScaleC   = [graph constantWithScalar:kDecoderUpScale dataType:dtype];
            MPSGraphTensor *skipScaleC = [graph constantWithScalar:kDecoderSkipScale dataType:dtype];

            MPSGraphTensor *condMid = avgPool2d(graph, cond, 16);
            MPSGraphTensor *mf = conv2d(graph, archive, condMid, "prior.middle_film", useFP16, 0, 1);
            NSArray<MPSGraphTensor *> *mfParts = [graph splitTensor:mf numSplits:2 axis:1 name:nil];
            MPSGraphTensor *gm = mfParts[0];
            MPSGraphTensor *bm = mfParts[1];
            MPSGraphTensor *gmScale = [graph additionWithPrimaryTensor:oneC
                                                       secondaryTensor:[graph multiplicationWithPrimaryTensor:quarterC
                                                                                              secondaryTensor:safeTanh(graph, gm, 10.0, dtype)
                                                                                                         name:nil]
                                                                  name:nil];
            y = [graph additionWithPrimaryTensor:[graph multiplicationWithPrimaryTensor:y secondaryTensor:gmScale name:nil]
                                 secondaryTensor:bm
                                            name:nil];

            for (int b = 0; b < 6; ++b) {
                y = resBlock(graph, archive, y, "prior.middle." + std::to_string(b), useFP16);
            }

            // Decoder levels 3, 2, 1, 0
            for (int l = 3; l >= 0; --l) {
                MPSGraphTensor *upConv = conv2d(graph, archive, y, "prior.up." + std::to_string(l), useFP16, 0, 1);
                MPSGraphTensor *upFeat = pixelShuffle(graph, upConv, 2);
                MPSGraphTensor *upTerm = [graph multiplicationWithPrimaryTensor:upScaleC secondaryTensor:upFeat name:nil];
                MPSGraphTensor *skTerm = [graph multiplicationWithPrimaryTensor:skipScaleC secondaryTensor:skips[l] name:nil];
                y = [graph additionWithPrimaryTensor:upTerm secondaryTensor:skTerm name:nil];

                if (l >= 1) {
                    NSUInteger poolK = 1u << l;
                    MPSGraphTensor *supPool = avgPool2d(graph, supNorm, poolK);
                    MPSGraphTensor *supBias = conv2d(graph, archive, supPool,
                                                     "prior.support_proj." + std::to_string(l - 1), useFP16, 0, 1);
                    y = [graph additionWithPrimaryTensor:y secondaryTensor:supBias name:nil];
                }
                for (int b = 0; b < 2; ++b) {
                    y = resBlock(graph, archive, y, "prior.decode." + std::to_string(l) + "." + std::to_string(b), useFP16);
                }
            }

            // Native 1x detail stage [1, 32, 2h, 2w]
            MPSGraphTensor *yFirst = [graph concatTensors:@[y, first] dimension:1 name:nil];
            MPSGraphTensor *feat = pixelShuffle(graph, conv2d(graph, archive, yFirst, "prior.to_native", useFP16, 1, 1), 2);
            MPSGraphTensor *gate = [graph sigmoidWithTensor:conv2d(graph, archive, silu(graph, feat), "prior.gate", useFP16, 1, 1)
                                                       name:nil];
            MPSGraphTensor *evid = conv2d(graph, archive, pixelUnshuffle(graph, statistics, 2), "prior.evidence", useFP16, 1, 1);
            y = [graph additionWithPrimaryTensor:feat
                                 secondaryTensor:[graph multiplicationWithPrimaryTensor:gate secondaryTensor:evid name:nil]
                                            name:nil];

            MPSGraphTensor *cond1x = [graph resizeTensor:cond
                                                    size:@[@(2u * h), @(2u * w)]
                                                    mode:MPSGraphResizeBilinear
                                            centerResult:YES
                                            alignCorners:NO
                                                  layout:MPSGraphTensorNamedDataLayoutNCHW
                                                    name:nil];
            MPSGraphTensor *df = conv2d(graph, archive, cond1x, "prior.detail_film", useFP16, 0, 1);
            NSArray<MPSGraphTensor *> *dfParts = [graph splitTensor:df numSplits:2 axis:1 name:nil];
            MPSGraphTensor *gd = dfParts[0];
            MPSGraphTensor *bd = dfParts[1];
            MPSGraphTensor *gdScale = [graph additionWithPrimaryTensor:oneC
                                                       secondaryTensor:[graph multiplicationWithPrimaryTensor:quarterC
                                                                                              secondaryTensor:safeTanh(graph, gd, 10.0, dtype)
                                                                                                         name:nil]
                                                                  name:nil];
            y = [graph additionWithPrimaryTensor:[graph multiplicationWithPrimaryTensor:y secondaryTensor:gdScale name:nil]
                                 secondaryTensor:bd
                                            name:nil];

            MPSGraphTensor *det = conv2d(graph, archive, silu(graph, y), "prior.detail.0", useFP16, 1, 1);
            det = silu(graph, det);
            det = conv2d(graph, archive, det, "prior.detail.2", useFP16, 1, 1);
            y = [graph additionWithPrimaryTensor:y secondaryTensor:det name:nil];

            // 2x opponent output + refine_2x [1, 3, 4h, 4w]
            MPSGraphTensor *act = silu(graph, y);
            MPSGraphTensor *baseOpp = pixelShuffle(graph, conv2d(graph, archive, act, "prior.head", useFP16, 1, 1), 2);
            MPSGraphTensor *base = opponentToRGB(graph, baseOpp);
            MPSGraphTensor *f2x = pixelShuffle(graph, conv2d(graph, archive, act, "prior.to_2x", useFP16, 0, 1), 2);
            MPSGraphTensor *refIn = [graph concatTensors:@[base, f2x, statistics] dimension:1 name:nil];
            MPSGraphTensor *refH = silu(graph, conv2d(graph, archive, replicatePad1(graph, refIn), "prior.refine_2x.0", useFP16, 0, 1));
            MPSGraphTensor *refOpp = conv2d(graph, archive, replicatePad1(graph, refH), "prior.refine_2x.2", useFP16, 0, 1);
            MPSGraphTensor *out = [graph additionWithPrimaryTensor:base secondaryTensor:opponentToRGB(graph, refOpp) name:nil];
            if (useFP16) {
                out = [graph castTensor:out toType:MPSDataTypeFloat32 name:@"prior_out"];
            }

            MPSGraphShapedType *statsType = [[MPSGraphShapedType alloc] initWithShape:statsShape dataType:dtype];
            MPSGraphShapedType *auxType   = [[MPSGraphShapedType alloc] initWithShape:auxShape   dataType:dtype];
            MPSGraphExecutable *exec = [graph compileWithDevice:graphDevice
                                                          feeds:@{statistics: statsType, auxiliary: auxType}
                                                  targetTensors:@[out]
                                               targetOperations:nil
                                          compilationDescriptor:nil];
            check(exec != nil, 2, "Failed to compile N7V5 Prior MPSGraphExecutable.");
            check(exec.feedTensors.count == 2, 2, "Unexpected N7V5 Prior feed tensor count.");
            bool statsFirst = (exec.feedTensors[0] == statistics);
            return PriorCompiled{key, exec, statsFirst};
        }
    }

    MPSGraphExecutable *getFrameCheck(const n7v5::FrameCheckKey &key) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = frameCheckLRU.begin(); it != frameCheckLRU.end(); ++it) {
            if (it->key == key) {
                frameCheckLRU.splice(frameCheckLRU.begin(), frameCheckLRU, it);
                return it->executable;
            }
        }
        // Evict oldest executable BEFORE compiling a new shape so two graphs never coexist.
        @autoreleasepool {
            while (frameCheckLRU.size() >= n7v5::kMaxCachedFrameCheckGraphs) {
                frameCheckLRU.pop_back();
            }
        }
        auto compiled = compileFrameCheck(key);
        frameCheckLRU.push_front(std::move(compiled));
        return frameCheckLRU.front().executable;
    }

    std::pair<MPSGraphExecutable *, bool> getPrior(const n7v5::PriorKey &key) {
        std::lock_guard<std::mutex> lock(mutex);
        for (auto it = priorLRU.begin(); it != priorLRU.end(); ++it) {
            if (it->key == key) {
                priorLRU.splice(priorLRU.begin(), priorLRU, it);
                return {it->executable, it->statsFirst};
            }
        }
        // Evict oldest Prior executable BEFORE compiling a new shape so MPSGraph heaps never stack.
        @autoreleasepool {
            while (priorLRU.size() >= n7v5::kMaxCachedPriorGraphs) {
                priorLRU.pop_back();
            }
        }
        auto compiled = compilePrior(key);
        priorLRU.push_front(std::move(compiled));
        return {priorLRU.front().executable, priorLRU.front().statsFirst};
    }
};

namespace n7v5 {

bool graph_uses_fp16(const gc_n7v5_graph *graph) {
    return graph ? graph->useFP16 : true;
}

static void copyResultIfNeeded(MPSGraphTensorData *actual, MPSGraphTensorData *expected, id<MTLBuffer> dstBuf) {
    if (actual == expected) return;
    [actual.mpsndarray readBytes:dstBuf.contents strideBytes:nil];
}

void graph_run_frame_check(gc_n7v5_graph *graph,
                           id<MTLCommandQueue> queue,
                           uint32_t batch,
                           uint32_t fh,
                           uint32_t fw,
                           id<MTLBuffer> inputs_buf,
                           id<MTLBuffer> out_conf_buf,
                           id<MTLBuffer> out_offset_buf) {
    check(graph && queue && inputs_buf && out_conf_buf && out_offset_buf, 1, "Invalid FrameCheck graph arguments.");
    @autoreleasepool {
        MPSGraphExecutable *exec = graph->getFrameCheck(FrameCheckKey{batch, fh, fw});
        MPSDataType inType = graph->useFP16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSGraphTensorData *inData = [[MPSGraphTensorData alloc] initWithMTLBuffer:inputs_buf
                                                                             shape:@[@(batch), @17, @(fh), @(fw)]
                                                                          dataType:inType];
        MPSGraphTensorData *confData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_conf_buf
                                                                               shape:@[@(batch), @3, @(fh), @(fw)]
                                                                            dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *offData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_offset_buf
                                                                              shape:@[@(batch), @2, @(fh), @(fw)]
                                                                           dataType:MPSDataTypeFloat32];
        NSArray<MPSGraphTensorData *> *results = [exec runWithMTLCommandQueue:queue
                                                                  inputsArray:@[inData]
                                                                 resultsArray:@[confData, offData]
                                                          executionDescriptor:nil];
        check(results.count == 2, 3, "N7V5 FrameCheck execution returned unexpected results.");
        copyResultIfNeeded(results[0], confData, out_conf_buf);
        copyResultIfNeeded(results[1], offData, out_offset_buf);
    }
}

void graph_run_prior(gc_n7v5_graph *graph,
                     id<MTLCommandQueue> queue,
                     uint32_t ph_pad,
                     uint32_t pw_pad,
                     id<MTLBuffer> stats_buf,
                     id<MTLBuffer> aux_buf,
                     id<MTLBuffer> out_residual_buf) {
    check(graph && queue && stats_buf && aux_buf && out_residual_buf, 1, "Invalid Prior graph arguments.");
    @autoreleasepool {
        auto [exec, statsFirst] = graph->getPrior(PriorKey{ph_pad, pw_pad});
        MPSDataType inType = graph->useFP16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;
        MPSGraphTensorData *statsData = [[MPSGraphTensorData alloc] initWithMTLBuffer:stats_buf
                                                                                shape:@[@1, @18, @(4u * ph_pad), @(4u * pw_pad)]
                                                                             dataType:inType];
        MPSGraphTensorData *auxData = [[MPSGraphTensorData alloc] initWithMTLBuffer:aux_buf
                                                                              shape:@[@1, @24, @(ph_pad), @(pw_pad)]
                                                                           dataType:inType];
        MPSGraphTensorData *outData = [[MPSGraphTensorData alloc] initWithMTLBuffer:out_residual_buf
                                                                              shape:@[@1, @3, @(4u * ph_pad), @(4u * pw_pad)]
                                                                           dataType:MPSDataTypeFloat32];
        NSArray<MPSGraphTensorData *> *feeds = statsFirst ? @[statsData, auxData] : @[auxData, statsData];
        NSArray<MPSGraphTensorData *> *results = [exec runWithMTLCommandQueue:queue
                                                                  inputsArray:feeds
                                                                 resultsArray:@[outData]
                                                          executionDescriptor:nil];
        check(results.count == 1, 3, "N7V5 Prior execution returned unexpected results.");
        copyResultIfNeeded(results[0], outData, out_residual_buf);
    }
}

} // namespace n7v5

extern "C" gc_n7v5_graph *gc_n7v5_graph_create(void *devicePtr,
                                               const gc_n7v5_weights *weights,
                                               uint32_t use_fp16,
                                               gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        @autoreleasepool {
            n7v5::check(devicePtr != nullptr && weights != nullptr && weights->archive != nullptr,
                        1, "Invalid N7V5 graph creation arguments.");
            id<MTLDevice> dev = (__bridge id<MTLDevice>)devicePtr;
            MPSGraphDevice *gdev = [MPSGraphDevice deviceWithMTLDevice:dev];
            n7v5::check(gdev != nil, 2, "Cannot create MPSGraphDevice for N7V5.");
            auto *g = new gc_n7v5_graph();
            g->device = dev;
            g->graphDevice = gdev;
            g->archive = weights->archive;
            g->useFP16 = (use_fp16 != 0);
            return g;
        }
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
    } catch (const std::bad_alloc &) {
        n7v5::record_error(error, 2, "Out of memory creating N7V5 graph.");
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
    }
    return nullptr;
}

extern "C" void gc_n7v5_graph_destroy(gc_n7v5_graph *graph) {
    if (!graph) return;
    @autoreleasepool {
        graph->frameCheckLRU.clear();
        graph->priorLRU.clear();
        delete graph;
    }
}
