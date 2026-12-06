#include "n7v5_internal.h"
#import <CommonCrypto/CommonDigest.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace n7v5 {

MappedWeightsArchive::~MappedWeightsArchive() {
    if (mapped && file_size > 0) {
        munmap(const_cast<uint8_t *>(mapped), file_size);
        mapped = nullptr;
        file_size = 0;
    }
}

namespace {

uint32_t read_u32_le(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

struct ExpectedTensorSpec {
    std::string name;
    std::vector<int64_t> shape;
};

std::vector<ExpectedTensorSpec> buildExpectedSchema() {
    std::vector<ExpectedTensorSpec> specs;
    specs.reserve(184);

    auto add = [&](const std::string &name, std::initializer_list<int64_t> shape) {
        specs.push_back(ExpectedTensorSpec{name, std::vector<int64_t>(shape)});
    };
    auto addConv = [&](const std::string &prefix, int64_t outC, int64_t inC, int64_t k) {
        add(prefix + ".weight", {outC, inC, k, k});
        add(prefix + ".bias", {outC});
    };
    auto addBlock = [&](const std::string &prefix, int64_t c) {
        addConv(prefix + ".first", c, c, 3);
        addConv(prefix + ".second", c, c, 3);
        add(prefix + ".scale", {1, c, 1, 1});
    };

    // FrameCheck (8 tensors)
    addConv("frame_check.body.0", 32, 17, 3);
    addConv("frame_check.body.2", 32, 32, 3);
    addConv("frame_check.body.4", 32, 32, 3);
    addConv("frame_check.head", 3, 32, 1);

    // Prior (176 tensors)
    constexpr int64_t widths[5] = {64, 96, 128, 192, 256};
    constexpr int encoderBlocks[4] = {2, 2, 4, 4};
    constexpr int middleBlocks = 6;
    constexpr int decoderBlocks[4] = {2, 2, 2, 2};
    constexpr int64_t detailWidth = 32;

    addConv("prior.stem", widths[0], 312, 3);
    for (int l = 0; l < 4; ++l) {
        for (int b = 0; b < encoderBlocks[l]; ++b) {
            addBlock("prior.encode." + std::to_string(l) + "." + std::to_string(b), widths[l]);
        }
    }
    for (int l = 0; l < 4; ++l) {
        addConv("prior.down." + std::to_string(l), widths[l + 1], widths[l], 2);
    }
    addConv("prior.middle_film", 2 * widths[4], 4, 1);
    for (int b = 0; b < middleBlocks; ++b) {
        addBlock("prior.middle." + std::to_string(b), widths[4]);
    }
    for (int l = 0; l < 4; ++l) {
        addConv("prior.up." + std::to_string(l), 4 * widths[l], widths[l + 1], 1);
    }
    for (int i = 0; i < 3; ++i) {
        addConv("prior.support_proj." + std::to_string(i), widths[i + 1], 3, 1);
    }
    for (int l = 0; l < 4; ++l) {
        for (int b = 0; b < decoderBlocks[l]; ++b) {
            addBlock("prior.decode." + std::to_string(l) + "." + std::to_string(b), widths[l]);
        }
    }
    addConv("prior.to_native", 4 * detailWidth, 2 * widths[0], 3);
    addConv("prior.gate", detailWidth, detailWidth, 3);
    addConv("prior.evidence", detailWidth, 72, 3);
    addConv("prior.detail_film", 2 * detailWidth, 4, 1);
    addConv("prior.detail.0", detailWidth, detailWidth, 3);
    addConv("prior.detail.2", detailWidth, detailWidth, 3);
    addConv("prior.head", 12, detailWidth, 3);
    addConv("prior.to_2x", 44, detailWidth, 1);
    addConv("prior.refine_2x.0", 16, 32, 3);
    addConv("prior.refine_2x.2", 3, 16, 3);

    return specs;
}

std::string sha256Hex(const uint8_t *data, size_t len) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    size_t offset = 0;
    while (offset < len) {
        size_t chunk = std::min<size_t>(len - offset, 16ULL * 1024ULL * 1024ULL);
        CC_SHA256_Update(&ctx, data + offset, static_cast<CC_LONG>(chunk));
        offset += chunk;
    }
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    static constexpr char hex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < CC_SHA256_DIGEST_LENGTH; ++i) {
        out[i * 2] = hex[(digest[i] >> 4) & 0xF];
        out[i * 2 + 1] = hex[digest[i] & 0xF];
    }
    return out;
}

std::shared_ptr<MappedWeightsArchive> loadArchive(const char *path) {
    check(path && *path, 1, "Missing N7V5 weights path.");
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        throw Failure{5, std::string("Cannot open N7V5 weights file: ") + strerror(errno), errno};
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        int e = errno;
        close(fd);
        throw Failure{5, std::string("Cannot stat N7V5 weights file: ") + strerror(e), e};
    }
    if (!S_ISREG(st.st_mode) || st.st_size < 16) {
        close(fd);
        throw Failure{1, "N7V5 weights file is not a valid regular archive."};
    }
    size_t fileSize = static_cast<size_t>(st.st_size);
    void *ptr = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    int mapErr = errno;
    close(fd);
    if (ptr == MAP_FAILED) {
        throw Failure{2, std::string("Cannot mmap N7V5 weights file: ") + strerror(mapErr), mapErr};
    }

    auto archive = std::make_shared<MappedWeightsArchive>();
    archive->mapped = static_cast<const uint8_t *>(ptr);
    archive->file_size = fileSize;

    check(std::memcmp(archive->mapped, "N7V5", 4) == 0, 1, "Invalid N7V5 weights magic header.");
    uint32_t version = read_u32_le(archive->mapped + 4);
    uint32_t jsonLen = read_u32_le(archive->mapped + 8);
    uint32_t reserved = read_u32_le(archive->mapped + 12);
    check(version == 1, 1, "Unsupported N7V5 weights archive version.");
    check(reserved == 0, 1, "Invalid N7V5 weights reserved header field.");
    check(jsonLen > 0 && uint64_t(16) + uint64_t(jsonLen) <= fileSize, 1, "Invalid N7V5 JSON header length.");

    @autoreleasepool {
        NSData *jsonData = [NSData dataWithBytesNoCopy:const_cast<uint8_t *>(archive->mapped + 16)
                                                length:jsonLen
                                          freeWhenDone:NO];
        NSError *jsonError = nil;
        id parsed = [NSJSONSerialization JSONObjectWithData:jsonData options:0 error:&jsonError];
        check([parsed isKindOfClass:[NSDictionary class]], 1, "N7V5 weights JSON header is malformed.");
        NSDictionary *header = (NSDictionary *)parsed;

        id contractObj = header[@"contract"];
        check([contractObj isKindOfClass:[NSString class]] &&
              [(NSString *)contractObj isEqualToString:@"n7-camera-linear-2x-v5"],
              1, "N7V5 weights contract mismatch (expected n7-camera-linear-2x-v5).");

        id payloadOffObj = header[@"payload_offset"];
        check([payloadOffObj isKindOfClass:[NSNumber class]], 1, "Missing N7V5 payload_offset.");
        uint64_t payloadOffset = [(NSNumber *)payloadOffObj unsignedLongLongValue];
        check(payloadOffset >= uint64_t(16) + uint64_t(jsonLen) &&
              (payloadOffset % 64) == 0 &&
              payloadOffset < fileSize,
              1, "Invalid N7V5 payload_offset alignment or bounds.");

        id payloadShaObj = header[@"payload_sha256"];
        check([payloadShaObj isKindOfClass:[NSString class]], 1, "Missing N7V5 payload_sha256.");
        std::string expectedSha = [[(NSString *)payloadShaObj lowercaseString] UTF8String];
        check(expectedSha.size() == 64, 1, "Invalid N7V5 payload_sha256 length.");

        uint64_t payloadBytes = fileSize - payloadOffset;
        std::string actualSha = sha256Hex(archive->mapped + payloadOffset, static_cast<size_t>(payloadBytes));
        check(actualSha == expectedSha, 1, "N7V5 weights payload SHA-256 verification failed.");

        archive->payload_offset = payloadOffset;
        archive->payload_bytes = payloadBytes;

        id tensorsObj = header[@"tensors"];
        check([tensorsObj isKindOfClass:[NSArray class]], 1, "Missing N7V5 tensors list.");
        NSArray *tensorList = (NSArray *)tensorsObj;
        const auto expectedSchema = buildExpectedSchema();
        check(tensorList.count == expectedSchema.size(), 1, "N7V5 tensor count mismatch (expected 184).");

        archive->tensors.reserve(expectedSchema.size());
        for (id item in tensorList) {
            check([item isKindOfClass:[NSDictionary class]], 1, "Invalid N7V5 tensor metadata entry.");
            NSDictionary *row = (NSDictionary *)item;
            id nameObj = row[@"name"];
            id dtypeObj = row[@"dtype"];
            id shapeObj = row[@"shape"];
            id offsetObj = row[@"offset"];
            id nbytesObj = row[@"nbytes"];
            check([nameObj isKindOfClass:[NSString class]] &&
                  [dtypeObj isKindOfClass:[NSString class]] &&
                  [shapeObj isKindOfClass:[NSArray class]] &&
                  [offsetObj isKindOfClass:[NSNumber class]] &&
                  [nbytesObj isKindOfClass:[NSNumber class]],
                  1, "Incomplete N7V5 tensor metadata fields.");
            check([(NSString *)dtypeObj isEqualToString:@"float16"], 1, "Unsupported N7V5 tensor dtype (expected float16).");

            TensorEntry entry;
            entry.name = [(NSString *)nameObj UTF8String];
            entry.offset = [(NSNumber *)offsetObj unsignedLongLongValue];
            entry.nbytes = [(NSNumber *)nbytesObj unsignedLongLongValue];

            NSArray *shapeArr = (NSArray *)shapeObj;
            check(shapeArr.count > 0 && shapeArr.count <= 4, 1, "Invalid N7V5 tensor rank.");
            uint64_t elems = 1;
            for (id dimObj in shapeArr) {
                check([dimObj isKindOfClass:[NSNumber class]], 1, "Invalid N7V5 tensor dimension.");
                int64_t d = [(NSNumber *)dimObj longLongValue];
                check(d > 0 && d <= 65536, 1, "Invalid N7V5 tensor dimension size.");
                entry.shape.push_back(d);
                elems *= static_cast<uint64_t>(d);
            }
            check(entry.nbytes == elems * 2ULL, 1, "N7V5 tensor nbytes mismatch: " + entry.name);
            check(entry.offset >= payloadOffset && (entry.offset % 64) == 0 &&
                  entry.offset <= fileSize && entry.nbytes <= fileSize - entry.offset,
                  1, "N7V5 tensor offset/bounds invalid: " + entry.name);

            // Verify every FP16 weight is finite (exponent != 0x1F).
            const uint16_t *bits = reinterpret_cast<const uint16_t *>(archive->mapped + entry.offset);
            for (uint64_t i = 0; i < elems; ++i) {
                if ((bits[i] & 0x7C00u) == 0x7C00u) {
                    throw Failure{3, "Nonfinite FP16 weight detected in tensor: " + entry.name};
                }
            }

            auto inserted = archive->tensors.emplace(entry.name, std::move(entry));
            check(inserted.second, 1, "Duplicate N7V5 tensor entry: " + inserted.first->first);
        }

        for (const auto &spec : expectedSchema) {
            auto it = archive->tensors.find(spec.name);
            check(it != archive->tensors.end(), 1, "Missing required N7V5 tensor: " + spec.name);
            check(it->second.shape == spec.shape, 1, "Unexpected shape for N7V5 tensor: " + spec.name);
        }
    }

    return archive;
}

} // namespace

} // namespace n7v5

extern "C" gc_n7v5_weights *gc_n7v5_weights_load(const char *path, gc_n7v5_error *error) {
    if (error) *error = {};
    try {
        auto archive = n7v5::loadArchive(path);
        auto *w = new gc_n7v5_weights{std::move(archive)};
        return w;
    } catch (const n7v5::Failure &f) {
        n7v5::record_error(error, f.status, f.message, f.sys_err);
    } catch (const std::bad_alloc &) {
        n7v5::record_error(error, 2, "Out of memory loading N7V5 weights.");
    } catch (const std::exception &e) {
        n7v5::record_error(error, 1, e.what());
    }
    return nullptr;
}

extern "C" void gc_n7v5_weights_destroy(gc_n7v5_weights *weights) {
    delete weights;
}

extern "C" uint32_t gc_n7v5_weights_tensor_count(const gc_n7v5_weights *weights) {
    return (weights && weights->archive) ? static_cast<uint32_t>(weights->archive->tensors.size()) : 0u;
}

extern "C" uint64_t gc_n7v5_weights_payload_bytes(const gc_n7v5_weights *weights) {
    return (weights && weights->archive) ? weights->archive->payload_bytes : 0ULL;
}
