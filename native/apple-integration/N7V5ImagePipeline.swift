import Foundation
import Metal
import ImagingCore
import Capture
import CMetalF5

public struct N7V5ArchiveResult: Sendable {
    public let archiveDirectory: URL      // RAWCaptures/<id>/n7v5
    public let cameraDNGURL: URL          // n7v5-camera.dng
    public let linearTIFFURL: URL         // n7v5-linear.tiff
    public let heifURL: URL               // n7v5-result.heic
    public init(archiveDirectory: URL, cameraDNGURL: URL, linearTIFFURL: URL, heifURL: URL) {
        self.archiveDirectory = archiveDirectory
        self.cameraDNGURL = cameraDNGURL
        self.linearTIFFURL = linearTIFFURL
        self.heifURL = heifURL
    }
}

public enum N7V5ImagePipeline {
    public static func defaultWeightsURL(bundle: Bundle = .main) throws -> URL {
        if let url = bundle.url(forResource: "n7v5-m-ema-fp16", withExtension: "bin", subdirectory: "N7V5") {
            return url
        }
        if let url = bundle.url(forResource: "n7v5-m-ema-fp16", withExtension: "bin") {
            return url
        }
        if let candidate = bundle.resourceURL?.appendingPathComponent("N7V5/n7v5-m-ema-fp16.bin"),
           FileManager.default.fileExists(atPath: candidate.path) {
            return candidate
        }
        throw F5Failure(.unsupportedRAW, "N7V5 model weights (n7v5-m-ema-fp16.bin) are missing from the application bundle.")
    }

    public static func fuseAndArchive(
        _ source: F5BurstSource,
        snapshot: CaptureSnapshot,
        resources: ColorResources,
        weightsURL: URL? = nil,
        tileCells: Int = 128,
        overlapCells: Int = 32,
        archiveRoot: URL? = nil,
        progress: @escaping @Sendable (String, Double) -> Void = { _, _ in },
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws -> N7V5ArchiveResult {
        try fuseAndArchiveInternal(
            source,
            snapshot: snapshot,
            resources: resources,
            weightsURL: weightsURL,
            tileCells: tileCells,
            overlapCells: overlapCells,
            archiveRoot: archiveRoot,
            f5ShaderURL: nil,
            n7v5ShaderURL: nil,
            progress: progress,
            isCancelled: isCancelled
        )
    }

    package static func fuseAndArchiveInternal(
        _ source: F5BurstSource,
        snapshot: CaptureSnapshot,
        resources: ColorResources,
        weightsURL: URL? = nil,
        tileCells: Int = 128,
        overlapCells: Int = 32,
        archiveRoot: URL? = nil,
        f5ShaderURL: URL? = nil,
        n7v5ShaderURL: URL? = nil,
        progress: @escaping @Sendable (String, Double) -> Void = { _, _ in },
        isCancelled: @escaping @Sendable () -> Bool = { false }
    ) throws -> N7V5ArchiveResult {
        if isCancelled() { throw CancellationError() }
        let start = ProcessInfo.processInfo.systemUptime
        let manifest = source.manifest
        var flags = source.validationFlags

        guard snapshot.recipe.isValid else {
            throw F5Failure(.damagedBundle, "The processing recipe is invalid for N7V5 fusion.")
        }
        guard let archiveID = snapshot.rawArchiveID else {
            throw F5Failure(.damagedBundle, "N7V5 fusion requires a raw archive identifier.")
        }
        guard !flags.contains(.isoChanged) else {
            throw F5Failure(.isoChanged, "Bayer frames have inconsistent ISO values. The original RAW frames were retained.")
        }
        let incompatible: Set<F5Code> = [.physicalCameraChanged, .apertureChanged, .focusChanged, .profileMismatch, .nonuniformMains]
        guard flags.isDisjoint(with: incompatible) else {
            throw F5Failure(.profileMismatch, "The Bayer imaging configuration or main exposure changed during capture.")
        }

        let all = manifest.frames.sorted { $0.burstIndex < $1.burstIndex }
        let mains = all.filter { $0.role == .main }
        guard mains.count == 7, let reference = manifest.referenceFrame else {
            throw F5Failure(.frameMissing, "N7V5 fusion requires seven equal-exposure main Bayer frames.")
        }
        // Middle main frame anchors reconstruction and metadata (index 0 in Stage 1 & N7V5).
        let ordered = [reference] + mains.filter { $0.id != reference.id }

        let profile: F5DeviceProfile
        if let supplied = manifest.profile {
            profile = supplied
        } else {
            guard !manifest.synthetic else {
                throw F5Failure(.profileMismatch, "Synthetic RAW requires an explicit synthetic noise model.")
            }
            profile = try F5BayerModel.make(reference, hardware: manifest.hardwareModel, os: manifest.osBuild)
        }
        try profile.validate(synthetic: manifest.synthetic, requireProduct: false)
        guard mains.allSatisfy({ profile.matches($0, hardware: manifest.hardwareModel, os: manifest.osBuild) }) else {
            throw F5Failure(.profileMismatch, "The Bayer frames do not match their sensor characterization.")
        }

        let width = reference.raster.activeArea.width
        let height = reference.raster.activeArea.height
        let capacity = try source.directory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        let required = Int64(width) * Int64(height) * 4 * 48 + 192 * 1024 * 1024
        if let capacity, capacity < required {
            throw CocoaError(.fileWriteOutOfSpace)
        }

        let resolvedWeightsURL = try weightsURL ?? Self.defaultWeightsURL()
        progress(String(localized: "Loading N7V5 weights…"), 0.02)
        var loadedWeights: N7V5Weights? = try N7V5Weights(url: resolvedWeightsURL)

        let color = try F5ColorBridge.rendering(metadata: reference.metadata, profile: profile)
        let resolvedF5Shader = f5ShaderURL ?? (MTLCreateSystemDefaultDevice()?.makeDefaultLibrary() == nil
            ? Bundle.module.url(forResource: "F5Kernels", withExtension: "metal") : nil)
        let workingBudget = max(profile.policy.maximumWorkingBytes, 2_500_000_000)
        var metalDevice: F5MetalDevice? = try F5MetalDevice(maximumBytes: workingBudget, shaderURL: resolvedF5Shader, isCancelled: isCancelled)
        var n7v5Library: MTLLibrary? = try metalDevice!.loadN7V5Library(shaderURL: n7v5ShaderURL)

        let times = mains.map(\.actualExposure).sorted()
        let exposure = times[times.count / 2]
        let highlightGreenWhite = manifest.profile == nil
            ? F5BayerModel.highlightGreenWhite(reference.metadata, relativeExposure: reference.actualExposure / exposure)
            : 0

        // Stages 1–4 inside autoreleasepool so all Stage 1 buffers, weights mmap,
        // and MPSGraph executables are completely released before Stage 5 & HEIF encoding.
        var stage14Raster: F5CurvatureRaster.Result?
        let stage14Summary: (tiles: [F5QualityReport.Tile], peakBytes: UInt64) = try autoreleasepool {
            guard let weights = loadedWeights, let device = metalDevice, let lib = n7v5Library else {
                throw F5Failure(.damagedBundle, "N7V5 execution resources were unexpectedly released.")
            }
            defer {
                loadedWeights = nil
                n7v5Library = nil
            }
            progress(String(localized: "Decoding & aligning 7 RAW frames…"), 0.05)
            let decoded = try F5CurvatureRAW(count: ordered.count, width: width, height: height, device: device) { index in
                let record = ordered[index]
                let codes = try Data(contentsOf: record.mosaic.url(in: source.directory), options: .mappedIfSafe)
                let canonical = try F5CanonicalFrame(record: record, codes: codes, profile: profile, mainExposure: exposure)
                return try F5MetalFrame.upload(canonical, to: device)
            }
            let cfa = reference.raster.cfa.map { UInt32($0.color) }
            let registration = try F5CurvatureRegistration(
                device: device,
                width: width,
                height: height,
                frames: ordered.count,
                cfa: cfa,
                noise: decoded.noise,
                raw: decoded.values,
                kinds: decoded.kinds,
                progress: { p in progress(String(localized: "Decoding & aligning 7 RAW frames…"), 0.05 + 0.20 * p) }
            )
            let tiles = Self.summarizeSupport(registration, records: ordered)

            let n7Config = try N7V5Pipeline.makeConfig(
                width: width,
                height: height,
                frames: ordered.count,
                cfa: cfa,
                noise: decoded.noise,
                white: SIMD3(1, 1, 1),
                tileCells: tileCells,
                overlapCells: overlapCells,
                useFP16: true,
                maximumBytes: UInt64(workingBudget)
            )
            let tiled: N7V5Pipeline.TiledResult = try autoreleasepool {
                let graph = try N7V5Graph(device: device.device, weights: weights, useFP16: true)
                let rawBuf = decoded.values
                let kindsBuf = decoded.kinds
                let flowBuf = registration.flow
                let relBuf = registration.reliability

                progress(String(localized: "Running N7V5 2× neural fusion…"), 0.25)
                let res = try N7V5Pipeline.runTiled(
                    config: n7Config,
                    device: device,
                    n7v5Library: lib,
                    graph: graph,
                    raw: rawBuf.metal,
                    kinds: kindsBuf.metal,
                    flow: flowBuf.metal,
                    reliability: relBuf.metal,
                    progress: { p in progress(String(localized: "Running N7V5 2× neural fusion…"), 0.25 + 0.55 * p) }
                )
                withExtendedLifetime((rawBuf, kindsBuf, flowBuf, relBuf)) {}
                return res
            }
            stage14Raster = tiled.raster
            return (tiles, tiled.peakBytes)
        }

        for tile in stage14Summary.tiles { flags.formUnion(tile.flags) }
        var report = F5QualityReport(
            referenceFrameID: reference.id,
            profileSHA256: profile.hash,
            captureSpanMS: manifest.captureSpanMS,
            actualFrameCount: all.count,
            solveStatus: "N7V5_NEURAL_FUSION",
            flags: flags.sorted { $0.rawValue < $1.rawValue },
            objectiveEpochs: [],
            tiles: stage14Summary.tiles
        )

        progress(String(localized: "Applying lens & color transform…"), 0.80)
        var cameraRaster: ExportRasterFile?
        let stage5Linear: (raster: ExportRasterFile, width: Int, height: Int) = try autoreleasepool {
            guard let preStage3Raster = stage14Raster, let device = metalDevice else {
                throw F5Failure(.damagedBundle, "Missing N7V5 pre-Stage3 raster.")
            }
            defer {
                stage14Raster = nil
                report.allocatedBytes = max(device.peakBytes, Int(min(stage14Summary.peakBytes, UInt64(Int.max))))
                metalDevice = nil
            }
            let output = try F5CurvatureOutput.write(
                preStage3Raster,
                nativeWidth: width,
                nativeHeight: height,
                metadata: reference.metadata,
                matrix: color.cameraToLinearSRGB.values,
                device: device,
                includeCamera: true,
                highlightGreenWhite: highlightGreenWhite,
                progress: { p in progress(String(localized: "Applying lens & color transform…"), 0.80 + 0.08 * p) }
            )
            cameraRaster = output.camera
            return (output.linear, output.width, output.height)
        }

        report.processingSeconds = ProcessInfo.processInfo.systemUptime - start

        let linearImage = F5LinearImage(
            raster: stage5Linear.raster,
            width: stage5Linear.width,
            height: stage5Linear.height,
            orientation: reference.raster.orientation,
            color: color,
            quality: report,
            reference: reference
        )

        guard cameraRaster != nil else {
            throw F5Failure(.damagedBundle, "Missing N7V5 post-Stage3 camera raster.")
        }

        let provenance = linearImage.provenance(manifest)
        let photoMetadata = linearImage.photoMetadata.addingCaptureProvenance(
            "GlassCam N7V5\n" + String(decoding: try F5Hash.json(provenance), as: UTF8.self)
        )

        progress(String(localized: "Encoding & saving N7V5 results…"), 0.88)
        let sourceIdentity = manifest.id.uuidString + ":" + color.hash + ":n7v5:" + F5Version.build
        let archiveDirectory = try CaptureRAWStore.retain(
            id: archiveID,
            quality: .balanced,
            sourceIdentity: sourceIdentity,
            subfolder: "n7v5",
            root: archiveRoot
        ) { directory in
            if let cameraFile = cameraRaster {
                try F5FloatArchive.write(
                    input: cameraFile.url,
                    to: directory.appendingPathComponent("n7v5-camera.dng"),
                    width: stage5Linear.width,
                    height: stage5Linear.height,
                    reference: reference,
                    cameraDNG: true,
                    whiteScale: color.inputScale,
                    cancelled: isCancelled
                )
                cameraRaster = nil
            }
            progress(String(localized: "Encoding & saving N7V5 results…"), 0.91)

            try F5FloatArchive.write(
                input: stage5Linear.raster.url,
                to: directory.appendingPathComponent("n7v5-linear.tiff"),
                width: stage5Linear.width,
                height: stage5Linear.height,
                reference: reference,
                cameraDNG: false,
                whiteScale: color.inputScale,
                cancelled: isCancelled
            )
            progress(String(localized: "Encoding & saving N7V5 results…"), 0.94)

            let heifDestination = directory.appendingPathComponent("n7v5-result.heic")
            _ = try ImagePipeline.writeF5HEIF(
                resources: resources,
                linearImage,
                metadata: photoMetadata,
                recipe: snapshot.recipe,
                to: heifDestination,
                isCancelled: isCancelled,
                progress: { p in progress(String(localized: "Encoding & saving N7V5 results…"), 0.94 + 0.05 * p) }
            )

            for (name, data) in [
                ("capture.json", try F5Hash.json(snapshot)),
                ("color-transform.json", try F5Hash.json(color)),
                ("source-metadata.json", try F5Hash.json(reference.metadata))
            ] {
                try CaptureJournal.writeProtected(data, to: directory.appendingPathComponent(name))
            }
        }

        progress(String(localized: "N7V5 fusion complete."), 1.0)
        return N7V5ArchiveResult(
            archiveDirectory: archiveDirectory,
            cameraDNGURL: archiveDirectory.appendingPathComponent("n7v5-camera.dng"),
            linearTIFFURL: archiveDirectory.appendingPathComponent("n7v5-linear.tiff"),
            heifURL: archiveDirectory.appendingPathComponent("n7v5-result.heic")
        )
    }

    private static func summarizeSupport(_ registration: F5CurvatureRegistration, records: [F5FrameRecord]) -> [F5QualityReport.Tile] {
        let columns = (registration.width + 31) / 32
        let rows = (registration.height + 31) / 32
        let buffer = registration.summary
        defer { withExtendedLifetime(buffer) {} }
        let summaries = buffer.metal.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return (0..<columns * rows).map { i in
            let values = (0..<records.count).map { summaries[$0 * columns * rows + i] }
            let excluded = values.indices.filter { $0 > 0 && values[$0].x < 0.05 }
            let support: F5QualityReport.Support = records.count == 1 || excluded.count == records.count - 1 ? .referenceOnly : .nativeFusion
            var flags: [F5Code] = excluded.isEmpty ? [] : [.occlusion]
            if values.allSatisfy({ $0.y > 0.99 }) { flags.append(.highlightMissing) }
            let x = (i % columns) * 32
            let y = (i / columns) * 32
            return .init(
                x: x, y: y,
                width: min(32, registration.width - x),
                height: min(32, registration.height - y),
                support: support,
                flags: flags,
                validFractions: values.map { Double(max(0, 1 - $0.y - $0.z - $0.w)) },
                upperCensoredFractions: values.map { Double($0.y) },
                lowerCensoredFractions: values.map { Double($0.z) },
                residualRMS: 0,
                minimumInformation: 0,
                conditionNumber: 0,
                shortOnly: false,
                excludedFrames: excluded.map { records[$0].burstIndex }
            )
        }
    }
}
