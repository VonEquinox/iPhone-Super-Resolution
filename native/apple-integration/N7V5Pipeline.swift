import Foundation
import Metal
import ImagingCore
import CMetalF5

private final class N7V5CallbackContext {
    let cancelled: () -> Bool
    let progress: (Double) -> Void
    init(cancelled: @escaping () -> Bool, progress: @escaping (Double) -> Void) {
        self.cancelled = cancelled
        self.progress = progress
    }
}

/// Native Metal + MPSGraph execution engine for N7-M v5 Stages 2–4.
enum N7V5Pipeline {
    struct TiledResult {
        let raster: F5CurvatureRaster.Result
        let peakBytes: UInt64
    }

    static func makeConfig(
        width: Int,
        height: Int,
        frames: Int,
        cfa: [UInt32],
        noise: [gc_f5_curve_noise],
        white: SIMD3<Float> = SIMD3(1, 1, 1),
        tileCells: Int = 128,
        overlapCells: Int = 32,
        useFP16: Bool = true,
        frameCheck: Bool = true,
        offset: Bool = true,
        fillLevels: Int = 6,
        lowpassRadius: Int = 1,
        maximumBytes: UInt64 = 2_500_000_000
    ) throws -> gc_n7v5_config {
        guard width >= 2, height >= 2, width % 2 == 0, height % 2 == 0,
              (1...7).contains(frames), cfa.count == 4, noise.count == frames else {
            throw F5Failure(.damagedBundle, "Invalid N7V5 burst dimensions or noise layout.")
        }
        var cfg = gc_n7v5_config()
        cfg.width = UInt32(width)
        cfg.height = UInt32(height)
        cfg.frames = UInt32(frames)
        cfg.cfa = (cfa[0], cfa[1], cfa[2], cfa[3])
        withUnsafeMutablePointer(to: &cfg.noise_alpha) { alphaPtr in
            alphaPtr.withMemoryRebound(to: Float.self, capacity: 28) { flat in
                for f in 0..<frames {
                    flat[f * 4 + 0] = noise[f].alpha.0
                    flat[f * 4 + 1] = noise[f].alpha.1
                    flat[f * 4 + 2] = noise[f].alpha.2
                    flat[f * 4 + 3] = noise[f].alpha.3
                }
            }
        }
        withUnsafeMutablePointer(to: &cfg.noise_beta) { betaPtr in
            betaPtr.withMemoryRebound(to: Float.self, capacity: 28) { flat in
                for f in 0..<frames {
                    flat[f * 4 + 0] = noise[f].beta.0
                    flat[f * 4 + 1] = noise[f].beta.1
                    flat[f * 4 + 2] = noise[f].beta.2
                    flat[f * 4 + 3] = noise[f].beta.3
                }
            }
        }
        cfg.white = (white.x, white.y, white.z)
        cfg.tile_cells = UInt32(tileCells)
        cfg.overlap_cells = UInt32(overlapCells)
        cfg.use_fp16 = useFP16 ? 1 : 0
        cfg.frame_check = frameCheck ? 1 : 0
        cfg.offset = offset ? 1 : 0
        cfg.fill_levels = UInt32(fillLevels)
        cfg.lowpass_radius = UInt32(lowpassRadius)
        cfg.maximum_bytes = maximumBytes
        return cfg
    }

    static func runTiled(
        config: gc_n7v5_config,
        device: F5MetalDevice,
        n7v5Library: MTLLibrary,
        graph: N7V5Graph,
        raw: MTLBuffer,
        kinds: MTLBuffer,
        flow: MTLBuffer,
        reliability: MTLBuffer,
        progress: @escaping (Double) -> Void = { _ in }
    ) throws -> TiledResult {
        if device.isCancelled() { throw CancellationError() }
        var cfg = config
        let rasterFile = try ExportRasterFile()
        let provider = N7V5CallbackContext(cancelled: device.isCancelled, progress: progress)
        var callbacks = gc_n7v5_callbacks(
            context: Unmanaged.passUnretained(provider).toOpaque(),
            cancelled: { ptr in
                guard let ptr else { return 1 }
                return Unmanaged<N7V5CallbackContext>.fromOpaque(ptr).takeUnretainedValue().cancelled() ? 1 : 0
            },
            progress: { ptr, fraction in
                guard let ptr else { return }
                Unmanaged<N7V5CallbackContext>.fromOpaque(ptr).takeUnretainedValue().progress(fraction)
            }
        )
        var peakBytes: UInt64 = 0
        var error = gc_n7v5_error()
        _ = gc_n7v5_run_tiled(
            &cfg,
            Unmanaged.passUnretained(device.device as AnyObject).toOpaque(),
            Unmanaged.passUnretained(n7v5Library as AnyObject).toOpaque(),
            graph.handle,
            Unmanaged.passUnretained(raw as AnyObject).toOpaque(),
            Unmanaged.passUnretained(kinds as AnyObject).toOpaque(),
            Unmanaged.passUnretained(flow as AnyObject).toOpaque(),
            Unmanaged.passUnretained(reliability as AnyObject).toOpaque(),
            rasterFile.handle.fileDescriptor,
            &callbacks,
            &peakBytes,
            &error
        )
        withExtendedLifetime(provider) {}
        try N7V5NativeError.check(error)
        try rasterFile.handle.synchronize()
        return TiledResult(
            raster: F5CurvatureRaster.Result(
                file: rasterFile,
                width: Int(config.width) * 2,
                height: Int(config.height) * 2
            ),
            peakBytes: peakBytes
        )
    }

    struct WindowStageOutputs {
        var flowModel: [Float]
        var frameInputs: [Float]
        var confidence: [Float]
        var offset: [Float]
        var W: [Float]
        var S: [Float]
        var MX: [Float]
        var MY: [Float]
        var C: [Float]
        var physical: [Float]
        var base: [Float]
        var amplitude: [Float]
        var sigma: [Float]
        var sigmaRead: [Float]
        var uncensoredCell: [UInt8]
        var statistics: [Float]
        var auxiliary: [Float]
        var residual: [Float]
        var output: [Float]
    }

    static func fitRobustFlowModel(
        flow: [Float],
        frames: Int,
        fullHeight: Int,
        fullWidth: Int,
        gridHeight: Int,
        gridWidth: Int,
        sourceOriginY: Int32 = 0,
        sourceOriginX: Int32 = 0
    ) throws -> [Float] {
        var out = [Float](repeating: 0, count: frames * 6)
        var error = gc_n7v5_error()
        _ = flow.withUnsafeBufferPointer { flowPtr in
            out.withUnsafeMutableBufferPointer { outPtr in
                gc_n7v5_fit_robust_flow_model(
                    flowPtr.baseAddress,
                    UInt32(frames),
                    UInt32(fullHeight),
                    UInt32(fullWidth),
                    UInt32(gridHeight),
                    UInt32(gridWidth),
                    sourceOriginY,
                    sourceOriginX,
                    outPtr.baseAddress,
                    &error
                )
            }
        }
        try N7V5NativeError.check(error)
        return out
    }

    static func runWindow(
        config: gc_n7v5_config,
        device: F5MetalDevice,
        n7v5Library: MTLLibrary,
        graph: N7V5Graph,
        raw: MTLBuffer,
        kinds: MTLBuffer,
        flow: MTLBuffer,
        reliability: MTLBuffer
    ) throws -> WindowStageOutputs {
        var cfg = config
        let f = Int(cfg.frames), h = Int(cfg.height), w = Int(cfg.width)
        let ph = h / 2, pw = w / 2
        let h2 = h * 2, w2 = w * 2
        var flowModel = [Float](repeating: 0, count: f * 6)
        var frameInputs = [Float](repeating: 0, count: max(f - 1, 0) * 17 * ph * pw)
        var confidence = [Float](repeating: 0, count: f * 3 * ph * pw)
        var offset = [Float](repeating: 0, count: f * 2 * ph * pw)
        var W = [Float](repeating: 0, count: 3 * h2 * w2)
        var S = [Float](repeating: 0, count: 3 * h2 * w2)
        var MX = [Float](repeating: 0, count: 3 * h2 * w2)
        var MY = [Float](repeating: 0, count: 3 * h2 * w2)
        var C = [Float](repeating: 0, count: 3 * h2 * w2)
        var physical = [Float](repeating: 0, count: 3 * h2 * w2)
        var base = [Float](repeating: 0, count: 3 * ph * pw)
        var amplitude = [Float](repeating: 0, count: ph * pw)
        var sigma = [Float](repeating: 0, count: 3 * ph * pw)
        var sigmaRead = [Float](repeating: 0, count: 3)
        var uncensoredCell = [UInt8](repeating: 0, count: 3 * ph * pw)
        var statistics = [Float](repeating: 0, count: 18 * h2 * w2)
        var auxiliary = [Float](repeating: 0, count: 24 * ph * pw)
        var residual = [Float](repeating: 0, count: 3 * h2 * w2)
        var output = [Float](repeating: 0, count: 3 * h2 * w2)

        var error = gc_n7v5_error()
        flowModel.withUnsafeMutableBufferPointer { pFlowModel in
            frameInputs.withUnsafeMutableBufferPointer { pFrameInputs in
                confidence.withUnsafeMutableBufferPointer { pConf in
                    offset.withUnsafeMutableBufferPointer { pOff in
                        W.withUnsafeMutableBufferPointer { pW in
                            S.withUnsafeMutableBufferPointer { pS in
                                MX.withUnsafeMutableBufferPointer { pMX in
                                    MY.withUnsafeMutableBufferPointer { pMY in
                                        C.withUnsafeMutableBufferPointer { pC in
                                            physical.withUnsafeMutableBufferPointer { pPhys in
                                                base.withUnsafeMutableBufferPointer { pBase in
                                                    amplitude.withUnsafeMutableBufferPointer { pAmp in
                                                        sigma.withUnsafeMutableBufferPointer { pSig in
                                                            sigmaRead.withUnsafeMutableBufferPointer { pSigR in
                                                                uncensoredCell.withUnsafeMutableBufferPointer { pUnc in
                                                                    statistics.withUnsafeMutableBufferPointer { pStats in
                                                                        auxiliary.withUnsafeMutableBufferPointer { pAux in
                                                                            residual.withUnsafeMutableBufferPointer { pRes in
                                                                                output.withUnsafeMutableBufferPointer { pOut in
                                                                                    var stages = gc_n7v5_stage_outputs(
                                                                                        flow_model: pFlowModel.baseAddress,
                                                                                        frame_inputs: pFrameInputs.baseAddress,
                                                                                        confidence: pConf.baseAddress,
                                                                                        offset: pOff.baseAddress,
                                                                                        W: pW.baseAddress,
                                                                                        S: pS.baseAddress,
                                                                                        MX: pMX.baseAddress,
                                                                                        MY: pMY.baseAddress,
                                                                                        C: pC.baseAddress,
                                                                                        physical: pPhys.baseAddress,
                                                                                        base: pBase.baseAddress,
                                                                                        amplitude: pAmp.baseAddress,
                                                                                        sigma: pSig.baseAddress,
                                                                                        sigma_read: pSigR.baseAddress,
                                                                                        uncensored_cell: pUnc.baseAddress,
                                                                                        statistics: pStats.baseAddress,
                                                                                        auxiliary: pAux.baseAddress,
                                                                                        residual: pRes.baseAddress,
                                                                                        output: pOut.baseAddress
                                                                                    )
                                                                                    _ = gc_n7v5_run_window(
                                                                                        &cfg,
                                                                                        Unmanaged.passUnretained(device.device as AnyObject).toOpaque(),
                                                                                        Unmanaged.passUnretained(n7v5Library as AnyObject).toOpaque(),
                                                                                        graph.handle,
                                                                                        Unmanaged.passUnretained(raw as AnyObject).toOpaque(),
                                                                                        Unmanaged.passUnretained(kinds as AnyObject).toOpaque(),
                                                                                        Unmanaged.passUnretained(flow as AnyObject).toOpaque(),
                                                                                        Unmanaged.passUnretained(reliability as AnyObject).toOpaque(),
                                                                                        &stages,
                                                                                        &error
                                                                                    )
                                                                                }
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        try N7V5NativeError.check(error)
        return WindowStageOutputs(
            flowModel: flowModel,
            frameInputs: frameInputs,
            confidence: confidence,
            offset: offset,
            W: W,
            S: S,
            MX: MX,
            MY: MY,
            C: C,
            physical: physical,
            base: base,
            amplitude: amplitude,
            sigma: sigma,
            sigmaRead: sigmaRead,
            uncensoredCell: uncensoredCell,
            statistics: statistics,
            auxiliary: auxiliary,
            residual: residual,
            output: output
        )
    }

    struct UnfoldResult {
        let W, S, MX, MY, C: [Float]
    }

    static func testUnfold(
        device: F5MetalDevice,
        n7v5Library: MTLLibrary,
        width: Int,
        height: Int,
        frames: Int,
        cfa: [UInt32],
        raw: [Float],
        kinds: [UInt8],
        flow: [Float],
        confidence: [Float]? = nil,
        offset: [Float]? = nil
    ) throws -> UnfoldResult {
        let count = 3 * height * 2 * width * 2
        var W = [Float](repeating: 0, count: count)
        var S = [Float](repeating: 0, count: count)
        var MX = [Float](repeating: 0, count: count)
        var MY = [Float](repeating: 0, count: count)
        var C = [Float](repeating: 0, count: count)
        var error = gc_n7v5_error()

        func invoke(_ pConf: UnsafePointer<Float>?, _ pOff: UnsafePointer<Float>?) {
            cfa.withUnsafeBufferPointer { pCFA in
                raw.withUnsafeBufferPointer { pRaw in
                    kinds.withUnsafeBufferPointer { pKinds in
                        flow.withUnsafeBufferPointer { pFlow in
                            W.withUnsafeMutableBufferPointer { pW in
                                S.withUnsafeMutableBufferPointer { pS in
                                    MX.withUnsafeMutableBufferPointer { pMX in
                                        MY.withUnsafeMutableBufferPointer { pMY in
                                            C.withUnsafeMutableBufferPointer { pC in
                                                _ = gc_n7v5_test_unfold(
                                                    Unmanaged.passUnretained(device.device as AnyObject).toOpaque(),
                                                    Unmanaged.passUnretained(n7v5Library as AnyObject).toOpaque(),
                                                    UInt32(width), UInt32(height), UInt32(frames),
                                                    pCFA.baseAddress, pRaw.baseAddress, pKinds.baseAddress, pFlow.baseAddress,
                                                    pConf, pOff,
                                                    pW.baseAddress, pS.baseAddress, pMX.baseAddress, pMY.baseAddress, pC.baseAddress,
                                                    &error
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if let confidence, let offset {
            confidence.withUnsafeBufferPointer { pc in
                offset.withUnsafeBufferPointer { po in invoke(pc.baseAddress, po.baseAddress) }
            }
        } else if let confidence {
            confidence.withUnsafeBufferPointer { pc in invoke(pc.baseAddress, nil) }
        } else if let offset {
            offset.withUnsafeBufferPointer { po in invoke(nil, po.baseAddress) }
        } else {
            invoke(nil, nil)
        }
        try N7V5NativeError.check(error)
        return UnfoldResult(W: W, S: S, MX: MX, MY: MY, C: C)
    }

    static func testFill(
        device: F5MetalDevice,
        n7v5Library: MTLLibrary,
        width2x: Int,
        height2x: Int,
        fullWidth2x: Int? = nil,
        fullHeight2x: Int? = nil,
        originX2x: Int = 0,
        originY2x: Int = 0,
        levels: Int = 6,
        S: [Float],
        W: [Float]
    ) throws -> [Float] {
        var out = [Float](repeating: 0, count: 3 * height2x * width2x)
        var error = gc_n7v5_error()
        S.withUnsafeBufferPointer { pS in
            W.withUnsafeBufferPointer { pW in
                out.withUnsafeMutableBufferPointer { pOut in
                    _ = gc_n7v5_test_fill(
                        Unmanaged.passUnretained(device.device as AnyObject).toOpaque(),
                        Unmanaged.passUnretained(n7v5Library as AnyObject).toOpaque(),
                        UInt32(width2x), UInt32(height2x),
                        UInt32(fullWidth2x ?? width2x), UInt32(fullHeight2x ?? height2x),
                        UInt32(originX2x), UInt32(originY2x),
                        UInt32(levels),
                        pS.baseAddress, pW.baseAddress, pOut.baseAddress,
                        &error
                    )
                }
            }
        }
        try N7V5NativeError.check(error)
        return out
    }

    static func testApplyResidual(
        device: F5MetalDevice,
        n7v5Library: MTLLibrary,
        ph: Int,
        pw: Int,
        physical: [Float],
        residual: [Float],
        amplitude: [Float],
        sigma: [Float],
        sigmaRead: [Float],
        white: [Float],
        uncensored: [UInt8]
    ) throws -> [Float] {
        var out = [Float](repeating: 0, count: 3 * ph * 4 * pw * 4)
        var error = gc_n7v5_error()
        physical.withUnsafeBufferPointer { pPhys in
            residual.withUnsafeBufferPointer { pRes in
                amplitude.withUnsafeBufferPointer { pAmp in
                    sigma.withUnsafeBufferPointer { pSig in
                        sigmaRead.withUnsafeBufferPointer { pSR in
                            white.withUnsafeBufferPointer { pW in
                                uncensored.withUnsafeBufferPointer { pUnc in
                                    out.withUnsafeMutableBufferPointer { pOut in
                                        _ = gc_n7v5_test_apply_residual(
                                            Unmanaged.passUnretained(device.device as AnyObject).toOpaque(),
                                            Unmanaged.passUnretained(n7v5Library as AnyObject).toOpaque(),
                                            UInt32(ph), UInt32(pw),
                                            pPhys.baseAddress, pRes.baseAddress, pAmp.baseAddress, pSig.baseAddress,
                                            pSR.baseAddress, pW.baseAddress, pUnc.baseAddress, pOut.baseAddress,
                                            &error
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        try N7V5NativeError.check(error)
        return out
    }
}
