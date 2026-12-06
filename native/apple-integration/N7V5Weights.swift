import Foundation
import Metal
import CMetalF5

/// Validated memory-mapped N7-M v5 FP16 weight archive (`n7-camera-linear-2x-v5`).
final class N7V5Weights {
    let handle: OpaquePointer
    let tensorCount: Int
    let payloadBytes: UInt64

    init(url: URL) throws {
        var error = gc_n7v5_error()
        guard let loaded = url.path.withCString({ gc_n7v5_weights_load($0, &error) }) else {
            try N7V5NativeError.check(error)
            throw F5Failure(.damagedBundle, "Cannot load N7V5 weights from \(url.lastPathComponent).")
        }
        handle = loaded
        tensorCount = Int(gc_n7v5_weights_tensor_count(loaded))
        payloadBytes = gc_n7v5_weights_payload_bytes(loaded)
    }

    deinit {
        gc_n7v5_weights_destroy(handle)
    }
}

/// Compiled MPSGraph runner (FrameCheck + Prior) with bounded executable LRU cache.
final class N7V5Graph {
    let handle: OpaquePointer
    let useFP16: Bool
    private let weights: N7V5Weights

    init(device: MTLDevice, weights: N7V5Weights, useFP16: Bool = true) throws {
        var error = gc_n7v5_error()
        guard let created = gc_n7v5_graph_create(
            Unmanaged.passUnretained(device as AnyObject).toOpaque(),
            weights.handle,
            useFP16 ? 1 : 0,
            &error
        ) else {
            try N7V5NativeError.check(error)
            throw F5Failure(.memoryPressure, "Cannot create N7V5 MPSGraph context.")
        }
        handle = created
        self.useFP16 = useFP16
        self.weights = weights
    }

    deinit {
        gc_n7v5_graph_destroy(handle)
    }
}

enum N7V5NativeError {
    static func check(_ error: gc_n7v5_error) throws {
        guard error.status != 0 else { return }
        if error.status == 4 { throw CancellationError() }
        var bytes = error.message
        let message = withUnsafePointer(to: &bytes) {
            $0.withMemoryRebound(to: CChar.self, capacity: 256) { String(cString: $0) }
        }
        if error.status == 5 {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(error.system_error),
                          userInfo: [NSLocalizedDescriptionKey: message])
        }
        let code: F5Code = error.status == 1 ? .damagedBundle : error.status == 2 ? .memoryPressure : .numericalStall
        throw F5Failure(code, message)
    }
}
