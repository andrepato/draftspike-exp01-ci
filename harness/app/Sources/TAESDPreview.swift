import Foundation
import CoreML

/// TAESD preview decoder (device side).
///
/// Loads the converted TAESDDecoder<px>.mlmodelc that the conversion
/// pipeline places inside a candidate package folder, and decodes a
/// raw latent (NO 0.18215 VAE scale factor — TAESD's first layer
/// clamps; RESEARCH.md §4.1) to a CGImage. Input name "latent",
/// output name "image", values in [-1, 1], shape [1, 3, H*8, W*8]
/// (see conversion/scripts/convert_taesd.py).
final class TAESDPreviewDecoder {
    private let model: MLModel

    init?(packageURL: URL, modelName: String) {
        let url = packageURL.appendingPathComponent("\(modelName).mlmodelc")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        guard let model = try? MLModel(contentsOf: url, configuration: config) else { return nil }
        self.model = model
    }

    /// Decode one latent shaped array; returns the image and the
    /// prediction wall time in milliseconds (the figure Experiment 01
    /// §4.4 exists to measure).
    func decode(latent: MLShapedArray<Float32>) -> (image: CGImage, ms: Double)? {
        let start = Date()
        guard let input = try? MLDictionaryFeatureProvider(
            dictionary: ["latent": MLMultiArray(latent)]),
              let result = try? model.prediction(from: input),
              let out = result.featureValue(for: "image")?.multiArrayValue else {
            return nil
        }
        let ms = Date().timeIntervalSince(start) * 1000
        guard let image = Self.cgImage(from: out) else { return nil }
        return (image, ms)
    }

    /// [1,3,H,W] float in [-1,1] -> CGImage (RGB, 8-bit).
    static func cgImage(from array: MLMultiArray) -> CGImage? {
        let shape = array.shape.map { $0.intValue }
        guard shape.count == 4, shape[1] == 3 else { return nil }
        let height = shape[2], width = shape[3]
        let strides = array.strides.map { $0.intValue }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        // MLMultiArray strides are in elements; dataPointer is the
        // base of the (possibly non-contiguous) float32 buffer.
        let base = array.dataPointer.bindMemory(
            to: Float32.self, capacity: array.count)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                for c in 0..<3 {
                    let idx = c * strides[1] + y * strides[2] + x * strides[3]
                    let v = (base[idx] + 1) * 0.5
                    bytes[o + c] = UInt8(max(0, min(255, (v * 255).rounded())))
                }
                bytes[o + 3] = 255
            }
        }
        let data = Data(bytes)
        guard let provider = CGDataProvider(data: data as CFData),
              let image = CGImage(
                width: width, height: height,
                bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                provider: provider, decode: nil,
                shouldInterpolate: false, intent: .defaultIntent) else { return nil }
        return image
    }
}
