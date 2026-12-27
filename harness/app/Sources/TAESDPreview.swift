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
    ///
    /// Build 5 fix (the proven Build 4 crash): the buffer is read
    /// at the array's DECLARED element type — both bundled TAESD
    /// models output Float16, and the old code bound the pointer
    /// as Float32, reading up to 2x the buffer (EXC_BAD_ACCESS in
    /// this function, crashlog 2026-12-27). Exactly
    /// count * bytesPerElement bytes are copied out of the
    /// MLMultiArray, converted by TAESDConversion (Exp01Core,
    /// host-tested), and every strided index is bounds-checked
    /// there. An unexpected data type or a short buffer is a nil
    /// (failed preview), never a crash.
    static func cgImage(from array: MLMultiArray) -> CGImage? {
        let shape = array.shape.map { $0.intValue }
        guard shape.count == 4, shape[1] == 3 else { return nil }
        let height = shape[2], width = shape[3]
        let strides = array.strides.map { $0.intValue }
        let elementType: TAESDElementType
        switch array.dataType {
        case .float16: elementType = .float16
        case .float32: elementType = .float32
        case .double: elementType = .float64
        default: return nil
        }
        let byteCount = TAESDConversion.byteCount(
            elementCount: array.count, type: elementType)
        let raw = Data(bytes: array.dataPointer, count: byteCount)
        guard let values = TAESDConversion.values(
                fromBytes: [UInt8](raw), type: elementType,
                count: array.count),
              let bytes = TAESDConversion.rgbaBytes(
                values: values, shape: shape, strides: strides)
        else { return nil }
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
