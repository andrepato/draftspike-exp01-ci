import Foundation

// DraftSpike Experiment 01 — platform-independent core.
// Everything in this file is Foundation-only so it compiles and is
// tested on the Linux host (harness/host-tests) as well as on device:
// the fixed prompt set, the candidate configuration table, the run
// record schema, the preview-cadence decision and the CSV export.
// The experiment's integrity depends on these being exactly as
// EXPERIMENT-01.md specifies — the host tests pin them.

// MARK: - Fixed prompt set (EXPERIMENT-01.md §2 — do not edit mid-run)

public enum PromptSet {
    public static let prompts: [String] = [
        "a red fox sitting in snow, morning light, photograph",
        "portrait of a woman with curly hair smiling, freckles, natural light",
        "a lighthouse on rocky cliffs at sunset, waves",
        "two cats and a dog sitting together on a sofa",
        "a bowl of ramen with steam, chopsticks, restaurant photo",
        "a yellow school bus on a city street",
        "an astronaut riding a horse, digital painting",
        "a wooden sign that says 'OPEN' hanging in a café window",
        "isometric illustration of a small coffee shop, pastel colours",
        "a mountain lake reflecting snowy peaks, landscape photograph",
        "a robot holding a bouquet of flowers, studio lighting",
        "three hot air balloons over green hills at dawn",
    ]
    /// Fixed seeds per prompt (EXPERIMENT-01.md §2).
    public static let seeds: [UInt32] = [101, 202, 303]
    /// Prompts 8 and 12 (1-based) are probes: reported, not gated.
    public static let probeIndices: Set<Int> = [7, 11] // 0-based
}

// MARK: - Candidate configurations (EXPERIMENT-01.md §1 + §3)

public enum SchedulerKind: String, Codable {
    case lcm
    case dpmSolverMultistep
}

public struct CandidateSpec: Equatable {
    public let id: String
    public let modelLabel: String
    /// Baked image size of the converted package (shapes are fixed
    /// at conversion — RESEARCH.md §3).
    public let imageSize: Int
    public var latentSize: Int { imageSize / 8 }
    public let scheduler: SchedulerKind
    public let guidanceScale: Float
    /// Step counts this candidate is tested at (EXPERIMENT-01 §3).
    public let stepOptions: [Int]
    /// TAESD preview package name for this candidate's latent size.
    public var taesdModelName: String { "TAESDDecoder\(imageSize)" }

    public static let all: [CandidateSpec] = [
        CandidateSpec(id: "A1", modelLabel: "SD-Turbo 384 6-bit (published anchor)",
                      imageSize: 384, scheduler: .lcm, guidanceScale: 0.0, stepOptions: [1, 2, 4]),
        CandidateSpec(id: "A2", modelLabel: "SD-Turbo 256 6-bit",
                      imageSize: 256, scheduler: .lcm, guidanceScale: 0.0, stepOptions: [1, 2, 4]),
        CandidateSpec(id: "A3", modelLabel: "SD-Turbo 256 4-bit",
                      imageSize: 256, scheduler: .lcm, guidanceScale: 0.0, stepOptions: [1, 2, 4]),
        CandidateSpec(id: "B1", modelLabel: "Tiny-SD 256 6-bit",
                      imageSize: 256, scheduler: .dpmSolverMultistep, guidanceScale: 7.5, stepOptions: [4, 8, 25]),
        CandidateSpec(id: "B2", modelLabel: "Tiny-SD 256 4-bit",
                      imageSize: 256, scheduler: .dpmSolverMultistep, guidanceScale: 7.5, stepOptions: [4, 8, 25]),
        CandidateSpec(id: "C1", modelLabel: "SD 1.5 LCM (DreamShaper 8 LCM) 512 6-bit",
                      imageSize: 512, scheduler: .lcm, guidanceScale: 1.5, stepOptions: [4, 8]),
    ]

    public static func named(_ id: String) -> CandidateSpec? {
        all.first { $0.id == id }
    }
}

/// One cell of the experiment matrix: candidate × step count.
/// A cell is 12 prompts × 3 seeds = 36 runs.
public struct CellSpec: Equatable, Hashable {
    public let candidateID: String
    public let steps: Int
    public var label: String { "\(candidateID)-\(steps)steps" }
    public static func cells(for spec: CandidateSpec) -> [CellSpec] {
        spec.stepOptions.map { CellSpec(candidateID: spec.id, steps: $0) }
    }
}

// MARK: - Run record (EXPERIMENT-01.md §4 — every cell, every run)

public struct RunRecord: Codable, Equatable {
    public var candidateID: String
    public var cellLabel: String
    public var promptIndex: Int          // 0-based into PromptSet.prompts
    public var prompt: String
    public var seed: UInt32
    public var steps: Int
    /// "cold" = first run of the cell (includes any ANE compile still
    /// outstanding), "warm" = subsequent runs. Never blended (§4.2).
    public var runKind: String
    /// Tap → first preview frame decoded & displayed, ms. -1 = no
    /// preview was produced (recorded honestly, fails the cell).
    public var ttfpMs: Double
    /// Per-step wall times from the pipeline progress callbacks, ms.
    public var stepTimesMs: [Double]
    /// TAESD decode time for each preview actually decoded, ms.
    public var taesdDecodeTimesMs: [Double]
    /// Previews decoded vs steps elapsed (cadence actually achieved).
    public var previewsDecoded: Int
    /// Final VAE decode time (last progress callback → return), ms.
    public var finalDecodeMs: Double
    /// Total run wall time, ms.
    public var totalMs: Double
    /// Peak phys_footprint during the run, bytes. -1 = unavailable.
    public var peakFootprintBytes: Int64
    /// Thermal states sampled during the run, "secondsInState" summary
    /// e.g. "nominal:1.5,fair:0.5" — full timeline in the JSON record.
    public var thermalSummary: String
    /// True if the run produced a final image.
    public var producedImage: Bool
    /// Failure description; empty on success. A jetsam kill leaves no
    /// record at all — the cell runner detects the missing record on
    /// relaunch and writes a "killed" row (see RunRecorder).
    public var failure: String

    public static let csvHeader = [
        "candidate", "cell", "prompt_index", "prompt", "seed", "steps",
        "run_kind", "ttfp_ms", "step_times_ms", "taesd_decode_ms",
        "previews_decoded", "final_decode_ms", "total_ms",
        "peak_footprint_bytes", "thermal", "produced_image", "failure",
    ].joined(separator: ",")

    public func csvRow() -> String {
        func esc(_ s: String) -> String {
            if s.contains(",") || s.contains("\"") || s.contains("\n") {
                return "\"" + s.replacingOccurrences(of: "\"", with: "\"\"") + "\""
            }
            return s
        }
        func nums(_ v: [Double]) -> String {
            v.map { String(format: "%.1f", $0) }.joined(separator: ";")
        }
        return [
            candidateID, cellLabel, String(promptIndex), esc(prompt),
            String(seed), String(steps), runKind,
            String(format: "%.1f", ttfpMs), nums(stepTimesMs),
            nums(taesdDecodeTimesMs), String(previewsDecoded),
            String(format: "%.1f", finalDecodeMs),
            String(format: "%.1f", totalMs),
            String(peakFootprintBytes), esc(thermalSummary),
            producedImage ? "1" : "0", esc(failure),
        ].joined(separator: ",")
    }
}

// MARK: - Statistics (medians are the reported figures, §4)

public enum Stats {
    public static func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let s = values.sorted()
        let mid = s.count / 2
        return s.count % 2 == 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2
    }
    public static func mean(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        return values.reduce(0, +) / Double(values.count)
    }
}

// MARK: - Preview cadence (RESEARCH.md §4.1, spec unknown #3)
//
// TAESD decode runs after every step UNLESS a step lands too soon
// after the previous preview — then that step's preview is skipped
// (cadence falls to every-2-steps automatically). The decision is
// pure and host-tested so the on-device behaviour is pinned.

public struct PreviewCadence {
    public let minIntervalMs: Double
    public private(set) var lastPreviewAtMs: Double?
    public init(minIntervalMs: Double = 80) {
        self.minIntervalMs = minIntervalMs
    }
    public mutating func shouldDecode(nowMs: Double) -> Bool {
        if let last = lastPreviewAtMs, nowMs - last < minIntervalMs {
            return false
        }
        lastPreviewAtMs = nowMs
        return true
    }
}

// MARK: - Thermal timeline summary

public enum ThermalSummary {
    /// ["nominal","nominal","fair"] -> "nominal:2,fair:1" (sample counts)
    public static func summarize(_ samples: [String]) -> String {
        var counts: [String: Int] = [:]
        var order: [String] = []
        for s in samples {
            if counts[s] == nil { order.append(s) }
            counts[s, default: 0] += 1
        }
        return order.map { "\($0):\(counts[$0] ?? 0)" }.joined(separator: ",")
    }
}
