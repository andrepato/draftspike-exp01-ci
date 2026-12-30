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
        // A3 REASSIGNED 2026-12-30 (André): was "SD-Turbo 256
        // 4-bit" in the original §1 table — that slot was never
        // converted. A3 is now LCM SD 1.5 at 512², 6-bit, batch-1 —
        // the §3 LCM configuration (steps {4, 8}, guidance 1.5)
        // previously only carried by the C1 control, but on the
        // A-family batch-1 contract and with SPLIT_EINSUM_V2.
        // Checkpoint: Lykon/dreamshaper-8-lcm @ 4645d8bc (the
        // brief's latent-consistency/lcm-sd1.5 does not exist —
        // HF 401; DreamShaper 8 LCM was specified by the Claude +
        // Codex reviewer POVs of 2026-12-30). Its UNet has
        // time_cond_proj_dim = null → guidance is real CFG,
        // exercised by the pipeline's serial batch-1 path.
        CandidateSpec(id: "A3", modelLabel: "LCM SD 1.5 512 6-bit",
                      imageSize: 512, scheduler: .lcm, guidanceScale: 1.5, stepOptions: [4, 8]),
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

// MARK: - LCM reference schedule (diffusers 0.30.2 — audit 2026-12-30)

/// The LCM inference timestep schedule exactly as the reference
/// implementation computes it (diffusers 0.30.2,
/// LCMScheduler.set_timesteps, standard path):
///   origin grid  i * (train / original) - 1  for i in 1...original,
///   reversed, then indices floor(linspace(0, original, steps,
///   endpoint: false)) into the reversed grid.
/// `original` is the scheduler's original_inference_steps — 50 in
/// the LCMScheduler default AND in lcm-sd1.5's shipped scheduler
/// config (the Mac-side verify records the effective config in
/// verify-report.json; the A3 run's report confirms 50).
///
/// Build 9 audit finding: the vendored Swift LCMScheduler
/// implements this algorithm faithfully, but the SD pipeline's
/// call site passed originalStepCount = the inference step count
/// itself, degenerating the grid (4 steps -> [999, 749, 499, 249]
/// instead of [999, 759, 499, 259]). Builds 4–8 therefore ran A1/A2
/// 4-step cells (and the demo) on the degenerate schedule; 1- and
/// 2-step schedules coincide with the reference either way. The
/// call site now uses the default (50), like the XL pipeline in
/// the same fork always did. This pure function pins the reference
/// values so the host tests catch any future drift.
public enum LCMSchedule {
    public static func timesteps(stepCount: Int,
                                 originalStepCount: Int = 50,
                                 trainStepCount: Int = 1000) -> [Int] {
        guard stepCount > 0, originalStepCount > 0 else { return [] }
        let ratio = trainStepCount / originalStepCount
        let origin = (1...originalStepCount).map { $0 * ratio - 1 }
        let reversed = Array(origin.reversed())
        return (0..<stepCount).map { i in
            reversed[Int(Double(i) * Double(originalStepCount)
                            / Double(stepCount))]
        }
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
    /// Build 6: staged-load breakdown, set on "load" records only
    /// (-1 / "" on ordinary run records). Stage 1 = text encoder +
    /// UNet + TAESD loaded in parallel → ready to generate; stage 2
    /// = VAE decoder (+ optional encoder/control/safety) loaded in
    /// the background. totalMs stays the whole-load wall time
    /// (load start → stage 2 settled), so Build 5's ~70 s figure
    /// and Build 6's are directly comparable.
    public var loadStage1Ms: Double = -1
    public var loadStage2Ms: Double = -1
    /// Per-component load durations, "TextEncoder=…;UNet=…;…", ms,
    /// in LoadPlan order (LoadTimingBook.formatted()).
    public var loadComponentMs: String = ""
    /// LEGACY (Build 7, retained by Build 8): the GPU-first
    /// bridge's load-start → GPU-ready figure. Build 8 removed
    /// the bridge, so nothing writes this any more — every Build 8
    /// record carries the default -1. The field, its JSON key and
    /// its runs.csv column (load_gpu_ready_ms) are KEPT so Build 7
    /// records on André's phone round-trip losslessly and no CSV
    /// column ever moves. Do not reuse it for a new meaning.
    public var loadGpuReadyMs: Double = -1
    /// Build 7: true when this load ran on a genuine first launch
    /// — no prior runs/store existed when the app started (fresh
    /// install). A delete + reinstall test produces a provably
    /// cold row; an update launch never does.
    public var loadCold: Bool = false

    // Explicit memberwise initializer (parameter order = property
    // order, as every call site already uses). It must be written
    // out because the custom Decodable init below suppresses the
    // synthesized memberwise one.
    public init(candidateID: String, cellLabel: String,
                promptIndex: Int, prompt: String, seed: UInt32,
                steps: Int, runKind: String, ttfpMs: Double,
                stepTimesMs: [Double], taesdDecodeTimesMs: [Double],
                previewsDecoded: Int, finalDecodeMs: Double,
                totalMs: Double, peakFootprintBytes: Int64,
                thermalSummary: String, producedImage: Bool,
                failure: String,
                loadStage1Ms: Double = -1, loadStage2Ms: Double = -1,
                loadComponentMs: String = "",
                loadGpuReadyMs: Double = -1, loadCold: Bool = false) {
        self.candidateID = candidateID
        self.cellLabel = cellLabel
        self.promptIndex = promptIndex
        self.prompt = prompt
        self.seed = seed
        self.steps = steps
        self.runKind = runKind
        self.ttfpMs = ttfpMs
        self.stepTimesMs = stepTimesMs
        self.taesdDecodeTimesMs = taesdDecodeTimesMs
        self.previewsDecoded = previewsDecoded
        self.finalDecodeMs = finalDecodeMs
        self.totalMs = totalMs
        self.peakFootprintBytes = peakFootprintBytes
        self.thermalSummary = thermalSummary
        self.producedImage = producedImage
        self.failure = failure
        self.loadStage1Ms = loadStage1Ms
        self.loadStage2Ms = loadStage2Ms
        self.loadComponentMs = loadComponentMs
        self.loadGpuReadyMs = loadGpuReadyMs
        self.loadCold = loadCold
    }

    // Backward-compatible decoding: runs.json written by Builds
    // 1–5 has no loadStage*/loadComponentMs keys, and Build 6's
    // has no loadGpuReadyMs/loadCold. The synthesized decoder
    // would fail the WHOLE file on the missing keys and
    // RunRecorder would silently drop every prior record, so the
    // new keys decode as their defaults when absent. (encode(to:)
    // stays synthesized — it writes all keys, new ones included.)
    private enum CodingKeys: String, CodingKey {
        case candidateID, cellLabel, promptIndex, prompt, seed, steps,
             runKind, ttfpMs, stepTimesMs, taesdDecodeTimesMs,
             previewsDecoded, finalDecodeMs, totalMs,
             peakFootprintBytes, thermalSummary, producedImage,
             failure, loadStage1Ms, loadStage2Ms, loadComponentMs,
             loadGpuReadyMs, loadCold
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        candidateID = try c.decode(String.self, forKey: .candidateID)
        cellLabel = try c.decode(String.self, forKey: .cellLabel)
        promptIndex = try c.decode(Int.self, forKey: .promptIndex)
        prompt = try c.decode(String.self, forKey: .prompt)
        seed = try c.decode(UInt32.self, forKey: .seed)
        steps = try c.decode(Int.self, forKey: .steps)
        runKind = try c.decode(String.self, forKey: .runKind)
        ttfpMs = try c.decode(Double.self, forKey: .ttfpMs)
        stepTimesMs = try c.decode([Double].self, forKey: .stepTimesMs)
        taesdDecodeTimesMs = try c.decode([Double].self, forKey: .taesdDecodeTimesMs)
        previewsDecoded = try c.decode(Int.self, forKey: .previewsDecoded)
        finalDecodeMs = try c.decode(Double.self, forKey: .finalDecodeMs)
        totalMs = try c.decode(Double.self, forKey: .totalMs)
        peakFootprintBytes = try c.decode(Int64.self, forKey: .peakFootprintBytes)
        thermalSummary = try c.decode(String.self, forKey: .thermalSummary)
        producedImage = try c.decode(Bool.self, forKey: .producedImage)
        failure = try c.decode(String.self, forKey: .failure)
        loadStage1Ms = try c.decodeIfPresent(Double.self, forKey: .loadStage1Ms) ?? -1
        loadStage2Ms = try c.decodeIfPresent(Double.self, forKey: .loadStage2Ms) ?? -1
        loadComponentMs = try c.decodeIfPresent(String.self, forKey: .loadComponentMs) ?? ""
        loadGpuReadyMs = try c.decodeIfPresent(Double.self, forKey: .loadGpuReadyMs) ?? -1
        loadCold = try c.decodeIfPresent(Bool.self, forKey: .loadCold) ?? false
    }

    public static let csvHeader = [
        "candidate", "cell", "prompt_index", "prompt", "seed", "steps",
        "run_kind", "ttfp_ms", "step_times_ms", "taesd_decode_ms",
        "previews_decoded", "final_decode_ms", "total_ms",
        "peak_footprint_bytes", "thermal", "produced_image", "failure",
        // Build 6: appended at the END — the 17 Build 1–5 columns
        // keep their positions, so old readers/parsers are unaffected.
        "load_stage1_ms", "load_stage2_ms", "load_components_ms",
        // Build 7: appended after Build 6's — same rule.
        "load_gpu_ready_ms", "load_cold",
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
            String(format: "%.1f", loadStage1Ms),
            String(format: "%.1f", loadStage2Ms),
            esc(loadComponentMs),
            String(format: "%.1f", loadGpuReadyMs),
            loadCold ? "1" : "0",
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

// MARK: - Results export (Build 7: per-file shares, NO zip)
//
// Builds 1–6 exported the whole results folder as one zip. André
// rejected that (2026-12-27): the generated PNGs bloat the archive
// past the 25 MB chat upload limit, and he had to unzip it in
// Files and pick the files out by hand. Build 7 removes the zip
// entirely — the UI shares the two text artifacts INDIVIDUALLY:
// runs.csv and cell-log.txt, each a few KB, directly uploadable.
// What remains here is the results-existence gate (also used for
// cold-launch detection) and the per-file availability check the
// share buttons consult, so a tap on an empty file produces an
// honest message instead of a share sheet with nothing in it.

public enum ResultsExporter {

    // MARK: Discovery

    /// Every regular file under the results folder, as (path
    /// relative to the folder, absolute URL), sorted by relative
    /// path so archives are deterministic.
    public static func collectFiles(resultsURL: URL) -> [(relativePath: String, url: URL)] {
        let fm = FileManager.default
        guard let en = fm.enumerator(at: resultsURL,
                                     includingPropertiesForKeys: [.isRegularFileKey]) else { return [] }
        let base = resultsURL.standardizedFileURL.path
        var out: [(relativePath: String, url: URL)] = []
        for case let f as URL in en {
            if ((try? f.resourceValues(forKeys: [.isRegularFileKey]))?.isRegularFile ?? false) {
                let rel = String(f.standardizedFileURL.path.dropFirst(base.count + 1))
                out.append((relativePath: rel, url: f))
            }
        }
        return out.sorted { $0.relativePath < $1.relativePath }
    }

    /// "Results exist" = at least one recorded run in runs.json, or
    /// at least one PNG on disk, or a non-empty cell-log.txt.
    /// Build 4: the log counts on its own — a crash during pipeline
    /// load (Build 3's failure mode) writes ONLY the log, and
    /// refusing to export it left André with zero evidence.
    public static func hasResults(resultsURL: URL) -> Bool {
        let runsJSON = resultsURL.appendingPathComponent("runs.json")
        if let data = try? Data(contentsOf: runsJSON),
           let records = try? JSONDecoder().decode([RunRecord].self, from: data),
           !records.isEmpty {
            return true
        }
        if collectFiles(resultsURL: resultsURL).contains(where: { $0.relativePath.hasSuffix(".png") }) {
            return true
        }
        let logURL = resultsURL.appendingPathComponent("cell-log.txt")
        if let attrs = try? FileManager.default.attributesOfItem(atPath: logURL.path),
           let size = attrs[.size] as? NSNumber, size.intValue > 0 {
            return true
        }
        return false
    }
}

// MARK: - Per-file export (Build 7)
//
// The two artifacts André actually sends back, shared one at a
// time from the Results section. The files live at fixed names
// under the results folder and are shared in place (the share
// sheet reads them at share time; runs.csv is rewritten atomically
// per append, so a share always picks up a complete file).

public enum ResultsFile: String, CaseIterable, Equatable {
    case runsCSV
    case cellLog

    /// On-disk name under the results folder.
    public var fileName: String {
        switch self {
        case .runsCSV: return "runs.csv"
        case .cellLog: return "cell-log.txt"
        }
    }

    /// Button/label wording.
    public var displayName: String {
        switch self {
        case .runsCSV: return "runs.csv"
        case .cellLog: return "cell-log.txt"
        }
    }
}

public enum ResultsFiles {
    /// The file to share, when it exists AND is non-empty. A
    /// missing or empty file returns nil so the UI can say exactly
    /// that instead of presenting an empty share — every export
    /// tap confirms visibly (André's diagnostics rule).
    public static func availableFile(resultsURL: URL,
                                     _ file: ResultsFile) -> (url: URL, bytes: Int64)? {
        let url = resultsURL.appendingPathComponent(file.fileName)
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
              let size = attrs[.size] as? NSNumber, size.intValue > 0
        else { return nil }
        return (url, size.int64Value)
    }
}

// MARK: - Cold-launch detection (Build 7)
//
// load_cold on the LOAD record must be honest: a launch is a
// genuine first launch only when the results store held NOTHING
// when the app started — no prior records/log/images (an update
// launch always has them) and no leftover marker from a previous
// process (a first load that was killed leaves a marker + log, so
// its relaunch is NOT cold either). RunRecorder evaluates this in
// init, BEFORE its recovery appends write anything new.

public enum ColdLaunch {
    public static func isCold(priorResultsExist: Bool, priorMarkerExisted: Bool) -> Bool {
        !priorResultsExist && !priorMarkerExisted
    }
}

// MARK: - Package discovery (bundled in place, no first-launch copy)
//
// The TestFlight build ships candidate packages INSIDE the app bundle
// (BundledPackages/<CandidateID>/…, injected at prepare time — they
// are far too big for git). Build 2 copied them into Documents on
// first launch, doubling the footprint to ~4.3 GB and freezing the
// first screen while it copied. Discovery now reads bundled packages
// in place: the pipeline loads .mlmodelc folders from the bundle URL
// directly, so install footprint is the bundle alone (~2.15 GB) and
// first launch does no copying at all. A package imported into
// Documents/packages/<ID> still wins over the bundled one with the
// same ID (the override path for testing a different conversion).
// Foundation-only, like the exporter, so the host tests pin it.

public enum PackageDiscovery {

    /// Files a complete candidate package must contain.
    public static let requiredFiles = ["Unet.mlmodelc", "TextEncoder.mlmodelc",
                                       "VAEDecoder.mlmodelc", "vocab.json",
                                       "merges.txt"]

    public struct Found: Equatable {
        public let spec: CandidateSpec
        public let url: URL
        public let totalBytes: Int64
        public let hasTAESD: Bool
        /// True when this package is read in place from the app
        /// bundle; false for a Documents import.
        public let isBundled: Bool
    }

    /// Scan `documentsRoot` (imports, wins on ID clash) and
    /// `bundledRoot` (in-bundle, read in place), returning complete
    /// packages sorted by candidate ID. Incomplete folders and
    /// unknown IDs are ignored in both roots. Nothing is copied.
    public static func discover(documentsRoot: URL,
                                bundledRoot: URL?) -> [Found] {
        var byID: [String: Found] = [:]
        if let bundledRoot {
            for found in scan(root: bundledRoot, isBundled: true) {
                byID[found.spec.id] = found
            }
        }
        for found in scan(root: documentsRoot, isBundled: false) {
            byID[found.spec.id] = found
        }
        return byID.values.sorted { $0.spec.id < $1.spec.id }
    }

    private static func scan(root: URL, isBundled: Bool) -> [Found] {
        let fm = FileManager.default
        let dirs = (try? fm.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey])) ?? []
        var found: [Found] = []
        for dir in dirs {
            guard let spec = CandidateSpec.named(dir.lastPathComponent),
                  (try? dir.resourceValues(forKeys: [.isDirectoryKey]))?
                    .isDirectory ?? false,
                  requiredFiles.allSatisfy({
                      fm.fileExists(atPath: dir.appendingPathComponent($0).path)
                  }) else { continue }
            var bytes: Int64 = 0
            if let en = fm.enumerator(at: dir,
                                      includingPropertiesForKeys: [.fileSizeKey]) {
                for case let f as URL in en {
                    bytes += Int64((try? f.resourceValues(
                        forKeys: [.fileSizeKey]))?.fileSize ?? 0)
                }
            }
            let taesd = fm.fileExists(atPath: dir.appendingPathComponent(
                "\(spec.taesdModelName).mlmodelc").path)
            found.append(Found(spec: spec, url: dir, totalBytes: bytes,
                               hasTAESD: taesd, isBundled: isBundled))
        }
        return found
    }
}

// MARK: - Load-in-progress marker (Build 4)
//
// Build 3's crash left no evidence: the killed-run marker is only
// written after a run starts, but the crash happened during
// pipeline loadResources(), before any run. Build 4 writes this
// marker (and flushes it) BEFORE loadResources() and clears it
// after success. A leftover marker at launch = the process died
// during load (jetsam during ANE compile is the prime suspect) —
// recovered as a "killed-load" record, and pre-warm is NOT
// auto-retried, so a load jetsam cannot crash-loop the app.
// Foundation-only here so the host tests pin the schema; the file
// handling lives in RunRecorder.

public struct LoadMarker: Codable, Equatable {
    public var candidateID: String
    /// ISO-8601 timestamp of load start.
    public var startedAt: String
    /// phys_footprint sampled immediately before load, bytes.
    /// -1 = unavailable.
    public var footprintBeforeBytes: Int64

    public init(candidateID: String, startedAt: String, footprintBeforeBytes: Int64) {
        self.candidateID = candidateID
        self.startedAt = startedAt
        self.footprintBeforeBytes = footprintBeforeBytes
    }

    // Build 8: the bridge's marker `phase` key is gone with the
    // bridge. Synthesized Codable ignores unknown keys, so a
    // leftover Build 7 marker (which carries "phase": "gpu"/"ane")
    // still decodes here and gets the standard killed-load
    // treatment — the Build 4–6 behaviour for ANY leftover marker
    // (record appended, no auto-retry, manual Retry only).

    public func encoded() -> Data? { try? JSONEncoder().encode(self) }

    public static func decoded(from data: Data) -> LoadMarker? {
        try? JSONDecoder().decode(LoadMarker.self, from: data)
    }

    /// The record appended when a leftover marker is recovered.
    public func killedLoadRecord() -> RunRecord {
        RunRecord(
            candidateID: candidateID, cellLabel: "LOAD-\(candidateID)",
            promptIndex: -1, prompt: "", seed: 0, steps: 0,
            runKind: "killed-load", ttfpMs: -1, stepTimesMs: [],
            taesdDecodeTimesMs: [], previewsDecoded: 0, finalDecodeMs: 0,
            totalMs: 0, peakFootprintBytes: footprintBeforeBytes,
            thermalSummary: "", producedImage: false,
            failure: "killed during pipeline load (load-in-progress marker "
                + "left at relaunch; jetsam during loadResources/ANE compile "
                + "suspected) — candidate \(candidateID) load started \(startedAt), "
                + "footprint before load \(footprintBeforeBytes) bytes")
    }
}

// MARK: - Staged parallel load plan (Build 6)
//
// Build 5's warm-up loaded text encoder → UNet → VAE strictly
// sequentially through the vendored loadResources(): ~70 s on
// André's iPhone 13 before the app was ready. Build 6 loads in
// two stages, components in PARALLEL within a stage:
//
//   Stage 1 (app reports ready-to-generate when it lands):
//     text encoder + UNet (+ TAESD preview decoder, loaded by the
//     harness alongside) — everything generation needs to START.
//   Stage 2 (background, starts the moment stage 1 lands):
//     VAE decoder (+ VAE encoder / ControlNet / safety checker
//     when a package carries them). The VAE is only used at final
//     decode; a Generate tapped before stage 2 lands WAITS for it
//     (the decoder's ManagedMLModel serialises the wait) — it
//     never fails for a not-yet-loaded VAE.
//
// Concurrency limit, deliberate: stage 1 runs at most the two big
// pipeline models (305 MB text encoder + 623 MB UNet on disk)
// plus the 2.5 MB TAESD concurrently — the VAE's load transient
// does NOT stack onto stage 1's peak, which is the peak that
// matters on the 4 GB iPhone 13. The LoadFootprintSampler still
// records the true peak across both stages in the load record.
//
// The policy lives here, Foundation-only, so the host tests pin
// it; the vendored pipeline's loadStage1Resources() /
// loadStage2Resources() implement exactly this split, and the
// harness adds TAESD to stage 1 per stage1(hasTAESD:).

public enum LoadComponent: String, Equatable, CaseIterable {
    case textEncoder, unet, taesd, vaeDecoder, vaeEncoder, controlNet, safetyChecker

    /// Display/record label — identical to the names the vendored
    /// pipeline reports in its load callbacks.
    public var label: String {
        switch self {
        case .textEncoder: return "TextEncoder"
        case .unet: return "UNet"
        case .taesd: return "TAESD"
        case .vaeDecoder: return "VAEDecoder"
        case .vaeEncoder: return "VAEEncoder"
        case .controlNet: return "ControlNet"
        case .safetyChecker: return "SafetyChecker"
        }
    }

    public static func fromVendoredName(_ name: String) -> LoadComponent? {
        allCases.first { $0.label == name }
    }

    /// Canonical order for records/logs: stage 1 first, then
    /// stage 2, each in plan order.
    public static let canonicalOrder: [LoadComponent] = [
        .textEncoder, .unet, .taesd, .vaeDecoder, .vaeEncoder,
        .controlNet, .safetyChecker,
    ]
}

public enum LoadPlan {
    /// Stage 1: everything needed to START generating.
    public static func stage1(hasTAESD: Bool) -> [LoadComponent] {
        var components: [LoadComponent] = [.textEncoder, .unet]
        if hasTAESD { components.append(.taesd) }
        return components
    }

    /// Stage 2: the final-decode path plus optional components a
    /// package may carry. The VAE decoder always exists (package
    /// discovery requires it); the rest follow the package.
    public static func stage2(hasVAEEncoder: Bool,
                              hasControlNet: Bool,
                              hasSafetyChecker: Bool) -> [LoadComponent] {
        var components: [LoadComponent] = [.vaeDecoder]
        if hasVAEEncoder { components.append(.vaeEncoder) }
        if hasControlNet { components.append(.controlNet) }
        if hasSafetyChecker { components.append(.safetyChecker) }
        return components
    }
}

/// Thread-safe collector for per-component load durations. The
/// parallel loader reports from arbitrary threads (the vendored
/// callback contract), so every access is lock-guarded; the host
/// tests hammer it concurrently. Last write wins per component —
/// a component is loaded once per load, so a duplicate report
/// would be a re-measure, not a second load.
public final class LoadTimingBook {
    private var entries: [LoadComponent: Double] = [:]
    private let lock = NSLock()

    public init() {}

    public func record(_ component: LoadComponent, ms: Double) {
        lock.lock(); entries[component] = ms; lock.unlock()
    }

    public func ms(for component: LoadComponent) -> Double? {
        lock.lock(); defer { lock.unlock() }
        return entries[component]
    }

    /// Components recorded so far, in canonical (plan) order.
    public var recordedComponents: [LoadComponent] {
        lock.lock(); defer { lock.unlock() }
        return LoadComponent.canonicalOrder.filter { entries[$0] != nil }
    }

    /// Sum of the recorded component durations. For a parallel
    /// stage this EXCEEDS the stage wall time — the difference is
    /// the overlap the parallel load bought.
    public func sumMs() -> Double {
        lock.lock(); defer { lock.unlock() }
        return entries.values.reduce(0, +)
    }

    /// "TextEncoder=…;UNet=…;TAESD=…;VAEDecoder=…" (ms, 1 decimal),
    /// canonical order — the load_components_ms CSV field.
    public func formatted() -> String {
        lock.lock(); defer { lock.unlock() }
        return LoadComponent.canonicalOrder.compactMap { component in
            entries[component].map {
                "\(component.label)=\(String(format: "%.1f", $0))"
            }
        }.joined(separator: ";")
    }
}

// MARK: - Seeded noise + progressive sharpness (Build 4 demo)
//
// The frontier zero-wait experience (Grok Imagine / Draw Things):
// the instant Generate is tapped, the canvas shows SOMETHING — a
// seeded-noise frame — which then sharpens step by step into the
// final image. The noise bytes are a pure function of the run's
// seed (xorshift32), so the frame André sees first is reproducible
// from the recorded seed; the blur schedule is a pure function of
// (step, totalSteps) so the noise → defined progression is pinned.

public enum SeededNoise {
    /// Deterministic pseudo-random bytes (xorshift32). Same seed →
    /// same bytes, on every platform, forever.
    public static func bytes(seed: UInt32, count: Int) -> [UInt8] {
        guard count > 0 else { return [] }
        var state: UInt32 = seed == 0 ? 0x9E3779B9 : seed
        var out: [UInt8] = []
        out.reserveCapacity(count)
        while out.count < count {
            state ^= state << 13
            state ^= state >> 17
            state ^= state << 5
            out.append(UInt8(truncatingIfNeeded: state >> 24))
            out.append(UInt8(truncatingIfNeeded: state >> 16))
            out.append(UInt8(truncatingIfNeeded: state >> 8))
            out.append(UInt8(truncatingIfNeeded: state))
        }
        return Array(out.prefix(count))
    }
}

public enum ProgressiveSharpness {
    /// Blur radius for the canvas display. Step 0 is the raw noise
    /// frame (max blur); each TAESD preview step cuts it; the final
    /// VAE image is shown at 0 (handled by the caller).
    public static let maxBlur: Double = 16
    public static func blurRadius(step: Int, totalSteps: Int) -> Double {
        guard totalSteps > 0 else { return 0 }
        let clamped = min(max(step, 0), totalSteps)
        return maxBlur * Double(totalSteps - clamped + 1) / Double(totalSteps + 1)
    }
}

// MARK: - TAESD pixel conversion (Build 5 — the proven crash fix)
//
// Build 4's TAESDPreviewDecoder.cgImage bound the TAESD model's
// MLMultiArray output as Float32 unconditionally. Both bundled
// TAESD models declare a Float16 output (A1: 1x3x384x384, A2:
// 1x3x256x256), so the Float32 bind read up to 2x the buffer the
// model produced — EXC_BAD_ACCESS on the first preview decode of
// André's first Build 4 demo run (crashlog 2026-12-27,
// symbolicated to TAESDPreviewDecoder.cgImage(from:)).
//
// The conversion now lives here, Foundation-only, driven by the
// array's DECLARED element type: bytes are consumed at the
// declared element size, an undersized buffer is a nil (never a
// read past it), and every strided index is bounds-checked
// against the element count.

public enum TAESDElementType: Equatable {
    case float16, float32, float64

    public var bytesPerElement: Int {
        switch self {
        case .float16: return 2
        case .float32: return 4
        case .float64: return 8
        }
    }
}

public enum TAESDConversion {
    /// Bytes a reader may touch for `count` elements of `type` —
    /// the ONLY byte count a correct reader ever needs.
    public static func byteCount(elementCount: Int, type: TAESDElementType) -> Int {
        elementCount * type.bytesPerElement
    }

    /// IEEE 754 half -> single. Exact for every half value
    /// (scaling by powers of two; subnormals included).
    public static func float16ToFloat32(_ bits: UInt16) -> Float32 {
        let negative = (bits & 0x8000) != 0
        let exponent = Int((bits >> 10) & 0x1F)
        let fraction = bits & 0x03FF
        let magnitude: Float32
        if exponent == 0x1F {
            magnitude = fraction == 0 ? .infinity : .nan
        } else if exponent == 0 {
            // Subnormal (or zero): value = fraction * 2^-24.
            magnitude = Float32(fraction) * Float32(sign: .plus, exponent: -24, significand: 1)
        } else {
            // (1 + fraction/1024) * 2^(exponent-15)
            let significand = 1 + Float32(fraction) / 1024
            magnitude = significand * Float32(sign: .plus, exponent: exponent - 15, significand: 1)
        }
        return negative ? -magnitude : magnitude
    }

    /// Decode `count` elements from raw little-endian bytes at the
    /// declared element size. Returns nil when the buffer holds
    /// fewer bytes than count * bytesPerElement — the caller must
    /// never read past the buffer the model actually produced.
    public static func values(fromBytes bytes: [UInt8],
                              type: TAESDElementType,
                              count: Int) -> [Float32]? {
        guard count >= 0,
              bytes.count >= byteCount(elementCount: count, type: type)
        else { return nil }
        var out: [Float32] = []
        out.reserveCapacity(count)
        switch type {
        case .float16:
            for i in 0..<count {
                let bits = UInt16(bytes[2 * i])
                    | (UInt16(bytes[2 * i + 1]) << 8)
                out.append(float16ToFloat32(bits))
            }
        case .float32:
            for i in 0..<count {
                let bits = UInt32(bytes[4 * i])
                    | (UInt32(bytes[4 * i + 1]) << 8)
                    | (UInt32(bytes[4 * i + 2]) << 16)
                    | (UInt32(bytes[4 * i + 3]) << 24)
                out.append(Float32(bitPattern: bits))
            }
        case .float64:
            for i in 0..<count {
                var bits: UInt64 = 0
                for b in 0..<8 { bits |= UInt64(bytes[8 * i + b]) << (8 * b) }
                out.append(Float32(Float64(bitPattern: bits)))
            }
        }
        return out
    }

    /// [1,3,H,W] values in [-1,1] -> RGBA bytes, indexing through
    /// the array's element strides with every index bounds-checked
    /// against values.count. nil on any out-of-range index or a
    /// bad shape — a malformed array is a failed preview, never a
    /// crash.
    public static func rgbaBytes(values: [Float32],
                                 shape: [Int],
                                 strides: [Int]) -> [UInt8]? {
        guard shape.count == 4, shape[1] == 3, strides.count == 4
        else { return nil }
        let height = shape[2], width = shape[3]
        guard width > 0, height > 0 else { return nil }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let o = (y * width + x) * 4
                for c in 0..<3 {
                    let idx = c * strides[1] + y * strides[2] + x * strides[3]
                    guard idx >= 0, idx < values.count else { return nil }
                    let v = (values[idx] + 1) * 0.5
                    bytes[o + c] = UInt8(max(0, min(255, (v * 255).rounded())))
                }
                bytes[o + 3] = 255
            }
        }
        return bytes
    }
}

// MARK: - (removed in Build 8) GPU-first bridge
//
// Build 7's BridgeStateMachine / BridgePhase / BridgeEvent /
// PipelineKind lived here. Build 8 removes the bridge ENTIRELY
// (André's order 2026-12-30, both reviewers' recommendation):
// its .cpuAndGPU pipeline is what aborted inside MPSGraph on
// the first UNet prediction of André's cold-install test
// (crashlog-build7-2026-12-30/VERDICT.md). No GPU-configured
// pipeline is constructed anywhere in the app from Build 8 on.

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
