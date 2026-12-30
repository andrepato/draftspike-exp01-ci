import Foundation

// Host tests for the DraftSpike Exp01 harness core (Exp01Core.swift).
// Plain asserts, SketchSpike host-test pattern. These pin the
// experiment's fixed parameters: if any of these fail, the experiment
// definition has drifted from EXPERIMENT-01.md and device numbers
// would not be comparable.

var failures = 0
func check(_ condition: Bool, _ name: String) {
    if condition {
        print("PASS \(name)")
    } else {
        print("FAIL \(name)")
        failures += 1
    }
}

// Prompt set integrity (EXPERIMENT-01 §2)
check(PromptSet.prompts.count == 12, "prompt set has 12 prompts")
check(PromptSet.seeds == [101, 202, 303], "seeds are 101/202/303")
check(PromptSet.prompts[0] == "a red fox sitting in snow, morning light, photograph", "prompt 1 exact")
check(PromptSet.prompts[7].contains("'OPEN'"), "prompt 8 is the text probe")
check(PromptSet.prompts[11].contains("three hot air balloons"), "prompt 12 is the counting probe")
check(PromptSet.probeIndices == [7, 11], "probes are prompts 8 and 12 (0-based 7, 11)")
check(Set(PromptSet.prompts).count == 12, "prompts are unique")

// Candidate table (EXPERIMENT-01 §1/§3)
check(CandidateSpec.all.map { $0.id } == ["A1", "A2", "A3", "B1", "B2", "C1"], "candidate ids fixed")
let a1 = CandidateSpec.named("A1")!
check(a1.imageSize == 384 && a1.latentSize == 48, "A1 is 384 baked, latent 48")
check(a1.scheduler == .lcm && a1.guidanceScale == 0.0, "A1: LCM, guidance 0")
check(a1.stepOptions == [1, 2, 4], "A candidates: steps 1/2/4")
check(a1.taesdModelName == "TAESDDecoder384", "A1 TAESD name")
let b1 = CandidateSpec.named("B1")!
check(b1.stepOptions == [4, 8, 25], "Tiny-SD: steps 4/8/25")
check(b1.scheduler == .dpmSolverMultistep && b1.guidanceScale == 7.5, "Tiny-SD: DPM++, CFG 7.5")
let c1 = CandidateSpec.named("C1")!
check(c1.imageSize == 512 && c1.stepOptions == [4, 8] && c1.guidanceScale == 1.5, "C1: 512, steps 4/8, LCM guidance 1.5")
let a3 = CandidateSpec.named("A3")!
check(a3.imageSize == 512 && a3.latentSize == 64, "A3 is 512 baked, latent 64")
check(a3.scheduler == .lcm && a3.guidanceScale == 1.5, "A3: LCM, guidance 1.5 (LCM SD 1.5, reassigned 2026-12-30)")
check(a3.stepOptions == [4, 8], "A3: steps 4/8 (LCM configuration)")
check(a3.taesdModelName == "TAESDDecoder512", "A3 TAESD name")
check(CellSpec.cells(for: a3).map { $0.label } == ["A3-4steps", "A3-8steps"], "A3 cells")

// LCM reference schedule (diffusers 0.30.2 LCMScheduler.set_timesteps;
// Exp01Core.LCMSchedule). Pins the values the vendored scheduler must
// produce with original_inference_steps = 50 — and the degenerate
// schedule the pre-Build-9 wiring (originalStepCount = stepCount)
// actually produced, so the regression is documented in numbers.
check(LCMSchedule.timesteps(stepCount: 4) == [999, 759, 499, 259],
      "LCM reference timesteps, 4 steps, original 50")
check(LCMSchedule.timesteps(stepCount: 8) == [999, 879, 759, 639, 499, 379, 259, 139],
      "LCM reference timesteps, 8 steps, original 50")
check(LCMSchedule.timesteps(stepCount: 2) == [999, 499],
      "LCM reference timesteps, 2 steps, original 50")
check(LCMSchedule.timesteps(stepCount: 1) == [999],
      "LCM reference timesteps, 1 step, original 50")
check(LCMSchedule.timesteps(stepCount: 4, originalStepCount: 4) == [999, 749, 499, 249],
      "LCM degenerate schedule of the old wiring (original = stepCount), for the record")
check(LCMSchedule.timesteps(stepCount: 4, originalStepCount: 4)
        != LCMSchedule.timesteps(stepCount: 4),
      "old wiring schedule differs from reference at 4 steps (the Build 9 fix)")
check(CellSpec.cells(for: a1).count == 3, "3 cells per A candidate")
check(CellSpec(candidateID: "A2", steps: 4).label == "A2-4steps", "cell label")

// Stats
check(Stats.median([3, 1, 2]) == 2, "median odd")
check(Stats.median([1, 2, 3, 4]) == 2.5, "median even")
check(Stats.median([]) == 0, "median empty")
check(abs(Stats.mean([1, 2, 3]) - 2) < 1e-9, "mean")

// Preview cadence: decode at t=0, skip t=50 (<80ms), decode t=90
var cadence = PreviewCadence()
check(cadence.shouldDecode(nowMs: 0), "cadence: first always decodes")
check(!cadence.shouldDecode(nowMs: 50), "cadence: 50ms later skipped")
check(cadence.shouldDecode(nowMs: 90), "cadence: 90ms later decodes")
check(!cadence.shouldDecode(nowMs: 100), "cadence: skip measured from last decode")

// Thermal summary
check(ThermalSummary.summarize(["nominal", "nominal", "fair"]) == "nominal:2,fair:1",
      "thermal summary counts in first-seen order")
check(ThermalSummary.summarize([]) == "", "thermal summary empty")

// Run record: JSON roundtrip + CSV shape/escaping
let record = RunRecord(
    candidateID: "A1", cellLabel: "A1-4steps", promptIndex: 0,
    prompt: PromptSet.prompts[0], seed: 202, steps: 4, runKind: "warm",
    ttfpMs: 512.3, stepTimesMs: [500, 450.5, 460, 470], taesdDecodeTimesMs: [12.5, 11.0],
    previewsDecoded: 2, finalDecodeMs: 210.0, totalMs: 2090.5,
    peakFootprintBytes: 1_500_000_000, thermalSummary: "nominal:8",
    producedImage: true, failure: "")
let encoded = try! JSONEncoder().encode(record)
let decoded = try! JSONDecoder().decode(RunRecord.self, from: encoded)
check(decoded == record, "run record JSON roundtrip")
let row = record.csvRow()
check(row.split(separator: ",", omittingEmptySubsequences: false).count >= 17, "csv row has all columns")
check(row.contains("\"a red fox sitting in snow, morning light, photograph\""), "csv escapes prompt with commas")
check(RunRecord.csvHeader.hasPrefix("candidate,cell,prompt_index"), "csv header")

// Results export (Build 7: per-file shares — the zip is GONE).
// André rejected the whole-folder zip: the PNGs blew past the
// 25 MB chat upload limit. The UI now shares runs.csv and
// cell-log.txt individually; these checks pin the two file names
// and the availability gate (missing/empty -> nil -> the UI says
// so instead of sharing nothing).
check(ResultsFile.runsCSV.fileName == "runs.csv"
      && ResultsFile.cellLog.fileName == "cell-log.txt",
      "export files are runs.csv and cell-log.txt")
check(ResultsFile.allCases == [.runsCSV, .cellLog],
      "exactly two shareable files — no zip, no PNG bundle")

// Fixture folder: hasResults gate + per-file availability.
let fm = FileManager.default
let tmpRoot = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("draftspike-export-test-\(ProcessInfo.processInfo.processIdentifier)")
let resultsDir = tmpRoot.appendingPathComponent("exp01-results")
try? fm.removeItem(at: tmpRoot)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: folder missing")
check(ResultsFiles.availableFile(resultsURL: resultsDir, .runsCSV) == nil
      && ResultsFiles.availableFile(resultsURL: resultsDir, .cellLog) == nil,
      "no files shareable when the folder is missing")
try! fm.createDirectory(at: resultsDir, withIntermediateDirectories: true)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: folder empty")
try! "[]".write(to: resultsDir.appendingPathComponent("runs.json"), atomically: true, encoding: .utf8)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: runs.json is an empty array")
check(ResultsFiles.availableFile(resultsURL: resultsDir, .runsCSV) == nil,
      "runs.csv unavailable before it exists")

// One recorded run + nested per-run PNGs (the shape RunRecorder writes)
try! JSONEncoder().encode([record]).write(to: resultsDir.appendingPathComponent("runs.json"))
let csvText = RunRecord.csvHeader + "\n" + record.csvRow() + "\n"
try! csvText.write(to: resultsDir.appendingPathComponent("runs.csv"),
                   atomically: true, encoding: .utf8)
let runDir = resultsDir.appendingPathComponent("A1-4steps/p0-s101")
try! fm.createDirectory(at: runDir, withIntermediateDirectories: true)
let pngBytes = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4])
try! pngBytes.write(to: runDir.appendingPathComponent("final.png"))
try! pngBytes.write(to: runDir.appendingPathComponent("preview-0.png"))
check(ResultsExporter.hasResults(resultsURL: resultsDir), "results detected after one recorded run")
let csvShare = ResultsFiles.availableFile(resultsURL: resultsDir, .runsCSV)
check(csvShare != nil && csvShare!.url == resultsDir.appendingPathComponent("runs.csv")
      && csvShare!.bytes == Int64(csvText.utf8.count),
      "runs.csv shareable in place, with its real byte size")
check(ResultsFiles.availableFile(resultsURL: resultsDir, .cellLog) == nil,
      "cell-log unavailable while missing")
try! "".write(to: resultsDir.appendingPathComponent("cell-log.txt"),
              atomically: true, encoding: .utf8)
check(ResultsFiles.availableFile(resultsURL: resultsDir, .cellLog) == nil,
      "an EMPTY cell-log.txt is not shareable")
let logLine = "[2026-12-27] prewarm start: A1\n"
try! logLine.write(to: resultsDir.appendingPathComponent("cell-log.txt"),
                   atomically: true, encoding: .utf8)
let logShare = ResultsFiles.availableFile(resultsURL: resultsDir, .cellLog)
check(logShare != nil && logShare!.bytes == Int64(logLine.utf8.count),
      "a non-empty cell-log.txt is shareable with its real size")
try? fm.removeItem(at: tmpRoot)

// Package discovery: bundled packages read in place, no copy.
// Fixture: BundledPackages/{A1 complete + TAESD, A2 incomplete,
// ZZ unknown} and an empty Documents packages root.
let bpRoot = tmpRoot.appendingPathComponent("discovery-test")
let bundledRoot = bpRoot.appendingPathComponent("BundledPackages")
let pkgRoot = bpRoot.appendingPathComponent("packages")
try? fm.removeItem(at: bpRoot)
func makePackage(_ dir: URL, taesd: String? = nil, complete: Bool = true) {
    try! fm.createDirectory(at: dir, withIntermediateDirectories: true)
    var files = complete ? PackageDiscovery.requiredFiles
                         : ["Unet.mlmodelc"]
    if let taesd { files.append(taesd) }
    for f in files {
        try! "weights".write(to: dir.appendingPathComponent(f),
                             atomically: true, encoding: .utf8)
    }
}
makePackage(bundledRoot.appendingPathComponent("A1"),
            taesd: "TAESDDecoder384.mlmodelc")
makePackage(bundledRoot.appendingPathComponent("A2"), complete: false)
makePackage(bundledRoot.appendingPathComponent("ZZ"))
try! fm.createDirectory(at: pkgRoot, withIntermediateDirectories: true)

let found1 = PackageDiscovery.discover(documentsRoot: pkgRoot,
                                       bundledRoot: bundledRoot)
check(found1.map { $0.spec.id } == ["A1"],
      "discovery finds the complete bundled A1 only (incomplete A2 and unknown ZZ ignored)")
check(found1.first?.isBundled == true
      && found1.first?.url == bundledRoot.appendingPathComponent("A1"),
      "bundled A1 is read in place from the bundle, not copied")
check(found1.first?.hasTAESD == true, "bundled A1 TAESD decoder detected")
check(!fm.fileExists(atPath: pkgRoot.appendingPathComponent("A1").path),
      "discovery copies nothing into Documents (no footprint doubling)")
check(PackageDiscovery.discover(documentsRoot: pkgRoot, bundledRoot: nil).isEmpty,
      "no bundled root and no imports discovers nothing")
check(PackageDiscovery.discover(
        documentsRoot: pkgRoot,
        bundledRoot: bpRoot.appendingPathComponent("nope")).isEmpty,
      "missing bundled root discovers nothing, no crash")

// A3 (LCM SD 1.5, 512²) discovery: complete package + TAESD512.
let a3Root = tmpRoot.appendingPathComponent("discovery-a3")
let a3Bundled = a3Root.appendingPathComponent("BundledPackages")
let a3Docs = a3Root.appendingPathComponent("packages")
makePackage(a3Bundled.appendingPathComponent("A3"),
            taesd: "TAESDDecoder512.mlmodelc")
try! fm.createDirectory(at: a3Docs, withIntermediateDirectories: true)
let foundA3 = PackageDiscovery.discover(documentsRoot: a3Docs,
                                        bundledRoot: a3Bundled)
check(foundA3.map { $0.spec.id } == ["A3"]
      && foundA3.first?.spec.imageSize == 512
      && foundA3.first?.hasTAESD == true
      && foundA3.first?.isBundled == true,
      "discovery finds the complete bundled A3 with its TAESD512 decoder")

// A Documents import with the same ID overrides the bundled package.
makePackage(pkgRoot.appendingPathComponent("A1"))
let found2 = PackageDiscovery.discover(documentsRoot: pkgRoot,
                                       bundledRoot: bundledRoot)
check(found2.count == 1 && found2.first?.isBundled == false
      && found2.first?.url == pkgRoot.appendingPathComponent("A1"),
      "imported A1 overrides bundled A1")
check(found2.first?.hasTAESD == false,
      "override reports its own contents (no TAESD), not the bundled one's")
try? fm.removeItem(at: bpRoot)

// Build 4: a log-only results folder counts as results
// (crash-during-load evidence). Fresh fixture: ONLY cell-log.txt
// present. Build 7: it is also the shareable file on its own.
let logRoot = tmpRoot.appendingPathComponent("logonly-test")
let logResults = logRoot.appendingPathComponent("exp01-results")
try? fm.removeItem(at: logRoot)
try! fm.createDirectory(at: logResults, withIntermediateDirectories: true)
check(!ResultsExporter.hasResults(resultsURL: logResults),
      "log-only: empty folder still has no results")
try! "".write(to: logResults.appendingPathComponent("cell-log.txt"),
              atomically: true, encoding: .utf8)
check(!ResultsExporter.hasResults(resultsURL: logResults),
      "log-only: an EMPTY cell-log.txt does not count")
let logText = "[2026-12-21] prewarm start: A1\n[2026-12-21] load marker written\n"
try! logText.write(to: logResults.appendingPathComponent("cell-log.txt"),
                   atomically: true, encoding: .utf8)
check(ResultsExporter.hasResults(resultsURL: logResults),
      "log-only: a non-empty cell-log.txt alone counts as results (Build 4)")
check(ResultsFiles.availableFile(resultsURL: logResults, .cellLog)?.bytes
        == Int64(logText.utf8.count),
      "log-only: the log shares on its own (Build 7 per-file export)")
check(ResultsFiles.availableFile(resultsURL: logResults, .runsCSV) == nil,
      "log-only: runs.csv honestly unavailable when no run was recorded")
try? fm.removeItem(at: logRoot)

// Build 4: load-in-progress marker roundtrip + killed-load record.
let marker = LoadMarker(candidateID: "A1",
                        startedAt: "2026-12-21T20:00:00Z",
                        footprintBeforeBytes: 123_456_789)
let markerData = marker.encoded()
check(markerData != nil && LoadMarker.decoded(from: markerData!) == marker,
      "load marker JSON roundtrip")
check(LoadMarker.decoded(from: Data("not json".utf8)) == nil,
      "load marker rejects garbage")
let killedLoad = marker.killedLoadRecord()
check(killedLoad.runKind == "killed-load" && killedLoad.cellLabel == "LOAD-A1",
      "killed-load record kind + label")
check(killedLoad.producedImage == false && killedLoad.ttfpMs == -1
      && killedLoad.failure.contains("killed during pipeline load"),
      "killed-load record is an honest failure with the load diagnosis")
check(killedLoad.peakFootprintBytes == 123_456_789,
      "killed-load record carries the pre-load footprint")

// Build 4: seeded noise is deterministic and seed-sensitive.
let noise1 = SeededNoise.bytes(seed: 101, count: 64)
check(noise1 == SeededNoise.bytes(seed: 101, count: 64) && noise1.count == 64,
      "seeded noise: same seed, same bytes")
check(noise1 != SeededNoise.bytes(seed: 202, count: 64),
      "seeded noise: different seed, different bytes")
check(SeededNoise.bytes(seed: 0, count: 16) == SeededNoise.bytes(seed: 0, count: 16)
      && !SeededNoise.bytes(seed: 0, count: 16).allSatisfy { $0 == 0 },
      "seeded noise: seed 0 is remapped, never a zero frame")
check(SeededNoise.bytes(seed: 7, count: 0).isEmpty, "seeded noise: zero count")

// Build 4: progressive sharpness — noise frame blurred most, every
// step strictly sharper, final preview still above 0 (the VAE final
// lands at 0 in the UI).
var lastBlur = Double.greatestFiniteMagnitude
var monotonic = true
for step in 0...4 {
    let r = ProgressiveSharpness.blurRadius(step: step, totalSteps: 4)
    if !(r < lastBlur) { monotonic = false }
    lastBlur = r
}
check(monotonic, "sharpness: blur strictly decreases step by step")
check(ProgressiveSharpness.blurRadius(step: 0, totalSteps: 4) == ProgressiveSharpness.maxBlur,
      "sharpness: step 0 (noise) is max blur")
check(ProgressiveSharpness.blurRadius(step: 4, totalSteps: 4) > 0,
      "sharpness: last preview still blurred (final VAE image pops to 0)")
check(ProgressiveSharpness.blurRadius(step: 99, totalSteps: 4)
      == ProgressiveSharpness.blurRadius(step: 4, totalSteps: 4),
      "sharpness: out-of-range step clamps")

// Build 5: TAESD conversion honours the declared element type.
// The Build 4 code bound the TAESD output buffer as Float32 while
// both bundled models (A1 384, A2 256) declare Float16 — reading
// 2x the buffer, EXC_BAD_ACCESS in cgImage(from:) on André's
// first Build 4 demo run (crashlog 2026-12-27). These checks pin
// the arithmetic the old code got wrong: they fail if the reader
// ever again assumes Float32 for a Float16 array.
check(TAESDElementType.float16.bytesPerElement == 2
      && TAESDElementType.float32.bytesPerElement == 4
      && TAESDElementType.float64.bytesPerElement == 8,
      "TAESD element sizes: f16=2, f32=4, f64=8")
check(TAESDConversion.byteCount(elementCount: 3 * 384 * 384, type: .float16) == 884_736,
      "A1 TAESD output buffer is 884736 bytes as Float16")
check(TAESDConversion.byteCount(elementCount: 3 * 384 * 384, type: .float32) == 1_769_472,
      "the old Float32 bind would have touched 1769472 bytes (2x the A1 buffer)")
check(TAESDConversion.byteCount(elementCount: 3 * 256 * 256, type: .float16) == 393_216,
      "A2 TAESD output buffer is 393216 bytes as Float16")

// Half -> single conversion vectors (exact).
check(TAESDConversion.float16ToFloat32(0x3C00) == 1.0, "f16 0x3C00 == 1.0")
check(TAESDConversion.float16ToFloat32(0xC000) == -2.0, "f16 0xC000 == -2.0")
check(TAESDConversion.float16ToFloat32(0x0000) == 0
      && TAESDConversion.float16ToFloat32(0x8000) == 0
      && TAESDConversion.float16ToFloat32(0x8000).sign == .minus,
      "f16 signed zeros")
check(TAESDConversion.float16ToFloat32(0x7C00) == .infinity
      && TAESDConversion.float16ToFloat32(0xFC00) == -.infinity,
      "f16 infinities")
check(TAESDConversion.float16ToFloat32(0x7E00).isNaN, "f16 NaN stays NaN")
check(TAESDConversion.float16ToFloat32(0x0001) == Float32(sign: .plus, exponent: -24, significand: 1),
      "f16 smallest subnormal == 2^-24")
check(abs(TAESDConversion.float16ToFloat32(0x3555) - 0.333251953125) < 1e-9,
      "f16 0x3555 == 0.333251953125")

// Decoding raw bytes: correct at the declared size, refused when
// the buffer is short — never read past what the model produced.
func halfBytes(_ halves: [UInt16]) -> [UInt8] {
    halves.flatMap { [UInt8($0 & 0xFF), UInt8($0 >> 8)] }
}
// Synthetic A-shaped frame: 1x3x2x2, channel planes c0=+1, c1=-1, c2=0.
let syntheticHalves: [UInt16] = [UInt16](repeating: 0x3C00, count: 4)
    + [UInt16](repeating: 0xBC00, count: 4)
    + [UInt16](repeating: 0x0000, count: 4)
let syntheticBytes = halfBytes(syntheticHalves)
let decoded16 = TAESDConversion.values(fromBytes: syntheticBytes, type: .float16, count: 12)
check(decoded16 != nil && decoded16!.count == 12
      && decoded16![0] == 1.0 && decoded16![4] == -1.0 && decoded16![8] == 0,
      "Float16 bytes decode to the right values at 2 bytes/element")
check(TAESDConversion.values(fromBytes: syntheticBytes, type: .float32, count: 12) == nil,
      "the same 24 bytes REFUSE a Float32 decode of 12 elements (needs 48) — the old path read them anyway")
check(TAESDConversion.values(fromBytes: Array(syntheticBytes.dropLast(2)), type: .float16, count: 12) == nil,
      "a buffer 2 bytes short is refused, not read past")
let f32Bytes: [UInt8] = [0x00, 0x00, 0x80, 0x3F, 0x00, 0x00, 0x00, 0xBF] // 1.0, -0.5
check(TAESDConversion.values(fromBytes: f32Bytes, type: .float32, count: 2) == [1.0, -0.5],
      "Float32 bytes still decode correctly")

// End-to-end pixel conversion through the strides, bounds-checked.
let rgba = decoded16.flatMap {
    TAESDConversion.rgbaBytes(values: $0, shape: [1, 3, 2, 2], strides: [12, 4, 2, 1])
}
check(rgba != nil && rgba!.count == 16
      && rgba![0] == 255 && rgba![1] == 0 && rgba![2] == 128 && rgba![3] == 255,
      "RGBA: +1 -> 255, -1 -> 0, 0 -> 128, alpha 255")
check(rgba != nil && (0..<4).allSatisfy {
        rgba![$0 * 4] == 255 && rgba![$0 * 4 + 1] == 0 && rgba![$0 * 4 + 2] == 128
      },
      "RGBA: every pixel of the synthetic frame matches")
check(TAESDConversion.rgbaBytes(values: decoded16!, shape: [1, 3, 2, 2],
                                strides: [12, 4, 2, 99]) == nil,
      "an out-of-range stride index is a nil, not a crash")
check(TAESDConversion.rgbaBytes(values: decoded16!, shape: [1, 4, 2, 2],
                                strides: [16, 4, 2, 1]) == nil,
      "a non-3-channel shape is refused")

// MARK: - Build 6: staged parallel load plan + timing book
//
// The stage split is the warm-up fix's policy: stage 1 is what
// generation needs to START (text encoder + UNet + TAESD), stage 2
// is the final-decode path (VAE decoder + optionals). If this
// drifts, the device numbers stop meaning what the record claims.

check(LoadPlan.stage1(hasTAESD: true) == [.textEncoder, .unet, .taesd],
      "stage 1 = TE + UNet + TAESD when the package has TAESD")
check(LoadPlan.stage1(hasTAESD: false) == [.textEncoder, .unet],
      "stage 1 without TAESD = TE + UNet")
check(LoadPlan.stage2(hasVAEEncoder: false, hasControlNet: false, hasSafetyChecker: false) == [.vaeDecoder],
      "stage 2 for the bundled packages = VAE decoder only")
check(LoadPlan.stage2(hasVAEEncoder: true, hasControlNet: true, hasSafetyChecker: true)
        == [.vaeDecoder, .vaeEncoder, .controlNet, .safetyChecker],
      "stage 2 carries every optional component the package has")
check(!LoadPlan.stage1(hasTAESD: true).contains(.vaeDecoder)
        && !LoadPlan.stage2(hasVAEEncoder: true, hasControlNet: true, hasSafetyChecker: true).contains(.unet),
      "stages are disjoint: the VAE never delays readiness, the UNet never waits for stage 2")
check(LoadComponent.fromVendoredName("TextEncoder") == .textEncoder
      && LoadComponent.fromVendoredName("UNet") == .unet
      && LoadComponent.fromVendoredName("VAEDecoder") == .vaeDecoder
      && LoadComponent.fromVendoredName("VAEEncoder") == .vaeEncoder
      && LoadComponent.fromVendoredName("ControlNet") == .controlNet
      && LoadComponent.fromVendoredName("SafetyChecker") == .safetyChecker
      && LoadComponent.fromVendoredName("Nope") == nil,
      "vendored loader names map to load components")

// Timing book: canonical order regardless of completion order,
// exact CSV formatting, last write wins.
let book = LoadTimingBook()
book.record(.vaeDecoder, ms: 9000)
book.record(.unet, ms: 61000)
book.record(.textEncoder, ms: 30500.26)
book.record(.taesd, ms: 120)
check(book.formatted() == "TextEncoder=30500.3;UNet=61000.0;TAESD=120.0;VAEDecoder=9000.0",
      "timing book formats in canonical order at 1 decimal")
check(book.ms(for: .unet) == 61000 && book.ms(for: .vaeEncoder) == nil,
      "timing book lookup hits and misses correctly")
check(abs(book.sumMs() - 100620.26) < 1e-9, "timing book sums component durations")
book.record(.unet, ms: 60000)
check(book.ms(for: .unet) == 60000 && book.recordedComponents.count == 4,
      "timing book: re-recording a component replaces, never duplicates")
check(LoadTimingBook().formatted() == "" && LoadTimingBook().sumMs() == 0,
      "empty timing book formats empty")

// Timing book under concurrent writes (the parallel loader
// reports from arbitrary threads): every component lands exactly
// once, no crash, no torn state.
let concurrentBook = LoadTimingBook()
DispatchQueue.concurrentPerform(iterations: 700) { i in
    concurrentBook.record(LoadComponent.allCases[i % LoadComponent.allCases.count],
                          ms: Double(i))
}
check(concurrentBook.recordedComponents == LoadComponent.canonicalOrder,
      "timing book survives 700 concurrent writes with every component recorded")

// Run record: Build 6 load fields — roundtrip, CSV placement, and
// backward-compatible decoding of a Build 5-shaped record (the
// phone's existing runs.json must survive the upgrade, or every
// prior record is silently dropped on the first Build 6 append).
var loadRecord = record
loadRecord.runKind = "load"
loadRecord.loadStage1Ms = 21000
loadRecord.loadStage2Ms = 9500.5
loadRecord.loadComponentMs = "TextEncoder=9000.0;UNet=20500.0;TAESD=120.0;VAEDecoder=9500.0"
let loadDecoded = try! JSONDecoder().decode(RunRecord.self,
    from: JSONEncoder().encode(loadRecord))
check(loadDecoded == loadRecord, "load record JSON roundtrip keeps the stage breakdown")
let oldHeader = "candidate,cell,prompt_index,prompt,seed,steps,run_kind,ttfp_ms,step_times_ms,taesd_decode_ms,previews_decoded,final_decode_ms,total_ms,peak_footprint_bytes,thermal,produced_image,failure"
check(RunRecord.csvHeader.hasPrefix(oldHeader + ",load_stage1_ms,load_stage2_ms,load_components_ms,"),
      "csv: Build 6 columns append AFTER the 17 Build 1-5 columns, positions unchanged (Build 7 appends after them)")
let loadRow = loadRecord.csvRow()
check(loadRow.hasSuffix(",21000.0,9500.5,TextEncoder=9000.0;UNet=20500.0;TAESD=120.0;VAEDecoder=9500.0,-1.0,0"),
      "csv: load row carries stage1, stage2, components, then the Build 7 defaults")
check(record.csvRow().hasSuffix(",-1.0,-1.0,,-1.0,0"),
      "csv: ordinary runs record -1/-1/empty for the load fields, then the Build 7 defaults")
let build5JSON = """
{"candidateID":"A1","cellLabel":"LOAD-A1","promptIndex":-1,"prompt":"",\
"seed":0,"steps":0,"runKind":"load","ttfpMs":-1,"stepTimesMs":[],\
"taesdDecodeTimesMs":[],"previewsDecoded":0,"finalDecodeMs":0,\
"totalMs":70123,"peakFootprintBytes":1500000000,"thermalSummary":"",\
"producedImage":false,"failure":"resident load"}
"""
let build5Record = try! JSONDecoder().decode(RunRecord.self, from: Data(build5JSON.utf8))
check(build5Record.totalMs == 70123 && build5Record.loadStage1Ms == -1
      && build5Record.loadStage2Ms == -1 && build5Record.loadComponentMs == "",
      "a Build 5-shaped record (no load keys) still decodes, with defaults")

// MARK: - Build 7/8: cold flag, legacy record fields, marker
// back-compat — and Build 8: the demo run record
//
// Build 8 removed the GPU bridge (and with it the BridgeState-
// Machine and the load marker's "phase" key) but kept Build 7's
// load_cold flag and per-file export. The load_gpu_ready_ms
// field is LEGACY: Build 8 never writes it, but Build 7 records
// on André's phone must still decode and round-trip losslessly,
// and no runs.csv column may move.

// Cold launch: only a truly empty store with no markers is cold.
check(ColdLaunch.isCold(priorResultsExist: false, priorMarkerExisted: false),
      "cold: empty store, no marker")
check(!ColdLaunch.isCold(priorResultsExist: true, priorMarkerExisted: false),
      "not cold: prior results exist (update launch)")
check(!ColdLaunch.isCold(priorResultsExist: false, priorMarkerExisted: true),
      "not cold: a leftover marker means a previous process ran")

// Run record Build 7 fields: roundtrip, CSV placement after the
// Build 6 columns, and Build 6-shaped JSON decoding to defaults.
var bridgeRecord = record
bridgeRecord.runKind = "load"
bridgeRecord.loadGpuReadyMs = 4200.5
bridgeRecord.loadCold = true
let bridgeDecoded = try! JSONDecoder().decode(RunRecord.self,
    from: JSONEncoder().encode(bridgeRecord))
check(bridgeDecoded == bridgeRecord, "Build 7-shaped record roundtrips losslessly (gpu-ready + cold preserved)")
check(RunRecord.csvHeader.hasSuffix(",load_stage1_ms,load_stage2_ms,load_components_ms,load_gpu_ready_ms,load_cold"),
      "csv: Build 7 columns append after Build 6's, positions unchanged (Build 8 keeps them)")
check(bridgeRecord.csvRow().hasSuffix(",4200.5,1"),
      "csv: a Build 7 row ends with gpu_ready then cold=1")
check(record.csvRow().hasSuffix(",-1.0,0"),
      "csv: Build 8 records write the legacy gpu-ready default -1 and cold=0 unless the load was cold")
let build6JSON = """
{"candidateID":"A1","cellLabel":"LOAD-A1","promptIndex":-1,"prompt":"",\
"seed":0,"steps":0,"runKind":"load","ttfpMs":-1,"stepTimesMs":[],\
"taesdDecodeTimesMs":[],"previewsDecoded":0,"finalDecodeMs":0,\
"totalMs":45000,"peakFootprintBytes":1500000000,"thermalSummary":"",\
"producedImage":false,"failure":"staged load","loadStage1Ms":20000,\
"loadStage2Ms":9000,"loadComponentMs":"UNet=19000.0"}
"""
let build6Record = try! JSONDecoder().decode(RunRecord.self, from: Data(build6JSON.utf8))
check(build6Record.loadGpuReadyMs == -1 && build6Record.loadCold == false
      && build6Record.loadStage1Ms == 20000,
      "a Build 6-shaped record (no gpu/cold keys) still decodes, with defaults")

// A full Build 7-shaped LOAD record (every Build 7 key present,
// incl. a real gpu-ready figure and cold=1) decodes under Build 8
// with every value intact — the phone's Build 7 rows survive the
// upgrade and the first Build 8 append.
let build7JSON = """
{"candidateID":"A1","cellLabel":"LOAD-A1","promptIndex":-1,"prompt":"",\
"seed":0,"steps":0,"runKind":"load","ttfpMs":-1,"stepTimesMs":[],\
"taesdDecodeTimesMs":[],"previewsDecoded":0,"finalDecodeMs":0,\
"totalMs":51234,"peakFootprintBytes":1600000000,"thermalSummary":"",\
"producedImage":false,"failure":"GPU-first bridge","loadStage1Ms":30000,\
"loadStage2Ms":8000,"loadComponentMs":"UNet=29000.0",\
"loadGpuReadyMs":4200.5,"loadCold":true}
"""
let build7Record = try! JSONDecoder().decode(RunRecord.self, from: Data(build7JSON.utf8))
check(build7Record.loadGpuReadyMs == 4200.5 && build7Record.loadCold == true
      && build7Record.totalMs == 51234 && build7Record.loadStage1Ms == 30000,
      "a Build 7-shaped record decodes under Build 8 with gpu-ready + cold intact")

// Load marker back-compat: a leftover Build 7 marker carries a
// "phase" key the Build 8 LoadMarker no longer models. Synthesized
// Codable ignores the unknown key, so the marker still decodes —
// and its killed-load record gets the standard Build 4-6 wording
// (Build 8 has no ANE warm to pause; any leftover marker blocks
// auto pre-warm until manual Retry).
let build7MarkerJSON = """
{"candidateID":"A1","startedAt":"2026-12-27T21:00:00Z","footprintBeforeBytes":987654,"phase":"ane"}
"""
let build7Marker = LoadMarker.decoded(from: Data(build7MarkerJSON.utf8))
check(build7Marker != nil && build7Marker!.candidateID == "A1"
      && build7Marker!.footprintBeforeBytes == 987_654,
      "a Build 7 marker (with phase key) still decodes under Build 8")
check(build7Marker?.killedLoadRecord().failure.contains("killed during pipeline load") == true,
      "a recovered Build 7 marker gets the standard killed-load wording in Build 8")

// MARK: - Build 8: the demo run record
//
// Builds 4-7 wrote NO RunRecord for the demo — the Build 7 crash
// happened inside a demo generation and left no runs.csv trail.
// Build 8's demo appends a record with run_kind "demo" and writes
// a run marker first (a mid-demo kill recovers as "killed", like
// a cell run). These checks pin the record's shape.
var demoRecord = record
demoRecord.cellLabel = "DEMO"
demoRecord.promptIndex = 0
demoRecord.runKind = "demo"
let demoDecoded = try! JSONDecoder().decode(RunRecord.self,
    from: JSONEncoder().encode(demoRecord))
check(demoDecoded == demoRecord, "demo record JSON roundtrip")
check(demoRecord.csvRow().contains(",DEMO,0,"),
      "csv: demo row carries the DEMO label and prompt index 0")
check(demoRecord.csvRow().contains(",demo,"),
      "csv: demo row's run_kind column reads demo")
var demoFail = demoRecord
demoFail.producedImage = false
demoFail.failure = "generation failed: some error"
let demoFailDecoded = try! JSONDecoder().decode(RunRecord.self,
    from: JSONEncoder().encode(demoFail))
check(demoFailDecoded == demoFail && demoFailDecoded.failure.contains("generation failed"),
      "a failed demo record roundtrips with its failure text")

print(failures == 0 ? "ALL HOST TESTS PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
