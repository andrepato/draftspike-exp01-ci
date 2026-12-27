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

// Results export: CRC-32 known vectors + archive naming
check(ResultsExporter.crc32(Data("123456789".utf8)) == 0xCBF43926, "crc32 standard check value")
check(ResultsExporter.crc32(Data()) == 0, "crc32 empty input")
let gmt = TimeZone(identifier: "GMT")!
var gmtCal = Calendar(identifier: .gregorian)
gmtCal.timeZone = gmt
let dec20 = gmtCal.date(from: DateComponents(year: 2026, month: 12, day: 20, hour: 12))!
check(ResultsExporter.archiveName(for: dec20, timeZone: gmt) == "draftspike-results-2026-12-20.zip",
      "archive name is draftspike-results-<date>.zip")

// Results export: fixture folder -> zip -> parse the archive back
let fm = FileManager.default
let tmpRoot = URL(fileURLWithPath: NSTemporaryDirectory())
    .appendingPathComponent("draftspike-export-test-\(ProcessInfo.processInfo.processIdentifier)")
let resultsDir = tmpRoot.appendingPathComponent("exp01-results")
try? fm.removeItem(at: tmpRoot)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: folder missing")
try! fm.createDirectory(at: resultsDir, withIntermediateDirectories: true)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: folder empty")
try! "[]".write(to: resultsDir.appendingPathComponent("runs.json"), atomically: true, encoding: .utf8)
check(!ResultsExporter.hasResults(resultsURL: resultsDir), "no results: runs.json is an empty array")
do {
    _ = try ResultsExporter.makeArchive(resultsURL: resultsDir,
                                        destinationURL: tmpRoot.appendingPathComponent("out.zip"))
    check(false, "export with no results throws .noResults")
} catch ResultsExportError.noResults {
    check(true, "export with no results throws .noResults")
} catch {
    check(false, "export with no results throws .noResults")
}
check(!fm.fileExists(atPath: tmpRoot.appendingPathComponent("out.zip").path),
      "no archive file left behind after .noResults")

// One recorded run + nested per-run PNGs (the shape RunRecorder writes)
try! JSONEncoder().encode([record]).write(to: resultsDir.appendingPathComponent("runs.json"))
try! "candidate,cell\n".write(to: resultsDir.appendingPathComponent("runs.csv"),
                              atomically: true, encoding: .utf8)
let runDir = resultsDir.appendingPathComponent("A1-4steps/p0-s101")
try! fm.createDirectory(at: runDir, withIntermediateDirectories: true)
let pngBytes = Data([0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 1, 2, 3, 4])
try! pngBytes.write(to: runDir.appendingPathComponent("final.png"))
try! pngBytes.write(to: runDir.appendingPathComponent("preview-0.png"))
check(ResultsExporter.hasResults(resultsURL: resultsDir), "results detected after one recorded run")

let zipURL = tmpRoot.appendingPathComponent("draftspike-results-test.zip")
let zipSize = try! ResultsExporter.makeArchive(resultsURL: resultsDir, destinationURL: zipURL)
let zipData = try! Data(contentsOf: zipURL)
check(zipSize == Int64(zipData.count), "export returns the archive's byte size")
check(zipData.starts(with: [0x50, 0x4B, 0x03, 0x04]), "zip starts with a local file header")

// Minimal stored-entry parser: walk the local headers, collect names + payloads
func le16(_ d: Data, _ o: Int) -> Int { Int(d[o]) | (Int(d[o + 1]) << 8) }
func le32(_ d: Data, _ o: Int) -> Int {
    Int(d[o]) | (Int(d[o + 1]) << 8) | (Int(d[o + 2]) << 16) | (Int(d[o + 3]) << 24)
}
var zipEntries: [(String, Data)] = []
var zipOff = 0
while zipOff + 4 <= zipData.count, le32(zipData, zipOff) == 0x04034B50 {
    let entrySize = le32(zipData, zipOff + 18)
    let nameLen = le16(zipData, zipOff + 26)
    let extraLen = le16(zipData, zipOff + 28)
    let name = String(decoding: zipData[(zipOff + 30)..<(zipOff + 30 + nameLen)], as: UTF8.self)
    let start = zipOff + 30 + nameLen + extraLen
    zipEntries.append((name, zipData[start..<(start + entrySize)]))
    zipOff = start + entrySize
}
check(zipEntries.map { $0.0 } == ["A1-4steps/p0-s101/final.png", "A1-4steps/p0-s101/preview-0.png",
                                  "runs.csv", "runs.json"],
      "zip holds the whole results folder, sorted, with relative paths")
check(zipEntries.first { $0.0 == "A1-4steps/p0-s101/final.png" }?.1 == pngBytes,
      "stored PNG payload round-trips byte-exact")
check(le32(zipData, zipData.count - 22) == 0x06054B50,
      "zip ends with the end-of-central-directory record")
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

// Build 4: a log-only results folder exports (crash-during-load
// evidence). Fresh fixture: ONLY cell-log.txt present.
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
let logZipURL = logRoot.appendingPathComponent("logonly.zip")
let logZipSize = try! ResultsExporter.makeArchive(resultsURL: logResults,
                                                  destinationURL: logZipURL)
let logZipData = try! Data(contentsOf: logZipURL)
check(logZipSize == Int64(logZipData.count) && logZipData.starts(with: [0x50, 0x4B, 0x03, 0x04]),
      "log-only: archive is written and is a zip")
check(String(decoding: logZipData, as: UTF8.self).contains("cell-log.txt"),
      "log-only: archive contains cell-log.txt")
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
check(RunRecord.csvHeader == oldHeader + ",load_stage1_ms,load_stage2_ms,load_components_ms",
      "csv: Build 6 columns append AFTER the 17 Build 1-5 columns, positions unchanged")
let loadRow = loadRecord.csvRow()
check(loadRow.hasSuffix(",21000.0,9500.5,TextEncoder=9000.0;UNet=20500.0;TAESD=120.0;VAEDecoder=9500.0"),
      "csv: load row ends with stage1, stage2, components")
check(record.csvRow().hasSuffix(",-1.0,-1.0,"),
      "csv: ordinary runs record -1/-1/empty for the load fields")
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

print(failures == 0 ? "ALL HOST TESTS PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
