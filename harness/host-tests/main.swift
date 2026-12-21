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

print(failures == 0 ? "ALL HOST TESTS PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
