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

print(failures == 0 ? "ALL HOST TESTS PASS" : "\(failures) FAILURES")
exit(failures == 0 ? 0 : 1)
