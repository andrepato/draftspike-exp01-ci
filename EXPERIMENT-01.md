# DraftSpike — Experiment 01: The Precision/Size Floor Test

**Commissioned:** 2026-12-19 (spec §"Honest unknowns" #1–#3).
**Question:** what is the smallest bundled model stack that produces a
*recognisably prompt-faithful* draft with a first preview <1 s on the
iPhone 13 (A15) — and if nothing ≤~400 MB does, rung 0 moves to Managed
Background Assets (RESEARCH.md §6).

Status: **designed; host-side portion partially run** (sizes verified,
TAESD inspected — `host-exp01/README.md`). All timing/quality cells are
**device-pending**; nothing below is pre-filled with invented numbers.

---

## 1. Candidates under test (fixed set — no additions mid-run)

| ID | Model | Packages to convert (Core ML, SPLIT_EINSUM(_V2), CPU_AND_NE) |
|---|---|---|
| A | **SD-Turbo** | A1: 384², 6-bit, batch-1 (≡ the published 1,072.2 MB package — conversion sanity anchor) · A2: 256², 6-bit, TAESD swap · A3: 256², 4-bit, TAESD swap |
| B | **Tiny-SD** | B1: 256², 6-bit, TAESD swap · B2: 256², 4-bit, TAESD swap |
| C | **SD 1.5 LCM** (DreamShaper 8 LCM) | C1: 512², 6-bit, TAESD swap (the rung-1-shaped control; also tests the MBA-fallback payload) |

Conversion happens on a Mac at build stage (peak RAM ~10 GB measured
by community converters for this class). Each package is verified
*on the Mac before any device run*: same prompt+seed through the
Python Core ML pipeline vs the diffusers reference — outputs must be
recognisably the same image (the RenderSpike harness lesson: never
discover a conversion bug on the phone).

TAESD decoder: one shared Core ML conversion (4.9 MB, MIT), used by
all candidates for per-step preview; final decode by the package's
fp16 VAE decoder.

Scheduler: LCM scheduler (keijiro fork port) for A/B/C; DPM-Solver++
recorded as fallback datapoint for C only. Turbo guidance 0, LCM
guidance 1.5, Tiny-SD CFG 7.5 (batch-2) at its high-step point.

## 2. Fixed prompt set (12 prompts — fixed seeds 101, 202, 303 per prompt)

Chosen to expose the known failure modes (faces, hands/text, counting,
multi-subject composition, photoreal vs illustration):

1. "a red fox sitting in snow, morning light, photograph"
2. "portrait of a woman with curly hair smiling, freckles, natural light"
3. "a lighthouse on rocky cliffs at sunset, waves"
4. "two cats and a dog sitting together on a sofa"
5. "a bowl of ramen with steam, chopsticks, restaurant photo"
6. "a yellow school bus on a city street"
7. "an astronaut riding a horse, digital painting"
8. "a wooden sign that says 'OPEN' hanging in a café window" (text probe — expected weak; scored leniently, recorded honestly)
9. "isometric illustration of a small coffee shop, pastel colours"
10. "a mountain lake reflecting snowy peaks, landscape photograph"
11. "a robot holding a bouquet of flowers, studio lighting"
12. "three hot air balloons over green hills at dawn" (counting probe)

## 3. Configurations per candidate

- A (Turbo): steps {1, 2, 4} × resolutions {256², 384²}
- B (Tiny-SD): steps {4, 8, 25} at 256² (4/8 = "can it engage early?",
  25 = its honest operating point)
- C (LCM): steps {4, 8} at 512²

## 4. What is measured (every cell, recorded by the harness)

1. **Bundled size** — exact bytes of the compiled package set on disk
   (UNet+TE+VAE/TAESD+tokenizer), from the package manifest.
2. **Time-to-first-preview (TTFP)** — tap → first TAESD frame on
   screen, ms, from the run record's own timestamps. Reported cold-app
   (model on disk, ANE cache warm) and first-run-after-install
   (includes ANE compile) separately — never blended.
3. **Per-step time** and **full-draft time** (final VAE decode incl.).
4. **TAESD decode time per preview** (spec unknown #3) and the preview
   cadence it forces (every step vs every 2 steps).
5. **Peak phys_footprint** per run (MemorySampler pattern), thermal
   state timeline (ThermalPacer pattern), jetsam = automatic cell FAIL.
6. **Draft quality** — André's eye is the gate (standing practice):
   each cell's 12 images scored **faithful / partial / mush** against
   its prompt (subject present & recognisable = faithful; subject
   present but wrong/mangled = partial; unrecognisable = mush).
   A cell's faithfulness score = % faithful across 36 images
   (12 prompts × 3 seeds). CLIP-score may be computed on the Mac as a
   secondary signal; it never overrides the eye gate.

## 5. Pass bars & kill criterion

**A candidate configuration PASSES rung 0 if ALL hold on iPhone 13:**

- bundled stack ≤ **400 MB** (the spec's threshold; a configuration at
  400–650 MB is recorded as "bundleable-with-cost" and André decides —
  it does not auto-pass);
- TTFP (cold-app, warm cache) < **1.0 s** median across the prompt set;
- full draft ≤ **4 s** (Turbo/LCM cells) — for Tiny-SD's 25-step cell
  the draft bar is ≤ **8 s** *and* its step-4 frame must already score
  ≥ partial on ≥ ⅔ of prompts (the engagement bar);
- faithfulness ≥ **70% faithful, 0% mush on prompts 1–7, 10, 11**
  (text/counting probes 8/12 reported, not gated);
- no jetsam at reduceMemory=true; peak footprint ≤ **1.6 GB** (leaves
  headroom under the ≈2.46 GB limit for the rung-1 set later);
- ≥4 visually distinct preview stages per run (spec (b) feasibility).

**KILL CRITERION (spec):** if *no* configuration passes, rung 0 as a
bundled model is dead. The concept does not ship on a hope: v1 planning
switches to the MBA shape (RESEARCH.md §6 — Tiny-SD @4-bit floor +
essential-pack 512² set, payload = whichever of A1/C1 scored best),
and Experiment 01's numbers are the record of why. If exactly the
400–650 MB band passes, that is a *decision for André* with the size
sticker stated plainly, not a pass.

**Secondary kills:** any configuration whose Mac-side conversion
verification fails (output ≠ reference) is dropped before device time
is spent on it; any configuration needing >2 preview-skip (TAESD too
slow) fails the live-canvas premise for that cell.

## 6. Host-side portion — DONE 2026-12-19 (this VM)

- Exact fp16 component bytes for all candidates (HF API) → RESEARCH §2.
- Palettization projections validated against two real packages (±0.1%).
- TAESD decoder downloaded, header-parsed: 67 tensors / 1.22M params /
  4,895,612 B.
- UNet configs of Tiny-SD and SDXS verified from source files.
- **Not attempted:** CPU reference generation (no GPU/torch on this VM;
  would prove nothing about A15 timing or Core ML correctness).
  Mac-side conversion verification is the first build-stage step.

## 7. What Experiment 01 needs next (in order)

1. **A Mac for conversion** (stock neutral models only; ~10 GB RAM
   peak per conversion; agent access or André runs a prepared script).
   No portal/TestFlight involvement.
2. **A throwaway device harness** (the RenderSpike Core ML harness
   pattern, new minimal app — not a DraftSpike build): loads a package,
   runs the fixed prompt set, writes run records with TTFP / per-step /
   TAESD / footprint / thermal, exports images + CSV for scoring.
3. **André's eye** on the scored grids (36 images per cell) — the
   faithfulness gate is his, per standing practice.
4. Then: BUILD-PLAN.md v1 proceeds with the winning configuration —
   or the MBA fallback decision comes back to André with these numbers.
