# DraftSpike — Experiment 01 Device Harness

Throwaway measurement harness. **Not** DraftSpike; a separate minimal
app (bundle `com.andrepato.draftspike-harness`, iOS 26, iPhone-first)
whose only job is to run Experiment 01's fixed matrix on the iPhone 13
and record the numbers EXPERIMENT-01.md §4 asks for. Fresh code —
nothing copied from RenderSpike / PersonaSpike / CoreMLHarness (the
XcodeGen + macOS-CI *pattern* follows coreml-harness).

## What it does

- Loads a candidate Core ML package from `Documents/packages/<ID>/`
  (folder of compiled `.mlmodelc` + `vocab.json` + `merges.txt`,
  copied in via Files or the in-app import picker; folder name must
  be the candidate ID: A1/A2/A3/B1/B2/C1).
- Runs one **cell** at a time: candidate × step count = the fixed
  12 prompts × 3 seeds (101/202/303) from EXPERIMENT-01 §2.
- After **every denoising step**, decodes a **TAESD preview** from the
  pipeline's denoised latent (progress handler, `useDenoisedIntermediates`),
  throttled by the 80 ms cadence rule in `Exp01Core.swift`. TTFP is
  generate-start → first TAESD preview decoded.
- Records per run to `Documents/exp01-results/`: `runs.json`,
  `runs.csv` (regenerated after every run), per-run `final.png`,
  and `preview-<step>.png` for seed-101 runs. A run that kills the
  app (jetsam) leaves a marker that becomes a "killed" record on
  next launch — a killed cell is an automatic FAIL.
- Pipeline: the vendored `apple/ml-stable-diffusion` main + LCM
  scheduler patch (`vendor/ml-stable-diffusion-lcm/VENDORED.md`) —
  upstream has no LCM scheduler, and Apple main is required for the
  A1 package's batch-1 UNet. `reduceMemory = true`,
  `cpuAndNeuralEngine`, safety checker disabled at load (packages
  ship none).

## Host tests

`host-tests/run-host-tests.sh` — compiles `Exp01Core.swift` with the
host Swift toolchain and pins the experiment definition (prompt set,
seeds, candidate table, cadence, CSV, stats). **31 checks, all pass**
(2026-12-19). The device-only sources are parse-checked; the full
iOS compile is the macOS CI build (`ci/build-harness.yml`).

## Device protocol (when a build exists)

1. Install the harness build on the iPhone 13.
2. Copy a package folder into the app (Files → On My iPhone →
   DraftSpike Harness → packages → `A1`), or use Import in the app.
   For A1, also copy the TAESD decoder for 384² into the folder
   (conversion artifact `TAESDDecoder384.mlmodelc`).
3. Run cell A1-4steps first (the anchor): expect ≈2.2 s/image class
   numbers if the package + LCM wiring are right.
4. Share the results back for scoring from the Results section:
   **Share runs.csv** and **Share cell-log.txt**, one file at a
   time (each a few KB). Build 7 removed the old whole-folder zip
   export — the PNGs bloated it past the chat upload limit. Both
   shares work from a cold launch; a file that does not exist yet
   says so instead of sharing nothing.
