# DraftSpike — Experiment 01 Progress Log

André approved proceeding 2026-12-19. Hard constraints for this stage:
no Modal/RunPod spend, no company MacBook, no Apple portal/TestFlight/2FA,
neutral stock models only. Conversion route = GitHub Actions macOS runner.

## 2026-12-19 — Stage start

### 1. Anchor package A1 (zero conversion)
- Source: `jivenchy/sd-turbo-coreml-384-6bit` on Hugging Face (published
  pre-converted package; SD-Turbo, 384², 6-bit palettized TE+UNet,
  SPLIT_EINSUM v1, batch-1 UNet, fp16 VAE decoder, CPU_AND_NE).
- HF API listing total: **1,072,224,432 bytes** (19 files incl. docs);
  model payload per the repo's own manifest.json: **1,072,200,142 bytes**.
- The repo ships a `manifest.json` with per-file bytes + SHA-256 —
  used as the verification source (`exp01-packages/download_a1.py`,
  resumable, hash-verifies every file before accepting it).
- Download completed 2026-12-19 into
  `exp01-packages/A1-sd-turbo-384-6bit/`. **Verdict: ALL FILES
  VERIFIED** — every file's SHA-256 matches the repo's own
  manifest.json (log: `exp01-packages/a1-download.log`; per-file
  hashes recorded in `exp01-packages/A1-MANIFEST.md`). Structure
  inspected: Unet metadata confirms batch-1 output [1,4,48,48],
  6-bit palettized storage, spec v7.
- Package contents (from manifest): TextEncoder.mlmodelc,
  Unet.mlmodelc, VAEDecoder.mlmodelc, vocab.json, merges.txt.
  **No VAE encoder** (txt2img only), **no TAESD** (separate conversion —
  in the conversion pipeline below), **no SafetyChecker**.
- Runtime requirements per the model card: LCM scheduler (NOT in
  upstream apple/ml-stable-diffusion — keijiro fork commit bd0cb9e,
  ~180 lines), 4 steps, guidance 0.0, cpuAndNeuralEngine,
  reduceMemory=true on iPhone. Measured by the publisher: ~2.2 s/image
  on iPhone 13 mini (A15).

### 2. Conversion route (A2/A3/B1/B2/C1 + TAESD)
- Route: GitHub Actions macOS runner (macos-26), same as André's app
  CI builds (coreml-harness `ci/build-harness.yml`, sketchspike-ci).
- **Scripts + workflow WRITTEN** under `conversion/`:
  `scripts/convert_candidate.sh` (torch2coreml per candidate),
  `scripts/convert_taesd.py`, `scripts/verify_package.py` (Mac-side
  reference-vs-CoreML check, fixed prompt+seed, PSNR gate),
  `scripts/make_manifest.py`, `workflows/convert-candidate.yml`,
  `requirements.txt`, `MLSD-REF.txt`, `lcm-scheduler.patch`.
- **LCM scheduler solved**: upstream apple/ml-stable-diffusion main
  (@ ea2805dc) + keijiro commit bd0cb9ef cherry-picked on this VM —
  the three conflicts were the documented "one extra case per switch"
  kind, resolved by keeping both cases; resulting tree vendored in
  the harness (below) and the patch saved as
  `conversion/lcm-scheduler.patch`. NOTE: keijiro's fork tag 1.2.0
  alone would NOT work — it predates Apple's batch-1 UNet support
  (guidance < 1 path), which the A1 batch-1 package requires.
- **CI repo created + pushed**: `andrepato/draftspike-exp01-ci`
  (public, sources only, 69 files) — conversion/ + harness/ +
  workflows commit-ready under `workflows-to-install/`.
- **Workflow push attempted and REJECTED with evidence** (2026-12-19):
  `remote rejected … refusing to allow an OAuth App to create or
  update workflow .github/workflows/build-harness.yml without
  workflow scope`. Token scopes: `gist, read:org, repo`.
  → The ONE human step: add the two workflow files via the GitHub
  web UI (exact instructions in `conversion/README.md`), then
  dispatch the conversion workflow for **A2**. Everything else is
  pushed and ready.

### 3. Device harness
- Fresh minimal app under `harness/` (bundle
  `com.andrepato.draftspike-harness`), pattern follows coreml-harness
  (XcodeGen project.yml + macOS CI unsigned build) but no code copied
  from RenderSpike/PersonaSpike/CoreMLHarness.
- **BUILT (source-complete)**: package discovery/import from
  Documents/packages/<ID>, cell runner (12 prompts × 3 seeds),
  per-step TAESD preview decode inside the pipeline progress handler
  (denoised latents — no forked loop needed), TTFP / per-step /
  TAESD / final-decode / peak-footprint / thermal recording,
  runs.json + runs.csv + per-run PNGs, killed-run (jetsam) marker
  recovery, live preview UI + share guidance.
- Vendored pipeline: apple/ml-stable-diffusion main + LCM patch,
  trimmed to the Swift library (308 KB), `VENDORED.md` records SHAs.
- **Host tests: 31 checks, ALL PASS** (`harness/host-tests/`) —
  prompt-set integrity, candidate table, cadence, stats, CSV,
  record roundtrip. All device sources parse clean; full iOS
  typecheck is the macOS CI build (workflow commit-ready, not yet
  installed — same workflow-scope block as §2).

### Blockers
- **Workflow scope** (above): one web-UI step by André installs both
  workflows; after that, conversion dispatch (A2) and the harness CI
  build are fully automated from here.

## Next gate for the iPhone 13 device run (in order)

1. André adds the two workflow files in the GitHub web UI
   (`conversion/README.md` has the exact steps) — unblocks everything
   below. (Alternative: a GitHub token with `workflow` scope.)
2. Dispatch **Convert DraftSpike Exp01 candidate → A2**: produces the
   A2 package + TAESDDecoder256 + Mac verification report. (A1 needs
   no conversion, but its TAESDDecoder384 comes from the same
   workflow family — dispatch A1 once to obtain TAESD384 + the
   conversion-pipeline sanity reproduction, or run any candidate and
   reuse its TAESD step at latent 48.)
3. Dispatch **Build DraftSpike Exp01 Harness** → unsigned .app
   artifact. Signing + TestFlight upload for the harness are
   André-present steps (portal/2FA) — outside this stage's scope,
   exactly as coreml-harness was shipped.
4. On the iPhone 13: install harness, copy `A1` folder (from
   `exp01-packages/A1-sd-turbo-384-6bit/` + TAESDDecoder384.mlmodelc)
   into the app's packages folder, run cell **A1-4steps** first —
   expect ≈2.2 s/image class results if package + LCM wiring are
   right — then A2/A3/B cells as their packages land.
5. André scores the exported grids (faithfulness gate is his eye).
