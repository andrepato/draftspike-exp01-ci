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
- Download started 2026-12-19 (~11:54 CET) into
  `exp01-packages/A1-sd-turbo-384-6bit/`. Verdict: PENDING (see log
  `exp01-packages/a1-download.log`).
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
- GitHub token scopes on this VM: `gist, read:org, repo` — **no
  `workflow` scope** (the known SketchSpike limitation: pushes
  containing `.github/workflows/*` are rejected). Everything will be
  prepared commit-ready; the workflow file itself will need the
  one-step human add via the GitHub web UI (exact step reported at
  the end), unless a push attempt proves otherwise.
- Status: IN PROGRESS — scripts + workflow being written under
  `conversion/`.

### 3. Device harness
- Fresh minimal app under `harness/` (bundle
  `com.andrepato.draftspike-harness`), pattern follows coreml-harness
  (XcodeGen project.yml + macOS CI unsigned build) but no code copied
  from RenderSpike/PersonaSpike/CoreMLHarness.
- Status: IN PROGRESS.

### Blockers
- (none yet beyond the known workflow-scope limitation above)
