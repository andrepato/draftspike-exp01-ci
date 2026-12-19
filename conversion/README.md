# DraftSpike Experiment 01 — Conversion (GitHub Actions macOS route)

No local Mac, no Modal spend: conversion runs on a **GitHub Actions
macOS runner** (`macos-26`), the same route as André's app CI builds.

## Contents

- `scripts/convert_candidate.sh` — one candidate (A1/A2/A3/B1/B2/C1)
  via Apple's `torch2coreml`, same command shape that produced the
  published A1 anchor (SPLIT_EINSUM, CPU_AND_NE, `--bundle-resources-for-swift-cli`).
- `scripts/convert_taesd.py` — TAESD preview decoder → `.mlpackage`
  per latent size (compiled to `.mlmodelc` in the workflow).
- `scripts/verify_package.py` — Mac-side verification per
  EXPERIMENT-01 §1: fixed prompt ("a red fox…", seed 101) through the
  diffusers reference vs the converted Core ML package; PSNR/MAE +
  both PNGs in the artifact. FAIL (<12 dB) drops the candidate
  before any device time.
- `scripts/make_manifest.py` — bytes+SHA-256 manifest for a converted
  package (same schema as the A1 anchor's manifest.json).
- `lcm-scheduler.patch` — keijiro's LCM scheduler commit as applied
  to apple/ml-stable-diffusion main (see `MLSD-REF.txt`); the
  harness vendors the patched tree, this patch is the provenance.
- `workflows/convert-candidate.yml` — the conversion workflow.
- `workflows/` in `../harness/ci/` — the harness build workflow.

## Installing the workflows (one human step)

The VM's GitHub token has scopes `gist, read:org, repo` — **no
`workflow` scope**, so pushes containing `.github/workflows/*` are
rejected (the known SketchSpike limitation). The workflows are
therefore kept commit-ready here and in the CI repo under
`workflows-to-install/`. To install, on github.com:

1. Open `andrepato/draftspike-exp01-ci` → **Add file → Create new file**
2. Name it `.github/workflows/convert-candidate.yml` and paste the
   contents of `conversion/workflows/convert-candidate.yml` from the
   repo (`workflows-to-install/convert-candidate.yml`).
3. Repeat with `.github/workflows/build-harness.yml` from
   `workflows-to-install/build-harness.yml`.
4. Then dispatch **Convert DraftSpike Exp01 candidate** with
   candidate **A2** (Actions tab → Run workflow).

(A token with `workflow` scope would make this push-able directly.)

## After a conversion run

Download the `draftspike-exp01-<ID>` artifact: it holds the compiled
package folder, `conversion-manifest.json` (pin these hashes — the
package is verified against them before a device run) and the
`verify/` report + PNGs. Copy the package folder + the matching
`TAESDDecoder<px>.mlmodelc` into the harness on the phone
(Files → DraftSpike Harness → packages → `<ID>`).
