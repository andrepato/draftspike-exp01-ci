#!/usr/bin/env bash
# DraftSpike Experiment 01 — convert ONE candidate package with Apple's
# ml-stable-diffusion torch2coreml, exactly the route that produced the
# published A1 anchor package (jivenchy/sd-turbo-coreml-384-6bit used
# the same command shape; see its README).
#
# Runs on a Mac (GitHub Actions macos-26 in CI). Requires:
#   - python env from conversion/requirements.txt (see workflow)
#   - apple/ml-stable-diffusion checked out at the pinned ref
#     (conversion/MLSD-REF.txt) in ./ml-stable-diffusion
#
# Usage:
#   convert_candidate.sh <candidate-id>
#
# Candidate table (EXPERIMENT-01.md §1 — fixed set):
#   A1  SD-Turbo   384²  6-bit  batch-1   (anchor reproduction; the
#                                          published package is used
#                                          for the device run, this
#                                          conversion is the sanity
#                                          check that our pipeline
#                                          reproduces it)
#   A2  SD-Turbo   256²  6-bit  batch-1   + TAESD swap on device
#   A3  LCM SD 1.5 512²  6-bit  batch-1   + TAESD swap on device
#                                          (REASSIGNED 2026-12-30 by
#                                          André: A3 was "SD-Turbo
#                                          256² 4-bit" in the original
#                                          Exp-01 table — that slot was
#                                          never converted. A3 is now
#                                          the canonical LCM-distilled
#                                          SD 1.5 checkpoint (see the
#                                          A3 line below for the exact
#                                          checkpoint + why), same
#                                          contract family as A1:
#                                          SPLIT_EINSUM, CPU_AND_NE,
#                                          batch-1.)
#   B1  Tiny-SD    256²  6-bit  batch-2   + TAESD swap on device
#   B2  Tiny-SD    256²  4-bit  batch-2   + TAESD swap on device
#   C1  SD1.5 LCM  512²  6-bit  batch-2   + TAESD swap on device
#        (DreamShaper 8 LCM full fine-tune)
#
# Output: conversion/out/<id>/ with the compiled .mlmodelc set +
# vocab.json + merges.txt + conversion-manifest.json (exact bytes and
# SHA-256 of every output file — the harness pins these).
set -euo pipefail

ID="${1:?candidate id required (A1 A2 A3 B1 B2 C1)}"

case "$ID" in
  A1) MODEL="stabilityai/sd-turbo";            LAT=48; BITS=6; BATCH1="--unet-batch-one" ;;
  A2) MODEL="stabilityai/sd-turbo";            LAT=32; BITS=6; BATCH1="--unet-batch-one" ;;
  # latent-consistency/lcm-sd1.5 does NOT exist (HF API: 401
  # Repository Not Found, from this VM and from the CI runner,
  # run 52743642889). Per the task's fallback clause, A3 uses the
  # LCM authors' canonical full LCM SD 1.5 checkpoint instead:
  # SimianLuo/LCM_Dreamshaper_v7 (LatentConsistencyModelPipeline,
  # SD 1.5 architecture, LCMScheduler original_inference_steps=50),
  # pinned at revision a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5
  # (HF main, 2026-12-30).
  A3) MODEL="SimianLuo/LCM_Dreamshaper_v7";    LAT=64; BITS=6; BATCH1="--unet-batch-one" ;;
  B1) MODEL="segmind/tiny-sd";                 LAT=32; BITS=6; BATCH1="" ;;
  B2) MODEL="segmind/tiny-sd";                 LAT=32; BITS=4; BATCH1="" ;;
  C1) MODEL="Lykon/dreamshaper-8-lcm";         LAT=64; BITS=6; BATCH1="" ;;
  *) echo "unknown candidate: $ID" >&2; exit 2 ;;
esac

MLSD_DIR="${MLSD_DIR:-ml-stable-diffusion}"
OUT="conversion/out/$ID"
mkdir -p "$OUT"

# Conversion ref: the workflow checks out MLSD at tag 1.1.1 (baked into
# the workflow YAML), but conversion actually runs on Apple main at the
# pinned commit below — the same commit the Swift pipeline pins
# (MLSD-REF.txt). Tag 1.1.1 is a dead end with the current library
# stack, proven by three failed runs on 2026-12-19:
#   - its argparse has no --unet-batch-one (batch hardcoded to 2);
#   - its CLIP causal-mask monkey-patch targets
#     modeling_clip._make_causal_mask, which transformers >= 4.35 no
#     longer calls — with transformers 4.52 the text-encoder trace
#     carries an unmasked -inf constant and coremltools 8.3's k-means
#     palettization dies on it ("Input X contains infinity").
# The published A1 anchor package was itself produced on main (its
# README command uses --unet-batch-one, a main-only flag). So: fetch
# the pinned main commit into the checkout and switch to it here.
MLSD_CONVERT_REF="ea2805dc1945be20561c77e5f6d1d9a5a637cda2"
if ! git -C "$MLSD_DIR" fetch --depth 1 origin "$MLSD_CONVERT_REF" 2>/dev/null; then
  git -C "$MLSD_DIR" fetch origin main
fi
git -C "$MLSD_DIR" checkout -q "$MLSD_CONVERT_REF"
echo "MLSD conversion ref: $(git -C "$MLSD_DIR" rev-parse HEAD)"

# Repair the environment: the workflow's env step ends with
# `pip install -e ml-stable-diffusion` against the 1.1.1 checkout,
# whose unversioned deps make pip re-resolve the whole graph — in run
# 50511491272 it replaced the pinned torch 2.4.1 with torch 2.16.0
# (which removed torch.jit.trace and killed conversion instantly) and
# numpy with 1.23.5. Re-installing the pinned requirements restores
# the tested stack; the editable MLSD install follows the checkout
# directory, so it now serves the main-ref code switched to above.
pip install -r conversion/requirements.txt
python -c "import torch, numpy, coremltools, sklearn; print('env:', torch.__version__, numpy.__version__, coremltools.__version__, sklearn.__version__)"

# SPLIT_EINSUM (v1): v2 requires latent width multiple of 512 in the
# flattened attention — impossible at 256²/384² (see A1 model card).
# CPU_AND_NE: the iPhone target. --bundle-resources-for-swift-cli emits
# compiled .mlmodelc resources + tokenizer files, ready for the Swift
# pipeline. VAE decoder is never palettized by torch2coreml (fp16).
# torch2coreml is run from inside the ml-stable-diffusion checkout
# (the python_coreml_stable_diffusion package lives there).
(cd "$MLSD_DIR" && python -m python_coreml_stable_diffusion.torch2coreml \
  --model-version "$MODEL" \
  --convert-unet --convert-text-encoder --convert-vae-decoder \
  --attention-implementation SPLIT_EINSUM \
  --quantize-nbits "$BITS" \
  --latent-h "$LAT" --latent-w "$LAT" \
  $BATCH1 \
  --bundle-resources-for-swift-cli \
  --compute-unit CPU_AND_NE \
  -o "$OLDPWD/$OUT/resources")

# torch2coreml's bundle step writes into <out>/<model>_... subdirs in
# some versions and directly in others; normalise: find the dir that
# holds Unet.mlmodelc and flatten to $OUT/package.
PKG_DIR="$(find "$OUT" -name 'Unet.mlmodelc' -print -quit | xargs -I{} dirname {})"
if [ -z "$PKG_DIR" ]; then echo "ERROR: no Unet.mlmodelc produced" >&2; exit 1; fi
mkdir -p "$OUT/package"
cp -R "$PKG_DIR"/. "$OUT/package"/

python3 conversion/scripts/make_manifest.py "$OUT/package" \
  --candidate "$ID" --model "$MODEL" --latent "$LAT" --bits "$BITS" \
  > "$OUT/conversion-manifest.json"

# A3 only — TAESD wiring gap in the INSTALLED workflow (2026-12-30):
# .github/workflows/convert-candidate.yml cannot be updated from the
# VM (OAuth token lacks the `workflow` scope; GitHub rejected the
# push), so its TAESD step still maps A3 to latent 32 (a 256²
# decoder). A3 is 512² and needs the latent-64 decoder. Emit the
# correct TAESD .mlpackage here, into the same out dir the workflow
# step uses: its compile loop compiles every *.mlpackage present,
# so TAESDDecoder512.mlmodelc lands in the artifact alongside the
# (unused, documented) 256 one the stale step adds. The
# should-be-installed workflow fix is in
# workflows-to-install/convert-candidate.yml.
if [ "$ID" = "A3" ]; then
  python3 conversion/scripts/convert_taesd.py --latent 64 \
    --out conversion/out/taesd
fi

echo "DONE $ID -> $OUT/package"
du -sh "$OUT/package"
