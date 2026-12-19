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
#   A3  SD-Turbo   256²  4-bit  batch-1   + TAESD swap on device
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
  A1) MODEL="stabilityai/sd-turbo";            LAT=48; BITS=6; BATCH1="yes" ;;
  A2) MODEL="stabilityai/sd-turbo";            LAT=32; BITS=6; BATCH1="yes" ;;
  A3) MODEL="stabilityai/sd-turbo";            LAT=32; BITS=4; BATCH1="yes" ;;
  B1) MODEL="segmind/tiny-sd";                 LAT=32; BITS=6; BATCH1="" ;;
  B2) MODEL="segmind/tiny-sd";                 LAT=32; BITS=4; BATCH1="" ;;
  C1) MODEL="Lykon/dreamshaper-8-lcm";         LAT=64; BITS=6; BATCH1="" ;;
  *) echo "unknown candidate: $ID" >&2; exit 2 ;;
esac

MLSD_DIR="${MLSD_DIR:-ml-stable-diffusion}"
OUT="conversion/out/$ID"
mkdir -p "$OUT"

# Batch-1 candidates (A1/A2/A3): the pinned conversion ref (MLSD tag
# 1.1.1) hardcodes `batch_size = 2` in convert_unet() — the
# --unet-batch-one flag only exists on Apple main (verified 2026-12-19:
# 1.1.1's argparse rejects it; runs 50508632223/50508654066 failed on
# exactly that). Apply the equivalent one-line patch to the checkout's
# convert_unet() ONLY (convert_controlnet's identical line is untouched
# and unused by these candidates), reproducing what --unet-batch-one
# does on main.
if [ -n "$BATCH1" ]; then
  (cd "$MLSD_DIR" && python - <<'EOF'
p = "python_coreml_stable_diffusion/torch2coreml.py"
src = open(p).read()
start = src.index("def convert_unet(")
end = src.index("def convert_safety_checker(")
seg = src[start:end]
old = "batch_size = 2  # for classifier-free guidance"
assert seg.count(old) == 1, "convert_unet batch line not found exactly once"
seg = seg.replace(old, "batch_size = 1  # DraftSpike patch: batch-1 UNet (no CFG); pinned 1.1.1 has no --unet-batch-one flag")
open(p, "w").write(src[:start] + seg + src[end:])
print("patched convert_unet: batch_size -> 1")
EOF
  )
fi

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

echo "DONE $ID -> $OUT/package"
du -sh "$OUT/package"
