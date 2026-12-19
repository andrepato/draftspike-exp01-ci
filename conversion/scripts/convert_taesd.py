#!/usr/bin/env python3
"""Convert the TAESD decoder (madebyollin/taesd, MIT) to Core ML
.mlpackage for per-step preview decode in the Experiment 01 harness.

TAESD takes the RAW latent (no 0.18215 VAE scale factor — its first
layer clamps; see RESEARCH.md §4.1) of shape [1, 4, H, W] and returns
an image in [-1, 1] of shape [1, 3, H*8, W*8].

Core ML shapes are fixed at conversion, so one package is emitted per
latent size used by Experiment 01:
  --latent 32 -> TAESDDecoder256.mlpackage   (for 256² candidates)
  --latent 48 -> TAESDDecoder384.mlpackage   (for the A1 384² anchor)
  --latent 64 -> TAESDDecoder512.mlpackage   (for the C1 512² control)

Runs on a Mac in CI (coremltools). Output is an .mlpackage; the
workflow compiles it to .mlmodelc with `xcrun coremlcompiler`.

Usage: convert_taesd.py --latent 32 --out conversion/out/taesd
"""
import argparse, os

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latent", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import coremltools as ct
    from diffusers import AutoencoderTiny

    taesd = AutoencoderTiny.from_pretrained("madebyollin/taesd")
    decoder = taesd.decoder.eval()

    class DecoderOnly(torch.nn.Module):
        def __init__(self, dec):
            super().__init__()
            self.dec = dec
        def forward(self, latent):
            return self.dec(latent)

    model = DecoderOnly(decoder)
    example = torch.randn(1, 4, args.latent, args.latent)
    traced = torch.jit.trace(model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="latent", shape=example.shape)],
        outputs=[ct.TensorType(name="image")],
        minimum_deployment_target=ct.target.iOS17,
    )
    px = args.latent * 8
    name = f"TAESDDecoder{px}.mlpackage"
    os.makedirs(args.out, exist_ok=True)
    mlmodel.save(os.path.join(args.out, name))
    print(f"saved {name} (latent {args.latent} -> image {px}x{px})")

if __name__ == "__main__":
    main()
