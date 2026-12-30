#!/usr/bin/env python3
"""Mac-side verification for one converted Experiment 01 package
(EXPERIMENT-01.md §1): the SAME fixed prompt+seed is run through
  (a) the diffusers reference pipeline (PyTorch, CPU on the runner —
      slow but sufficient at these step counts/sizes), and
  (b) Apple's python_coreml_stable_diffusion Core ML pipeline using
      the converted package,
and the two images are compared. A conversion bug (palettization
smear, wrong attention, broken scheduler wiring) shows up here —
never first on the phone (the RenderSpike harness lesson).

Fixed fixture: prompt "a red fox sitting in snow, morning light,
photograph" (prompt #1 of the Experiment 01 set), seed 101.

Metrics recorded to <out>/verify-report.json: MAE and PSNR between
the two images, plus both PNGs saved for the human eye. Verdict:
  PASS  PSNR >= 18 dB (same image, palettization-level differences)
  FLAG  12 <= PSNR < 18 (eye must decide from the saved PNGs)
  FAIL  PSNR < 12 or either run errored (candidate dropped before
        any device time is spent — EXPERIMENT-01 §5 secondary kill)

Usage: verify_package.py --candidate A2 --package-dir <dir>
       --model <hf-id> --steps 4 --guidance 0 --scheduler lcm
       --out <dir>
"""
import argparse, json, os, sys

FIXED_PROMPT = "a red fox sitting in snow, morning light, photograph"
FIXED_SEED = 101

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--package-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--guidance", type=float, default=0.0)
    ap.add_argument("--scheduler", default="lcm", choices=["lcm", "dpm"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Candidate reference table — AUTHORITATIVE over the CLI args.
    # The workflow YAML passes --model/--steps/--guidance/--scheduler
    # per candidate, but the installed YAML cannot be updated from
    # the VM (OAuth token lacks the `workflow` scope) and still wires
    # A3 to the SD-Turbo reference (stale from A3's original
    # SD-Turbo-256²-4-bit definition). For every other candidate the
    # table below is identical to the YAML wiring; for A3 it is the
    # correction. The report records both the CLI and the effective
    # values so the substitution is never silent.
    REFERENCE = {
        "A1": ("stabilityai/sd-turbo", 4, 0.0, "lcm"),
        "A2": ("stabilityai/sd-turbo", 4, 0.0, "lcm"),
        # A3 = DreamShaper 8 LCM (reviewer-specified 2026-12-30),
        # pinned at 4645d8bc6a8e6b106d21606d63e8460cdad4f1a6 by the
        # conversion snapshot; LCM scheduler pairing as for C1.
        "A3": ("Lykon/dreamshaper-8-lcm", 4, 1.5, "lcm"),
        "B1": ("segmind/tiny-sd", 8, 7.5, "dpm"),
        "B2": ("segmind/tiny-sd", 8, 7.5, "dpm"),
        "C1": ("Lykon/dreamshaper-8-lcm", 4, 1.5, "lcm"),
    }
    cli_args = {"model": args.model, "steps": args.steps,
                "guidance": args.guidance, "scheduler": args.scheduler}
    if args.candidate in REFERENCE:
        (args.model, args.steps, args.guidance,
         args.scheduler) = REFERENCE[args.candidate]

    os.makedirs(args.out, exist_ok=True)
    report = {"candidate": args.candidate, "prompt": FIXED_PROMPT,
              "seed": FIXED_SEED, "steps": args.steps,
              "guidance": args.guidance, "scheduler": args.scheduler,
              "model": args.model, "cli_args": cli_args}

    import numpy as np
    import torch
    from PIL import Image

    def save(img, name):
        p = os.path.join(args.out, name)
        img.save(p)
        return p

    # Shared initial latents — REQUIRED for a meaningful comparison.
    # The diffusers reference seeds its initial noise from a torch
    # Generator; the Core ML pipeline draws from numpy's RNG. Same
    # numeric seed, completely different noise -> completely different
    # image -> PSNR ~11 dB even for a perfect conversion (observed on
    # runs 50514062966/50514066743, both "FAIL" on noise mismatch
    # alone). So generate the latents ONCE and feed the identical
    # tensor to both pipelines, at the candidate's native resolution
    # (the compiled packages are fixed-size; a 512px reference against
    # a 384px package also compares different compositions).
    # A3 reassigned 2026-12-30 (André): LCM SD 1.5 at 512² (was the
    # never-converted SD-Turbo 256² 4-bit slot).
    size = {"A1": 384, "A2": 256, "A3": 512,
            "B1": 256, "B2": 256, "C1": 512}[args.candidate]
    report["size"] = size
    report["shared_latents"] = True

    # (a) diffusers reference
    try:
        from diffusers import StableDiffusionPipeline, LCMScheduler, DPMSolverMultistepScheduler
        pipe = StableDiffusionPipeline.from_pretrained(
            args.model, torch_dtype=torch.float32, safety_checker=None)
        if args.scheduler == "lcm":
            pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        else:
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
        # Record the reference scheduler's effective config (esp.
        # original_inference_steps) — the Swift pipeline's LCM wiring
        # is audited against exactly this (Build 9 finding, 2026-12-30).
        try:
            report["reference_scheduler"] = {
                "class": type(pipe.scheduler).__name__,
                "config": json.loads(
                    json.dumps(dict(pipe.scheduler.config), default=str)),
            }
        except Exception as e:
            report["reference_scheduler"] = {"error": str(e)}
        g = torch.Generator("cpu").manual_seed(FIXED_SEED)
        latents = torch.randn((1, pipe.unet.config.in_channels,
                               size // 8, size // 8), generator=g)
        ref = pipe(FIXED_PROMPT, height=size, width=size,
                   num_inference_steps=args.steps,
                   guidance_scale=args.guidance, latents=latents).images[0]
        report["reference_png"] = save(ref, "reference.png")
    except Exception as e:
        report["verdict"] = "FAIL"
        report["error"] = f"reference run: {e}"
        json.dump(report, open(os.path.join(args.out, "verify-report.json"), "w"), indent=2)
        print(json.dumps(report, indent=2)); return 0  # report carries the FAIL verdict; keep the artifact (see below)

    # (b) Core ML pipeline (Apple's python package — MLSD main API,
    # which differs from tag 1.1.1: the directory argument is
    # `mlpackages_dir`, there is no `force_compile`, and the pipe call
    # takes no seed — the shared latents from (a) are passed in
    # explicitly instead. Height/width are read back from the loaded
    # pipe (the compiled packages are fixed-resolution), and batch-1
    # packages (A*) need unet_batch_one=True.
    try:
        sys.path.insert(0, os.path.join(os.getcwd(), "ml-stable-diffusion"))
        from python_coreml_stable_diffusion.pipeline import get_coreml_pipe
        coreml_pipe = get_coreml_pipe(
            pytorch_pipe=pipe, mlpackages_dir=args.package_dir,
            model_version=args.model, compute_unit="ALL",
            delete_original_pipe=False)
        out = coreml_pipe(
            prompt=FIXED_PROMPT,
            height=coreml_pipe.height, width=coreml_pipe.width,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            latents=latents.numpy(),
            unet_batch_one=args.candidate.startswith("A"))
        got = out["images"][0]
        report["coreml_png"] = save(got, "coreml.png")
    except Exception as e:
        report["verdict"] = "FAIL"
        report["error"] = f"coreml run: {e}"
        json.dump(report, open(os.path.join(args.out, "verify-report.json"), "w"), indent=2)
        print(json.dumps(report, indent=2)); return 0  # report carries the FAIL verdict; keep the artifact (see below)

    a = np.asarray(ref).astype(np.float64)
    b = np.asarray(got.resize(ref.size)).astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    mae = float(np.mean(np.abs(a - b)))
    psnr = float(10 * np.log10(255.0 ** 2 / mse)) if mse > 0 else 99.0
    report.update({"mae": mae, "psnr_db": psnr})
    report["verdict"] = "PASS" if psnr >= 18 else ("FLAG" if psnr >= 12 else "FAIL")
    json.dump(report, open(os.path.join(args.out, "verify-report.json"), "w"), indent=2)
    print(json.dumps(report, indent=2))
    # Always exit 0 once a report exists — including on FAIL. The
    # verdict lives in verify-report.json; a nonzero exit here made
    # the workflow skip the artifact upload, destroying the package,
    # the TAESD decoder and the very PNGs the FAIL/FLAG bands say a
    # human eye must judge (A2's first FAIL, run 50516325153, lost
    # its artifact this way).
    return 0

if __name__ == "__main__":
    sys.exit(main())
