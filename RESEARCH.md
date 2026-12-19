# DraftSpike — Stage 1 Research

**Date:** 2026-12-19 · **Status:** RESEARCH ONLY — no app code, $0 spent,
no multi-GB downloads (largest file fetched: the 4.9 MB TAESD decoder).
**Spec:** `~/workspace/goals/draftspike-zero-wait-live-image-generation-iphone-app/files/DRAFTSPIKE-SPEC-v1.md`
**Bundle (future):** `com.andrepato.draftspike` · iOS 26, iPhone-first.

Labelling rule (same as RenderSpike's Core ML scope): every load-bearing
number is **(sourced: …)**, **(measured here)** — the host run in
`host-exp01/` — **(estimate)** with its derivation, or
**(device-pending)** — Experiment 01 must measure it on the iPhone 13.

---

## 0. Verdict up front

- **Rung-0 lead candidate: SD-Turbo, Core ML, 6-bit palettized,
  SPLIT_EINSUM, batch-1 UNet, at 384², TAESD preview decode** — because it
  is the only candidate with a *measured on an A15 iPhone* end-to-end
  number: **~2.2 s per complete 4-step image on an iPhone 13 mini**
  (sourced: `jivenchy/sd-turbo-coreml-384-6bit` model card). Its measured
  stack is **1,072.2 MB** — too big to bundle naively, which is exactly
  Experiment 01's question: at **256² + 4-bit** the same weights project
  to **~608 MB** (estimate, validated arithmetic §2.3), and a
  Tiny-SD-based stack projects to **~228 MB @4-bit / ~340 MB @6-bit**.
- **Challenger: Tiny-SD (BK-SDM-Tiny) + TAESD.** Smallest real stack
  (UNet 323M params), but it is *architecture*-distilled only — **not
  step-distilled**: it wants ~25 steps with CFG (2 UNet passes/step), and
  the stock LCM-LoRA does **not** fit its pruned UNet (sourced: §2.2).
  Its live-preview story is actually good (many cheap steps = many
  stages), but total draft time and prompt-faithfulness at low step
  counts are unproven. Experiment 01 runs both; the kill criterion
  decides.
- **The <1 s first-preview promise is credible on iPhone 13 — warm.**
  Derivation in §5: text-encode + 1 step at 256–384² + TAESD decode
  projects to **~0.35–0.65 s** after the model is loaded and ANE-compiled.
  Two honest caveats: (1) the *first-ever* run after install pays Core ML
  ANE compilation (Apple documents ~2–3 min for a full-size UNet;
  smaller at 256–384² — device-pending), so v1 must pre-warm during
  first launch, before the user types; (2) "cold launch" in spec (a)
  must mean cold *app* launch with the model resident-on-disk and
  compiled-cache warm — that is the only reading any on-device diffusion
  app (Draw Things, TokForge, PhoneDiffusion) actually meets.
- **Engine verdict: Core ML via Apple's ml-stable-diffusion. No other
  route is proven on-device** (§3). The sd.cpp path is disqualified by
  André's own evidence (RenderSpike pure noise, PersonaSpike CLIP
  failure on iPhone 13).
- **SSD-1B is not a rung-0 candidate** (SDXL-class: 4,465.7 MB fp16 stack,
  ~1.78 GB even at 6-bit, and SDXL 6-bit already jetsam-died on the
  iPhone 13 in the RenderSpike harness). It is at most a rung-1 iPad-tier
  option.

---

## 1. Device envelope (the constraints everything is priced against)

| | iPhone 13 (primary test) | iPhone 12 Pro |
|---|---|---|
| SoC | A15, ANE ~15.8 TOPS | A14, ANE ~11 TOPS (~1.4× slower/step, estimate from TOPS + Apple's SD 2.1 table: 12 Pro Max 1.4 it/s vs 13 1.7 it/s at 512², sourced: ml-stable-diffusion README benchmarks) |
| RAM | 4 GB | 6 GB |
| Per-app limit w/ Increased Memory Limit | **≈2.46 GB measured** (SongSpike run records, 2026-12-17/19: limit ≈2,462 MB; peaks 2,151–2,320 MB survived) | Higher in absolute terms (6 GB device); exact figure not measured in-house (device-pending) |
| Without the entitlement | ~2.13 GB observed available in the RenderSpike Core ML harness context (apps.md) | — |

Hard lessons already paid for (apps.md): SDXL 6-bit Core ML **jetsam-kills
on load on iPhone 13** (~2.13 GB available); SD 1.5-class Core ML
(~956 MB loaded, Apple's palettized split_einsum_v2, baked 512²) is the
largest thing with a shipped, loadable iPhone package in-house, and its
on-device run is still André-pending. Rung 0 must be *comfortably* under
the SD 1.5 footprint, not at it.

---

## 2. (a) Rung-0 candidate models — real stack sizes

All fp16/fp32 component sizes below are **exact bytes from the HF API
file listings fetched 2026-12-19** (measured here). "Stack" always means
UNet + text encoder(s) + VAE decoder + tokenizer — never the UNet alone.
TAESD-swap totals replace the fp16 VAE decoder (167.4 MB) with the TAESD
decoder (4,895,612 B, measured here: 67 tensors, 1,222,531 params, MIT).

### 2.1 The candidates

| Candidate | UNet | Text enc. | VAE dec. | **fp16 stack** | Steps / CFG | Licence |
|---|---|---|---|---|---|---|
| **SD-Turbo** (`stabilityai/sd-turbo`) | 865.9M p · 1,731.9 MB | 340.4M p · 680.8 MB | 167.3 MB | **2,580.1 MB** | **1–4 steps, CFG 0** (ADD-distilled) | Stability AI Community License — free for this use, registration for commercial use, terminates >$1M revenue (sourced: conversion card NOTICE) |
| **Tiny-SD** (`segmind/tiny-sd`, BK-SDM-Tiny) | 323.4M p · 646.9 MB | 123.1M p · 246.2 MB | 167.4 MB | **1,060.5 MB** | ~25 steps, CFG ~7 (NOT step-distilled) | CreativeML Open RAIL-M |
| **SD 1.5 + LCM** (e.g. DreamShaper 8 LCM full FT, or LCM-LoRA 134.6 MB merged into any SD 1.5 FT) | 859.5M p · 1,719.0 MB | 123.1M p · 246.2 MB | 167.4 MB | **2,132.6 MB** | 4–8 steps, CFG 1–2 | Open RAIL-M / OpenRAIL++ (LoRA); base SD 1.5 terms |
| **SDXS-512-0.9** (`IDKiro/sdxs-512-0.9`) | 328.2M p · 656.4 MB (fp16-equiv) | 340.4M p · 680.8 MB (fp16-equiv; SD 2.1 OpenCLIP) | **TAESD built-in** 4.9 MB | **1,342.1 MB** | **1 step**, CFG 1 | OpenRAIL++ (card); research-grade release, authors call 0.9 "an old version" |
| **SSD-1B** (`segmind/SSD-1B`) | 1,331.3M p · 2,662.8 MB | 123.1M + 694.7M p · 1,635.5 MB (dual) | 167.3 MB | **4,465.7 MB** | ~25 steps (knowledge-distilled, not step-distilled), 1024² native | Apache 2.0 |
| Stock SD 1.5 (reference floor) | 859.5M p · 1,719.0 MB | 246.2 MB | 167.4 MB | 2,132.6 MB | 20–30 steps | Open RAIL-M |

Notes per candidate:

- **SD-Turbo** — the only candidate that is *both* step-distilled to
  1–4 steps *and* CFG-free (batch-1 UNet: the published conversion
  measured batch-1 as **2.07× faster** than batch-2 — sourced:
  jivenchy card). Its text encoder is the heavy SD 2.1-class OpenCLIP
  (340M params) — that, not the UNet, is what makes its 6-bit stack
  1,072 MB when a plain SD 1.5 stack at 6-bit is ~885 MB.
- **Tiny-SD** — genuinely pruned UNet (config verified here:
  block_out_channels [320, 640, 1280], 3 down blocks, cross-attn 768).
  Distilled from Realistic Vision V4.0 — photoreal-leaning drafts.
  Weakness: steps. BK-SDM's own comparisons and community use put it at
  ~25 steps DPM++ with CFG; at 4 steps it is not prompt-faithful
  (Experiment 01 tests 4/8/25-step points rather than assuming).
  **LCM-LoRA cannot rescue it**: the LoRA was trained against the full
  SD 1.5 UNet and its tensor shapes don't fit the pruned UNet
  (sourced: AS-IF export notes, HF). A Tiny-SD-specific LCM/TCD LoRA
  would be a training project — out of spike scope.
- **SD 1.5 + LCM** — the quality-safe option: full UNet, real LCM
  few-step behaviour, and a *production-proven* Core ML form exists:
  DreamShaper 8 LCM 6-bit compiled zip **891 MB** (sourced: TokForge
  conversion card), and an independent iPhone benchmark measured
  DreamShaper 8 LCM at **4.7 s/image (10 steps, CFG 2, 512²)** on an
  iPhone 17 (sourced: PhoneDiffusion benchmark, dev.to) — newer chip,
  but the app class is real and shipping. Cost: the full-size UNet makes
  the bundled stack ~742 MB @6-bit even with TAESD swap (projection §2.3),
  and per-step cost at 512² on A15 is the highest of the SD 1.5 family.
- **SDXS-512-0.9** — architecturally the most interesting (1 step, TAESD
  is its *native* decoder, UNet 328M) and its paper reports CLIP score
  above SD 1.5 at 1 step (sourced: arXiv 2403.16627). But: the big
  OpenCLIP encoder erases the UNet savings (fp16 stack 1,342 MB), the
  0.9 weights are a withdrawn-generation research release, its VAE config
  is non-standard (custom decoder "not compatible with current
  diffusers"), and there is **no published Core ML conversion** — Apple's
  converter targets SD 1.x/2.x pipelines, so SDXS is convertible in
  principle (it is an SD 2.1-shaped UNet2DConditionModel, config verified
  here) but unproven in practice. Challenger #2, not the lead.
- **SSD-1B** — ruled out for rung 0 (see verdict). Also the wrong shape
  for the ladder: 1024²-native SDXL latent space is a different latent
  family from every SD 1.5 rung-0 candidate, so rung-1 refinement
  "in place" would cross latent spaces. Apache 2.0 is its one win.

### 2.2 What "distilled" means here — two different axes

The spec's ladder needs **both** axes, and candidates differ:

1. **Architecture distillation** (fewer params): Tiny-SD, SDXS, SSD-1B.
2. **Step distillation** (fewer, CFG-free steps): SD-Turbo (ADD),
   LCM models/LoRA, SDXS.

Only SD-Turbo and SDXS have both. Tiny-SD has only (1) — hence 25 steps;
SSD-1B effectively only (1) at XL scale. This is why the lead is Turbo
despite Tiny-SD's smaller UNet.

### 2.3 Core ML palettized stack projections (validated arithmetic)

Method: params × bits/8 for UNet + text encoder; VAE decoder kept fp16
(quality-sensitive, Apple's own practice) or swapped for TAESD.
**Validation (measured here):** this arithmetic reproduces Apple's real
palettized SD 1.5 UNet weight.bin to 0.1% (644.6 projected vs 645.2 MB
actual) and the real SD-Turbo 384² 6-bit package total to 0.01%
(1,072.1 projected vs 1,072.2 MB actual). Compiled packages add ~1–3 MB
of graph files. Trust these to ±~2%.

| Stack (UNet+TE palettized, +decoder) | @6-bit + TAESD | @6-bit + fp16 VAE | @4-bit + TAESD | @4-bit + fp16 VAE |
|---|---|---|---|---|
| **SD-Turbo** | 909.7 MB | **1,072.1 MB** (= the real 384² package) | **608.1 MB** | 770.5 MB |
| **Tiny-SD** | **339.8 MB** | 502.3 MB | **228.1 MB** | 390.6 MB |
| SD 1.5 LCM (full UNet) | 741.9 MB | 904.4 MB (≈ Apple's real 884.9 MB txt2img subset + img2img encoder) | 496.2 MB | 658.7 MB |
| SDXS-512-0.9 | ~506 MB (est. same method) | n/a (TAESD native) | ~342 MB (est.) | n/a |

Reference — Apple's published SD 1.5 palettized split_einsum_v2 compiled
set, exact weights (measured here from the HF listing): UNet 645.2 MB +
TE 139.9 MB + VAE decoder 99.0 MB = **884.1 MB** txt2img (the 1,565.7 MB
zip also carries the 608.0 MB SafetyChecker, which DraftSpike omits, and
the VAE encoder). This matches the ~956 MB loaded figure from the
RenderSpike harness (which shipped the fuller set).

**Reading of the table:** the spec's ~400 MB bundled threshold is
reachable by exactly two shapes: **Tiny-SD @6-bit+TAESD (339.8 MB)** and
**SD-Turbo @4-bit+TAESD (608 MB — over)**, or Tiny-SD @4-bit (228 MB).
SD-Turbo @6-bit+TAESD is 909.7 MB. So Experiment 01's real question is
three-way: Tiny-SD's quality at bundleable size vs Turbo's quality at
~2.7× the bytes vs 4-bit palettization quality on either (Apple's own
SDXL experience: ~4-bit palettization *smeared* in the RenderSpike
harness Phase 0 — correctness FAIL on quality, apps.md — so 4-bit is a
measured risk, not a free win).

### 2.4 Expected fit on the phones

- **Resident memory, not disk, is the binding constraint.** With
  `reduceMemory=true` (Apple's iPhone mode: components load/unload
  per stage), peak ≈ UNet weights + activations + one decoder. For the
  Turbo 384² 6-bit package this is *proven* to fit a 4 GB iPhone
  (13 mini, sourced above). At 256², activations shrink ~2.25× vs 384².
  Tiny-SD @6-bit is ~⅓ the weights — fits trivially by comparison.
  **(Device-pending: exact phys_footprint peaks for each Experiment 01
  configuration, recorded by the harness sampler.)**
- **iPhone 12 Pro:** every rung-0 configuration above fits memory-wise
  (6 GB device); the cost is speed (~1.4× slower/step, estimate §1).
  First preview ~0.5–0.9 s (estimate) — the <1 s promise is *tighter*
  but not broken there; Experiment 01's pass bar is set on the 13 per
  spec, with the 12 Pro as a recorded secondary.

---

## 3. (b) Engine route verdict

**Verdict: Core ML via Apple's `ml-stable-diffusion` Swift pipeline,
forked at the step loop (see §4). It is the only route with correctness
proven anywhere near André's devices. Default confirmed.**

Evidence, route by route:

| Route | Correctness evidence | Verdict |
|---|---|---|
| **Core ML / ml-stable-diffusion** | Apple's own packages + benchmarks (SD 2.1 on iPhone 13: 15 s/20 steps 512², SPLIT_EINSUM_V2, CPU_AND_NE — sourced: README table); production iOS apps shipping it (TokForge, PhoneDiffusion — sourced §2.1); in-house: RenderSpike harness Phase 0 speed/memory PASS on iPad, SD 1.5 iPhone package shipped (run André-pending); the Turbo 384² package measured on iPhone 13 mini (sourced) | **DEFAULT. Proven correct; known hazards are quality (palettization smear at ~4-bit, harness Phase 0) and fixed shapes — both Experiment 01 territory.** |
| stable-diffusion.cpp / ggml (RenderSpike, PersonaSpike) | In-house: SDXL output is **pure noise through Build 14**, correctness never established (suspects: segmented-UNet graph-cut cache handoff, FA Metal kernels); PersonaSpike iPhone 13 fails at CLIP encode. Zero correct images on any André device | **Disqualified** until a host/device proof shows a real image — per spec unknown #2. Not a DraftSpike dependency. |
| MLX (mlx-swift + community SD ports) | MLX TAESD port exists and is parity-tested vs PyTorch (sourced: mlx-swift-taesd docs); mflux proves MLX diffusion *on Mac*. No published iPhone end-to-end SD correctness/speed proof found; MLX does not use the ANE (GPU only) | Unproven on iPhone. Possible future rung-1 experiment; not v1. |
| ExecuTorch | Arm's Tiny-SD ExecuTorch build is Android/XNNPACK (sourced: HF card); iOS Core ML delegate path for diffusion is not demonstrated | Not viable for v1. |
| ONNX Runtime / DirectML-style | No ANE execution provider story for diffusion on iOS | Not viable. |

Two Core ML caveats that shape the design (both sourced):

1. **No LCM scheduler upstream.** Apple's Swift pipeline ships PNDM /
   DPM-Solver++ / DiscreteFlow only. Turbo/LCM models need the LCM
   scheduler from keijiro's fork (~180 lines, cherry-pickable — sourced:
   jivenchy card) or DPM-Solver++ at 4–8 steps as TokForge does
   (sourced: TokForge LCM card). DraftSpike carries its own scheduler
   code either way — budget it in the build plan.
2. **Shapes are baked at conversion.** Each (model × resolution) is a
   separate compiled package with its own copy of the weights on disk.
   This directly taxes the resolution cascade — see §4.2.

Conversion itself needs a Mac (coremltools; measured conversion peaks
~9.9 GB RAM for SD 1.5-class 6-bit conversions — sourced: TokForge
cards). The community packages above prove the conversions DraftSpike
needs *exist*; producing André's own (256² variants, 4-bit variants,
Tiny-SD) is Mac work at build stage — the company-MacBook question does
**not** arise here (all rung-0 candidates are neutral, non-adult stock
models), but a Mac with ~16 GB+ and agent access is still a build-stage
dependency to flag early.

---

## 4. (c) Live-preview mechanism design

### 4.1 Per-step TAESD decode

Mechanism: after each denoising step, take the scheduler's current
latent (for LCM/Turbo: the predicted x₀ latent — these samplers expose a
clean-ish latent estimate every step; for plain DPM the *noisy* latent
previews poorly, which is one more reason the lead models are
consistency/turbo-class), run the TAESD decoder, display.

- **Cost:** TAESD = 1.22M params, no attention, no GroupNorm, constant
  64-channel maps (sourced: mlx-swift-taesd docs). Desktop reference:
  ~25 ms at up to 1024² on an RTX 4090 (sourced: InvokeAI docs) — not
  transferable; on A15 at 256–384² the honest figure is
  **(device-pending)**, budgeted at ≤50 ms and designed to be skippable.
  The memory argument is stronger than the speed one: full-VAE decode of
  a 512² latent can peak ~4.5 GB in intermediates on iPhone (sourced:
  mlx-swift-taesd docs) — TAESD exists precisely to keep previews from
  becoming the jetsam risk. **The full VAE is used once, at the end (or
  at Keep), never per step.**
- **Low-level work:** (i) TAESD as a tiny Core ML model (convert the
  4.9 MB safetensors — an afternoon-class task; an MLX Swift port
  already exists as reference, MIT); (ii) fork Apple's pipeline step
  loop — the stock `generateImages` progress handler decodes with the
  *full VAE*, so DraftSpike needs its own loop over the pipeline's
  components (the components are separately loadable; the fork is the
  same class of work as the LCM scheduler port); (iii) feed TAESD the
  **raw latent, unscaled** (TAESD does not use the 0.18215 VAE factor;
  its first layer clamps — sourced: mlx-swift-taesd docs; getting this
  wrong produces washed-out previews, a known footgun); (iv) throttle:
  decode at most at display cadence, skip if a step lands <80 ms after
  the last preview (cadence falls to every-2-steps automatically —
  spec unknown #3's measured answer comes from Experiment 01).
- **Quality honesty:** TAESD is softer than the VAE and drops fine
  detail (sourced). The on-screen label must say "forming…" vs the
  final decode; Keep during forming saves the *TAESD* frame the user
  actually saw (§4.4), and the final VAE decode replaces it in place
  when the run completes.

### 4.2 Progressive resolution cascade (256 → 384 → 512)

The Core ML fixed-shape tax (§3) makes the naive cascade expensive:
three compiled UNet packages ≈ three copies of the weights on disk
(Turbo @6-bit: ~650 MB × 3). Design that respects it:

- **v1 shape:** bundle **one** native resolution (Experiment 01 picks
  256² or 384²). The "cascade" in v1 is: native draft → rung-1 package
  (512², downloaded/MBA) refines via img2img. Display upscaling of the
  TAESD frame is free and honest (it's a preview).
- **If Experiment 01 shows 256² drafts are faithful and fast**, the
  two-size bundle (256² + 384², same weights converted twice) costs
  +242 MB (Tiny-SD) / +650 MB (Turbo) — affordable only for Tiny-SD.
  Decide with Experiment 01 numbers, not now.
- **Latent hand-off between sizes:** decode stage-N image with the full
  VAE → re-encode at stage-N+1 size with the VAE encoder (img2img,
  denoise strength ~0.35–0.5). TAESD's encoder (also 4.9 MB) is the
  cheap alternative for the hand-off encode; quality difference is
  (device-pending). Latent-space upsampling without decode exists in
  the literature but not in Apple's pipeline — not v1.
- **Low-level work:** VAEEncoder package included in the rung-1 set
  (Apple's palettized set: +68.3 MB — measured here); img2img mode is
  supported by Apple's pipeline (`startingImage`, `timestepStrength` —
  sourced: COREML-SPIKE-SCOPE §3); per-size scheduler/latent plumbing
  in the forked loop.

### 4.3 Prompt re-conditioning mid-run ("steer while it forms")

- Mechanism: text-encode is a separate, cheap stage (~50–150 ms class,
  device-pending). On prompt edit during a run: re-encode, swap the
  conditioning embeddings for the *next* step, keep latent + step index
  + scheduler state. With CFG-free Turbo (guidance 0) there is no
  uncond/cond pair to keep consistent — another point for the lead.
  With LCM CFG 1–2, swap both branches (uncond stays the negative/empty
  embedding unless edited).
- Semantics to state in the UI: early steps own layout, late steps own
  detail — a prompt change at step 3 of 4 mostly re-details. The
  run record logs each re-condition (prompt hash + step) so André can
  see steering actually took effect.
- **Low-level work:** the forked step loop must own the embeddings as
  mutable run state (Apple's pipeline treats them as fixed per call —
  this is *the* reason the fork is unavoidable); debounce edits
  (~300 ms) so typing doesn't re-encode per keystroke; a "restart from
  current image" affordance (img2img at high strength) for when the
  user wants a hard steer.

### 4.4 Keep-at-any-stage

- The canvas always holds: current CGImage (TAESD frame), current
  latent, prompt(s), seed, model id, step k/N, stage resolution.
  **Keep this** snapshots exactly the displayed frame to the gallery
  (byte-identical to what was on screen — spec (c) tests this), plus a
  sidecar JSON with the full run state so the kept draft can be
  *resumed/refined* later. If the run later completes, the VAE-decoded
  final is saved as a sibling version, never silently overwriting the
  kept frame.
- **Low-level work:** atomic snapshot write (tmp + rename) so a jetsam
  mid-write can't corrupt the gallery; gallery + run records on disk
  from day one (feeds diagnostics §6 of BUILD-PLAN).

---

## 5. Is <1 s to first preview credible on iPhone 13?

Budget for the lead configuration (SD-Turbo, warm model, ANE cache warm):

| Stage | Time | Basis |
|---|---|---|
| Tokenize + CLIP/OpenCLIP encode | ~0.05–0.15 s | (estimate; component is small; device-pending) |
| Step 1 @256² (latent 32²) | ~0.20 s | (estimate: measured 384² total 2.2 s/4 steps + TE + VAE ⇒ ~0.45 s/step @384²; 256² latent area is 0.44× of 384²) |
| Step 1 @384² (latent 48²) | ~0.45 s | (derived from the measured 2.2 s total, sourced above) |
| TAESD decode + display | ~0.03–0.08 s | (estimate §4.1; device-pending) |
| **First preview @256²** | **~0.3–0.45 s** | |
| **First preview @384²** | **~0.55–0.7 s** | |
| Full draft (4 steps @384² + final VAE decode) | ~2.2 s | **(measured on iPhone 13 mini, sourced)** — inside the spec's 2–4 s draft target |

**Verdict: credible, with the two caveats of §0** (ANE compile on
first-ever run → pre-warm at first launch; and "cold launch" = app cold,
model on disk). Tiny-SD's first preview is likely comparable or faster
per step (⅓ the UNet) but its draft needs ~25 steps × CFG pairs, so its
*full* draft is the slow one (est. 6–15 s at 256², device-pending) —
the live canvas is what makes that acceptable product-wise, and
Experiment 01 measures whether its early frames are faithful enough to
engage.

Thermal: 4-step Turbo runs are ~2 s bursts — thermal pacing (SongSpike
Build 31 pattern) matters for *back-to-back seed scrubbing*, not single
drafts. The run record still samples thermal state per spec standing
rules.

---

## 6. (d) Managed Background Assets fallback

If Experiment 01 kills every bundleable candidate (nothing ≤~400 MB is
prompt-faithful), rung 0 moves to **Apple Managed Background Assets**
(iOS 26 — matches DraftSpike's floor):

- **Mechanics (sourced: Apple Background Assets docs + ASC limits):**
  asset packs are hosted by Apple (up to 200 packs / 200 GB per app),
  versioned separately from the binary, uploaded to App Store Connect
  before TestFlight/App Store distribution. Download policies per pack:
  **essential** (downloads *before first launch*), prefetch (after
  install, doesn't block launch), on-demand. The system manages
  download, update and compression; the app uses `AssetPackManager`
  (iOS 26+) + a managed downloader extension.
- **What it does to the <1 s promise:** the promise survives *at first
  use* in the common case — install completes only after essential
  packs land, so the model is on disk before the user can open the app.
  But three honest degradations: (1) install time grows by the pack
  download (~900 MB for a 512² LCM set) — the wait moves from first-use
  to install, it doesn't vanish; (2) the App Store product page shows
  the "up to" size including essential packs — a ~1 GB sticker on the
  store page; (3) edge cases (essential download interrupted, storage
  pressure eviction, TestFlight reinstall churn) can still present a
  first launch with no model — so the app still needs a true
  first-second fallback for that state: the spec's procedural
  colour/layout preview, or a genuinely tiny bundled floor model
  (Tiny-SD @4-bit, 228 MB) whose only job is those rare launches.
  **Recommended fallback shape if triggered: bundle Tiny-SD @4-bit as
  the always-there floor + MBA-essential 512² LCM/Turbo set as the real
  rung 0/1.** That keeps (a) literally true in all states.
- **What it costs the project:** pack authoring/upload becomes part of
  the release pipeline (separate from the IPA flow SketchSpike uses);
  pack updates ship without a new binary (a benefit for model swaps);
  TestFlight supports packs, so André's test flow still works. No
  spend. Decision is Experiment-01-gated — do not build the MBA path
  speculatively.

---

## 7. Risks & open questions carried into Experiment 01

1. **4-bit palettization quality** — RenderSpike harness saw smear at
   ~4.04-bit on SDXL. If 4-bit smears SD 1.5-class too, Turbo's
   bundleable form dies and Tiny-SD @6-bit (340 MB) becomes the only
   bundled shape. (Experiment 01 tests 4-bit vs 6-bit head-to-head.)
2. **ANE compile time on first run** for each converted package —
   could be minutes (Apple documents 2–3 min for full-size UNet);
   pre-warm design + measurement needed.
3. **Tiny-SD low-step faithfulness** — if its step-4/8 frames are mush,
   its live canvas shows mush for seconds; the engagement premise
   weakens even if the final is fine.
4. **LCM scheduler port** correctness (keijiro fork vs DPM++ fallback) —
   host-verifiable against diffusers reference outputs on the Mac at
   conversion time, before any device run.
5. **SD-Turbo licence** — Community License registration if this ever
   leaves spike status; fine for a TestFlight spike.
6. **Conversion Mac access** — needed at build stage (not stage 1);
   ~10 GB RAM peak per conversion, stock neutral models only.

## Sources

- HF API file listings (exact bytes, fetched 2026-12-19):
  segmind/tiny-sd, segmind/SSD-1B, stabilityai/sd-turbo,
  IDKiro/sdxs-512-0.9, madebyollin/taesd,
  latent-consistency/lcm-lora-sdv1-5,
  apple/coreml-stable-diffusion-v1-5-palettized.
- `jivenchy/sd-turbo-coreml-384-6bit` model card (A15 measurement,
  conversion flags, LCM scheduler caveat, licence notes).
- `darkmaniac7/TokForge-DreamShaper-8-LCM-CoreML-6bit` + epiCRealism
  cards (6-bit package sizes, TokForge step/CFG practice, conversion RAM).
- Apple ml-stable-diffusion README (benchmarks incl. iPhone 13 SD 2.1,
  reduceMemory, chunking, scheduler set) via RenderSpike
  COREML-SPIKE-SCOPE.md §3–4 and the archived README.
- madebyollin/taesd repo + mlx-swift-taesd docs (TAESD size, scaling
  convention, iPhone VAE-peak motivation); InvokeAI TAE preview docs
  (decode cost class, LCM-preview latent behaviour).
- SDXS paper, arXiv 2403.16627 (params, 1-step, CLIP/FID).
- BK-SDM / distill-sd repo (Tiny/Small UNet param counts).
- Apple Background Assets documentation + App Store Connect size-limit
  references (essential/prefetch/on-demand, 200 packs / 200 GB).
- In-house: `~/memory/topics/apps.md` (RenderSpike Core ML harness,
  PersonaSpike, SongSpike memory limits), `~/workspace/renderspike/
  COREML-SPIKE-SCOPE.md`, SketchSpike BUILD-1-RECORD.md.
