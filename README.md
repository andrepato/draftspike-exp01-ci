# DraftSpike — zero-wait live image generation (iPhone)

Commissioned 2026-12-19 by André. Spec:
`~/workspace/goals/draftspike-zero-wait-live-image-generation-iphone-app/files/DRAFTSPIKE-SPEC-v1.md`

Stage 1 (research, 2026-12-19) deliverables:

- `RESEARCH.md` — candidate stacks with real sizes, engine verdict
  (Core ML), live-preview design, Managed Background Assets fallback.
- `EXPERIMENT-01.md` — the precision/size floor test: fixed prompts,
  candidates, measurements, kill criterion. Host portion partially run.
- `BUILD-PLAN.md` — v1 sequence (gated on Experiment 01).
- `host-exp01/` — what was actually run on this VM (TAESD inspection,
  size verification) with provenance notes.

**Lead rung-0 candidate:** SD-Turbo Core ML 6-bit @384² (measured
~2.2 s/image on iPhone 13 mini) / 4-bit @256² (~608 MB projected).
**Challenger:** Tiny-SD 6-bit + TAESD (~340 MB). **Next step:**
Experiment 01's Mac conversion + device harness (see EXPERIMENT-01 §7).
