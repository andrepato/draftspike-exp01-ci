# Vendored: apple/ml-stable-diffusion + LCM scheduler

- Base: apple/ml-stable-diffusion @ ea2805dc1945be20561c77e5f6d1d9a5a637cda2 (main, 2026-09-11)
- Patch: keijiro/ml-stable-diffusion commit bd0cb9ef0490bbcd146509361911ffafe366de97
  ("LCM scheduler addition"), cherry-picked 2026-12-19; the three
  conflicts were each an added `case` in a scheduler switch and were
  resolved by keeping BOTH cases (discreteFlowScheduler from Apple
  main + lcmScheduler from the patch). Resulting commit:
  a1fbc8d9dfddd744cbef676535e13b950f5ce145.
- The patch file is preserved at
  ~/workspace/draftspike/conversion/lcm-scheduler.patch and can be
  re-applied to a fresh Apple checkout instead of using this copy.
- Trimmed for the harness: only the Swift library remains
  (swift/StableDiffusion + this Package.swift, CLI/tests/assets/
  python removed — the conversion workflow checks out its own
  ml-stable-diffusion at the conversion ref).
- Why vendored: upstream Apple has no LCM scheduler (needed by
  SD-Turbo / LCM candidates); keijiro's fork tag 1.2.0 predates
  Apple's batch-1 UNet support (guidance < 1 path), which the A1
  anchor package (batch-1 UNet) requires. Apple main + this patch is
  the combination the A1 publisher documents.
- Build 6 addition (2026-12-27, DraftSpike fork, in
  pipeline/StableDiffusionPipeline.swift only): staged parallel
  resource loading — `ComponentLoadTiming`,
  `loadStage1Resources(onComponentLoaded:)` (text encoder + UNet
  concurrently), `loadStage2Resources(onComponentLoaded:)` (VAE
  decoder + optional components concurrently), and an explicit
  `decoder.loadResources()` at the top of `decodeToImages` so a
  generation reaching decode before stage 2 lands waits for the
  VAE instead of failing. Upstream `loadResources()` is untouched.
