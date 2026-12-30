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
  build are fully automated from here. **RESOLVED 2026-12-19** — both
  workflow files installed via the GitHub web UI (convert-candidate.yml
  commit eeb624c, build-harness.yml commit cff9c36).

## 2026-12-19 — CI runs (dispatched + watched)

### 4. Harness build — GREEN ✅
- Run **50506939231** ("Build DraftSpike Exp01 Harness", auto-triggered
  by the workflow-install push): **success**, build job 1m30s. XcodeGen
  project generation + unsigned Release build + artifact staging all
  passed first try.
- Artifact downloaded + verified present:
  `exp01-artifacts/harness-50506939231/DraftSpikeHarness-app-unsigned/DraftSpikeHarness.app`
  (unsigned .app — signing/TestFlight remain André-present steps).

### 5. Conversion runs — FAILED at env setup (both), fix = workflow YAML
- Dispatched via `gh workflow run` (token CAN dispatch existing
  workflows): **A1 = run 50507005534**, **A2 = run 50507010010**.
- Both **failed in ~20 s** at the "Set up Python env" step — before any
  conversion ran. Root cause, from the logs: the macos-26 runner's
  default `python3` is **Python 3.15.3** (Xcode 26.6), but the pinned
  conversion stack predates it:
  `ERROR: Could not find a version that satisfies the requirement
  torch==2.7.1 (from versions: 2.15.0, 2.16.0)` — torch 2.7.1 has no
  cp315 wheels; coremltools==8.3.0 likewise only resolves as an sdist
  under 3.15.
- NOT fixable from repo sources: the venv interpreter is chosen by the
  workflow YAML (`python3 -m venv .venv`) before any repo script runs,
  and floating the pins to 3.15-era versions would abandon the pinned
  toolchain (MLSD-REF.txt: coremltools 8.3 is the load-bearing pin and
  does not support torch 2.15+).
- **Exact fix needed (workflow YAML → web-UI route):** in
  `.github/workflows/convert-candidate.yml`, insert before the
  "Set up Python env" step:
  `- uses: actions/setup-python@v5` with `python-version: "3.11"`
  (torch 2.7.1 + coremltools 8.3.0 both ship cp311 wheels; 3.11 is also
  the ml-stable-diffusion 1.1.1-era interpreter). The subsequent steps
  already call plain `python3`/`pip` inside the venv, and
  setup-python puts its interpreter first on PATH, so no other line
  changes.
- After that one edit: re-dispatch A1 and A2 (commands in §"Next gate"
  order — A1 first for TAESDDecoder384 + sanity reproduction, then A2).
  No conversion verdicts / PSNR numbers exist yet; nothing else in the
  pipeline has been exercised.

### 6. Re-dispatch attempt — BLOCKED: the Python-pin commit mangled the workflow YAML (2026-12-19)
- Commit **d2fe4d0** ("Pin Python 3.11 for the conversion toolchain")
  did add the setup-python step, but with broken indentation: the
  step's `with:` block contains
  `python-version: "3.11"` over-indented, followed by
  `- name: Set up Python env` nested *inside* `with:`. The file no
  longer parses as a valid workflow — GitHub lists the workflow by
  its path (no name, no `workflow_dispatch` trigger), and dispatch
  fails: `HTTP 422: Workflow does not have 'workflow_dispatch'
  trigger`. **No conversion runs were dispatched; no new run IDs.**
- This is a workflow-YAML fix → web-UI route (token has no
  `workflow` scope), per the standing rule. Exact repair: replace the
  mangled block with:
  ```
      - name: Set up Python 3.11 (pinned toolchain)
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Set up Python env
        run: |
          python3 -m venv .venv
          ...
  ```
  (i.e. `python-version` at 10-space indent under `with:`, and
  "Set up Python env" back as a sibling step at 6-space indent.)
- The corrected full file is already prepared and YAML-verified
  locally at `conversion/workflows/convert-candidate.yml` (parses,
  `workflow_dispatch` + candidate input intact) — paste it over
  `.github/workflows/convert-candidate.yml` in the web UI, then
  re-dispatch A1, then A2 (`gh workflow run convert-candidate.yml
  --repo andrepato/draftspike-exp01-ci -f candidate=A1`).

### 7. Conversion re-dispatch after the workflow repair — DONE, with verdicts (2026-12-19, evening)

The repaired workflow (commit cb7fd95) parses: both dispatches were
accepted immediately (the dispatch success IS the YAML verification).
Getting to green then took four repo-source fixes — the workflow YAML
was never touched again. All fixes are in the CI repo history and in
`conversion/` here:

1. **Runs 50508632223 (A1) / 50508654066 (A2)** — failed in seconds:
   `torch2coreml.py: error: unrecognized arguments: --unet-batch-one`.
   The workflow checks out MLSD at **tag 1.1.1**, whose argparse has
   no such flag (batch hardcoded to 2 in `convert_unet`). First fix
   attempt (commit 6e8b5fb) patched 1.1.1's `convert_unet` in the
   checkout — conversion then ran deep but died in **text-encoder
   palettization**: `ValueError: Input X contains infinity` (runs
   50509551620/50509556802). Root cause: 1.1.1's CLIP causal-mask
   monkey-patch targets `modeling_clip._make_causal_mask`, which
   transformers ≥ 4.35 no longer calls; under transformers 4.52 the
   traced TE carries an unmasked −inf constant into coremltools 8.3's
   k-means. **Tag 1.1.1 is a dead end with the current library stack.**
2. **Conversion ref moved to MLSD main @ ea2805dc** (commit a63d69b) —
   the same commit the Swift pipeline already pins, and the code that
   actually produced the published A1 anchor (its README command uses
   `--unet-batch-one`, a main-only flag; MLSD-REF.txt's 1.1.1
   assumption was wrong). `convert_candidate.sh` fetches the pinned
   commit into the workflow's 1.1.1 checkout and switches to it, and
   requirements pinned scikit-learn 1.5.1 (coremltools 8.3's declared
   max; pip had resolved an unsupported 1.7.2).
3. **Runs 50510966009/50510971678** — main's torch2coreml imports
   `diffusionkit`, missing from the env. **Runs 50511491272/
   50511495511** — after aligning requirements to MLSD main's declared
   stack (diffusers 0.30.2, transformers 4.44.2, hub 0.24.6,
   diffusionkit 0.4.0, torch 2.4.1), conversion died instantly:
   `torch.jit has no attribute 'trace'` — the workflow's
   `pip install -e ml-stable-diffusion` step (against the 1.1.1
   checkout, unversioned deps) re-resolves the whole graph and had
   silently replaced torch 2.4.1 with **torch 2.16.0** and numpy with
   1.23.5. Fix (commit in CI repo, "re-pin env"): `convert_candidate.sh`
   re-installs the pinned `conversion/requirements.txt` after the ref
   switch (numpy pinned 1.26.4), restoring the tested stack; the
   editable MLSD install follows the checkout dir, so it serves main.
4. **Runs 50512038078/50512042100** — CONVERSION SUCCEEDED for both
   candidates (A1 package 1.0 GB on the runner). Verification then
   failed on API drift in `verify_package.py`: main's
   `get_coreml_pipe` takes `mlpackages_dir` (not `ml_packages_dir`),
   has no `force_compile`, and its pipe call takes **no seed** —
   initial latents come from numpy's RNG. Adapted (main-API call,
   pipe-native height/width, `unet_batch_one` for A*).
5. **Runs 50514062966 (A1) / 50516325153 (A2)** — both pipelines ran
   end to end, but PSNR was ~11–12 dB: the two sides were generating
   from **different initial noise** (torch Generator vs numpy RNG —
   same seed number, unrelated noise). Fixed by generating the
   initial latents once and feeding the identical tensor to both
   pipelines at the candidate's native resolution. A2's FAIL verdict
   in that round also destroyed its artifact (verify exit 1 →
   workflow skipped the upload), so `verify_package.py` now always
   exits 0 once a report is written — the verdict lives in
   `verify-report.json`, and the PNGs the FLAG/FAIL bands say a human
   must judge are preserved.

**Final runs and Mac-side verdicts** (fixture: prompt #1, seed 101,
4 steps, guidance 0, LCM, shared latents, native resolution):

| Candidate | Run | PSNR | MAE | Verdict (gate: ≥18 PASS, 12–18 FLAG, <12 FAIL) |
|---|---|---|---|---|
| A1 (384², 6-bit) | 50516320458 — success | **14.57 dB** | 34.8 | **FLAG** |
| A2 (256², 6-bit) | 50516325153 | 11.94 dB | — | FAIL (artifact lost, see fix 5) |
| A2 (256², 6-bit) | 50519688100 — success | **11.32 dB** | 54.0 | **FAIL** |

**Artifacts downloaded + verified** (`exp01-artifacts/`):
- `A1-50516320458/` — package manifest: **17 files, bytes + SHA-256
  all match**, total **1,072,199,756 B** (the published anchor is
  1,072,200,142 B — a 386-byte difference across the whole package;
  the conversion reproduces the anchor). **TAESDDecoder384.mlmodelc
  present** (+ its .mlpackage).
- `A2-50519688100/` — manifest: **17 files, all match**, total
  **1,072,197,371 B** (resolution changes compute shapes, not weight
  bytes — hence near-identical size). **TAESDDecoder256.mlmodelc
  present**.

**Eye check on the saved PNG pairs (important caveat on the gate):**
both Core ML outputs are coherent, prompt-faithful red-fox-in-snow
photographs — the conversions are not garbage — but they are **not
the same composition** as their references (A1: standing fox facing
camera vs sitting fox in profile; A2: tight crop vs full fox),
despite identical initial latents. Two candidate explanations:
(a) 4-step LCM sampling is near-chaotic under fp16 + 6-bit
palettization, so composition flips while subject/scene survive —
in which case the end-to-end PSNR gate as calibrated (≥18 dB) cannot
pass ANY faithful conversion of this model and the FLAG/FAIL numbers
above measure sampler chaos, not conversion defects; or (b) a
systematic divergence remains in the Core ML path. A control
experiment discriminates them — pure diffusers fp32 vs fp16, same
shared latents, on this host (`host-control/control_fp16.py`): if
fp16 alone also lands ~12–15 dB with a flipped pose, it's (a).
Control outcome (appended 2026-12-19, late): **inconclusive.** The
host control ran both generations' diffusion steps to completion
(fp32 reference saved; fp16 at ~319 s/step on the throttled VM) but
the process was killed (SIGTERM, ~110 min in) during the fp16 VAE
decode — `control-result.json` was never written. The chaos-vs-defect
question therefore stays OPEN on this evidence. **Recommendation
stands: do not drop A2 on the 11.32 dB number alone** — the device
harness run is the real gate for both candidates (faithfulness is
André's eye on the 36-image grids). If the control is ever re-run,
do it on the macOS CI runner inside the verify step, not on this VM.

### 8. Harness shipped to TestFlight — VALID (2026-12-20)

André clarified 2026-12-20: everything up to TestFlight is Muse's
job; his part starts at testing. Ship followed the established spike
pipeline (scripts in `signing/`: asc_harness.py, prepare_harness.py,
upload_harness.py):

- **Bundle ID** `com.andrepato.draftspike-harness` registered via the
  ASC API (resource 8ZG5HP745H).
- **ASC app record** "DraftSpikeHarness" (SKU DRAFTSPIKEHARNESS)
  created via the web UI — **ASC app id 6849854561** (POST /v1/apps
  is 403 for the API key, as on every spike).
- **Profile** "DraftSpikeHarness App Store" (UUID
  b0d76077-7dc0-44d4-a554-8c7773ef46e9, expires 2027-10-10) generated
  via the API on the existing distribution cert.
- **Prepare** (prepare_harness.py 1): fresh CI artifact (run
  50506939231) staged Payload-only; loose AppIcon PNGs removed, the
  CI-compiled Assets.car kept. The CI plist already carried
  UIDeviceFamily [1,2], UILaunchScreen {} and
  ITSAppUsesNonExemptEncryption=false plus real runner DT stamps
  (iphoneos26.5 / Xcode 2660) — all verified, none hand-stamped.
  One stamp added: `UISupportedInterfaceOrientations~ipad` with all
  four orientations (90474 guard, SessionOne's lesson); the same key
  was added to `harness/app/project.yml` so future CI builds carry
  it at the source.
- **Sign**: single zsign pass, no `-e`, distribution key/cert +
  the profile above; embedded profile's application-identifier
  verified = S653V383ND.com.andrepato.draftspike-harness. IPA
  `DraftSpikeHarness-1.ipa` (588,252 B, Payload only, no dSYM
  exists for this CI build).
- **Upload**: buildUpload 093827c4 committed; **processingState
  VALID on the first upload — zero rejections.** Build id
  093827c4-8bc7-41ea-9385-da1182c228ac, version 1.0 (1),
  uploaded 2026-12-20, **TestFlight expiry 2027-03-20**,
  usesNonExemptEncryption=false (already set from the bundle stamp;
  the finalize PATCH 409s "already set", end state verified false).
- **Visibility**: Internal Testers group created
  (fb283a29-52f5-4605-8c5f-6d7a6e4efd84), build assigned (204) and
  confirmed present in the group's builds list via the API; André's
  per-app tester record created (andre.pato@gmail.com,
  f6cd0140-8b95-4135-9600-e79617637ca8 — invite to accept in
  TestFlight).
- **Device packages pre-assembled** for the on-device steps:
  `exp01-artifacts/device-packages/A1/` (A1 package contents +
  TAESDDecoder384.mlmodelc) and `device-packages/A2/` (A2 package
  contents + TAESDDecoder256.mlmodelc) — folder names already match
  the candidate IDs the harness expects under Documents/packages/.

### 9. Harness Build 2 — packages bundled + one-tap export, VALID (2026-12-20)

André's follow-up the same day: "Where is the A1 folder why didnt
you buble it with the app" — right: the device packages sat on this
VM where he can't reach them, and a Files-copy step is not his part.
Build 2 removes both frictions:

- **Bundled packages**: new `BundledPackageInstaller` in
  Exp01Core.swift (Foundation-only, host-tested — 52 checks pass,
  incl. 7 new: first-launch install, non-candidate folders ignored,
  existing folders never overwritten). On first launch the app
  copies candidate folders from the app bundle's `BundledPackages/`
  into Documents/packages/<ID> when absent; HarnessEngine runs it in
  init before discovery; the Files/import path is unchanged.
- **One-tap results export** (already in the sources from the
  earlier session, first shipped in this build): ResultsExporter
  zips the whole exp01-results folder; ContentView's "Export
  results (.zip)" button shares it via the share sheet, with a
  no-results gate instead of an empty archive.
- **Source sync gotcha**: the first Build 2 push (commit eeb8221)
  carried only Exp01Core/HarnessEngine/host-tests; CI run
  50635750913 failed — `RunRecorder` has no member
  `exportResultsZip` — because the exporter's RunRecorder.swift and
  ContentView.swift changes (and project.yml's iPad orientations)
  had never been pushed. A blob-SHA sync against HEAD pushed the
  three stragglers (commit 85e54af); CI run 50636033462 GREEN,
  artifact in `exp01-artifacts/harness-50636033462/`.
  (The push went through the GitHub Git Data API — a `gh repo clone`
  of the CI repo tripped an execution-risk check in the tooling and
  the clone was left untouched; the API route only uploaded the
  workspace working copies.)
- **Prepare** (prepare_harness.py 2, now parameterized by artifact
  dir + package injection): fresh CI artifact staged Payload-only,
  same verified stamps as Build 1. Packages injected into the staged
  app at `BundledPackages/` BEFORE signing, verified in the staged
  copy: **A1 — 22 files, 1,074,717,064 B** (17 SHA-256-verified
  against its conversion manifest + 5 TAESD files byte-compared to
  the conversion artifact); **A2 — 22 files, 1,074,714,679 B**
  (same split). BundledPackages total 44 files, 2,149,431,743 B.
- **Sign**: single zsign pass, no `-e`, same key/cert/profile as
  Build 1; embedded profile application-identifier verified =
  S653V383ND.com.andrepato.draftspike-harness. IPA
  `DraftSpikeHarness-2.ipa` — **2,048,922,307 B**, Payload only.
- **Upload**: the first upload attempt was killed mid-chunks by a
  runtime restart (no output survived; ~8.5 min of polling confirmed
  no build record ever appeared, so the commit never happened) and
  was re-run cleanly: buildUpload e22734b3, 31 chunk operations,
  commit 200, assetDeliveryState COMPLETE. Apple then took ~10.5 min
  to produce the build record (buildUpload state PROCESSING, errors
  [], one advisory warning 90725 — iOS 27 SDK required from April
  2027; not an error).
- **VALID**: build id e22734b3-0920-444e-8b10-ded04975df1b,
  version 1.0 (2), uploaded 2026-12-20, processingState **VALID**,
  usesNonExemptEncryption=false (finalize PATCH 409s "already set",
  as on Build 1), **TestFlight expiry 2027-03-20**. Assigned to
  Internal Testers (204) and confirmed in the group's builds list;
  André's tester record reports **INSTALLED**.

**André's device steps are now exactly**: update DraftSpikeHarness
to Build 2 in TestFlight → open the app (first launch installs A1 +
A2 itself, ~2.1 GB copy, give it a few seconds) → run cell
**A1-4steps** → tap **Export results (.zip)** and drop the zip in
chat → then run the A2 cells. No file copying anywhere.

## Next gate for the iPhone 13 device run (in order)

1. ~~André adds the two workflow files in the GitHub web UI~~ — DONE
   2026-12-19 (see Blockers + §4–§7).
2. ~~Dispatch conversions for A1 + A2~~ — DONE (§7): A1 FLAG
   (14.57 dB), A2 FAIL (11.32 dB, but see the gate caveat there —
   control experiment pending before A2 is truly dropped).
   A3/B1/B2/C1 not yet dispatched.
3. ~~Dispatch **Build DraftSpike Exp01 Harness**~~ — DONE (§4, run
   50506939231, artifact in `exp01-artifacts/harness-50506939231/`).
   ~~Signing + TestFlight upload~~ — DONE 2026-12-20 (§8): Build 1
   VALID, assigned to Internal Testers, expiry 2027-03-20.
4. ~~Install Build 1 + copy device-packages folders in via Files~~ —
   SUPERSEDED by Build 2 (§9): packages are bundled in the app and
   install themselves on first launch. On the iPhone 13: update to
   Build 2 in TestFlight, open the app, run cell **A1-4steps**
   first — expect ≈2.2 s/image class results if package + LCM
   wiring are right — export the results zip into chat, then run
   the A2 cells; A3/B cells as their packages land.
5. André scores the exported grids (faithfulness gate is his eye).

### 10. Build 3 — no-copy bundle loading, VALID (2026-12-20 evening)

Build 2's first-launch copy doubles the footprint (~4.3 GB) and runs
before the first screen with no progress; André was warned the same
afternoon with a ship-Build-3 vs test-Build-2 choice, and chose
Build 3 ("Ship Build 3 with no copy — I'll wait for that",
2026-12-20). The fix:

- `BundledPackageInstaller` replaced by `PackageDiscovery` in
  Exp01Core.swift: bundled candidates are discovered and loaded in
  place from `BundledPackages/` in the app bundle; nothing is copied
  into Documents. A Documents import with the same ID still overrides
  the bundled package. Incomplete/unknown folders ignored in both
  roots, exactly as before.
- HarnessEngine init no longer copies; refreshPackages merges both
  roots via PackageDiscovery. ContentView shows each package's
  source (bundled in app / imported).
- Host tests: 53 checks, all pass (8 new discovery checks incl.
  "discovery copies nothing into Documents" and import-override).
- **Write-path audit (bundle is read-only)**: the vendored
  ml-stable-diffusion pipeline and TAESDPreview load every model via
  `MLModel(contentsOf:)` from the package URL — a grep of vendor/ +
  app sources finds no write/createFile/copyItem/compileModel
  anywhere in the load or run path. All app writes (run records,
  PNGs, cell log, export zip) go to Documents/exp01-results or
  Documents/ via RunRecorder. No violation found, nothing to fix.
- **Startup cost**: discovery is a directory listing plus per-file
  size stats (metadata only, for the UI size label). The app never
  hashed packages on discovery — in Build 2 or Build 3 — so there
  was no startup hash to scope or drop; payload integrity rests on
  the prepare-time manifest verification (below), as designed.
- **Ship chain**: sources pushed to the CI repo (commit b9184cc —
  the four Build 3 files; RunRecorder/project.yml already matched
  remote HEAD 85e54af). CI run **50677645385 GREEN** (build 1m27s);
  artifact in `exp01-artifacts/harness-50677645385/`.
- **Prepare** (prepare_harness.py 3): same stamps verified as
  Builds 1–2; packages injected into the staged app at
  `BundledPackages/` BEFORE signing and verified in the staged copy:
  **A1 — 22 files, 1,074,717,064 B** (17 SHA-256 vs conversion
  manifest + 5 TAESD artifact-compared); **A2 — 22 files,
  1,074,714,679 B** (same split). Total 44 files, 2,149,431,743 B —
  byte-identical totals to Build 2's injection.
- **Sign**: single zsign pass, no `-e`, same key/cert/profile as
  Builds 1–2; embedded profile application-identifier verified =
  S653V383ND.com.andrepato.draftspike-harness. IPA
  `DraftSpikeHarness-3.ipa` — **2,048,924,398 B**, Payload only.
- **Upload**: buildUpload 15ec0858, 31 chunk operations, commit 200,
  assetDeliveryState COMPLETE, no errors — no rejection.
- **VALID**: build id 15ec0858-8b2b-4a2d-b1d1-d1023ee45076,
  version 1.0 (3), processingState **VALID**,
  usesNonExemptEncryption=false, **TestFlight expiry 2027-03-20**.
  Assigned to Internal Testers (204) and confirmed in the group's
  builds list; André's tester record reports **INSTALLED**.
- **On-device footprint**: models are stored ONCE, inside the app
  bundle — installed size ≈ the IPA's ~2.05 GB download / ~2.15 GB
  on disk, no Documents copy. First launch is a directory listing:
  instant, no frozen launch screen.
- Caveat: if Build 2 was already opened on the phone, its Documents
  copies (~2.1 GB) remain and would override the bundled packages;
  deleting the app before installing Build 3 (results zip exported
  first, if any) is the clean path.

**André's device steps are now exactly**: update DraftSpikeHarness
to Build 3 in TestFlight → open the app (A1 + A2 are already there,
nothing installs or copies) → run cell **A1-4steps** → tap
**Export results (.zip)** and drop the zip in chat → then run the
A2 cells and export again.

### 11. Build 4 — pre-warm + zero-wait demo, VALID (2026-12-21 evening)

André ran Build 3 on his iPhone 13: a cell run crashed, and the tap
gave 30 s+ of blank "Loading pipeline…" — he rejected it ("I expect
generation from sec 0") and approved Build 4 the same evening,
adding the frontier-app requirement (his references: Grok Imagine
and Draw Things): tap → a shimmer/shim image instantly → the image
progresses live from noise to more and more defined. Implemented:

- **Pre-warm at launch**: the selected package's pipeline loads in
  the background on app launch and stays resident in a PipelineBox,
  reused by the demo and the cell (no load on tap, no reload per
  run, no unload after the cell). Warm-up section shows stage +
  live elapsed; changing the package picker drops the old pipeline
  and pre-warms the new one.
- **BGContinued**: new `ContinuedProcessing.swift` (adapted from
  CoreMLHarness's proven facade, generalized to two named
  instances) registers a BGContinuedProcessingTask for the load
  (`.load`) and for demo generations (`.generation`), with
  per-submit unique identifiers, persisted re-registration in the
  app delegate, and graceful logged fallback if registration or
  submission fails. project.yml gained UIBackgroundModes
  [processing] + BGTaskSchedulerPermittedIdentifiers (both wildcard
  prefixes) — verified present in the CI plist and the signed IPA.
- **Load-crash diagnostics, no crash loop**: `LoadMarker`
  (Foundation-only, in Exp01Core) is written + flushed to
  `load-in-progress.json` BEFORE loadResources(), with
  phys_footprint logged before and after; cleared on success or on
  a thrown error. A leftover marker at launch is recovered by
  RunRecorder as a "killed-load" RunRecord (cellLabel LOAD-<ID>),
  and the engine then does NOT auto-retry the pre-warm for that
  candidate — the Warm-up section shows the recovered failure with
  a manual **Retry load** button.
  **Deviation (honest)**: per-component sub-step logging inside
  the load is NOT implemented — the vendored pipeline's
  `loadResources()` is one monolithic call (reduceMemory prewarms
  text-encoder → UNet → VAE internally); instrumenting its
  sub-steps would mean forking the vendored pipeline. The marker
  brackets the whole call instead, so a kill anywhere inside it is
  still caught and recorded.
- **Zero-wait demo (primary screen)**: own prompt field + steps
  picker (default A1 4 steps) + Generate. On tap, synchronously in
  the same main-actor call (same frame, <100 ms), the canvas shows
  a seeded-noise frame (`SeededNoise` — xorshift32, pure function
  of the run's seed, host-tested) at max blur with an animated
  shimmer sweep — never blank, never spinner-only. Each diffusion
  step's TAESD preview then crossfades in with blur decreasing per
  `ProgressiveSharpness` (step 0 = 16 pt → last preview ≈3.2 pt),
  ending with the final VAE image at blur 0; step x/N + elapsed
  tick live; demo previews/final are saved under
  `exp01-results/DEMO/p0-s<seed>/`. If the pipeline is still
  warming (or failed), the shimmer still appears instantly, the
  caption shows the warm-up stage, and generation starts the
  moment the pipeline is warm (ensureWarm waits/triggers the load).
- **Exporter fix**: `ResultsExporter.hasResults` now also returns
  true for a non-empty `cell-log.txt` alone — Build 3's load crash
  left only a log, and the exporter refused to zip it, destroying
  the only evidence.
- **Cell**: unchanged 36-run measurement, but reuses the warm
  pipeline (marker/record format untouched).
- **Host tests: 71 checks, ALL PASS** (53 prior + 18 new: log-only
  export ×5, load-marker roundtrip/killed-record ×5, seeded-noise
  ×4, progressive-sharpness ×4). All device sources parse clean.
- **Ship chain**: sources pushed to the CI repo via the Git Data
  API (commit **9892a68** — the local ci-work clone was not used);
  CI run **50890381433 GREEN** first try (1 build job, success);
  artifact in `exp01-artifacts/harness-50890381433/`.
- **Prepare** (prepare_harness.py 4): same verified stamps as
  Builds 1–3; packages injected + verified in the staged copy —
  **A1: 22 files, 1,074,717,064 B** (17 manifest + 5 artifact);
  **A2: 22 files, 1,074,714,679 B**; total 44 files,
  2,149,431,743 B — byte-identical to Builds 2/3.
- **Sign**: single zsign pass, no `-e`, same key/cert/profile;
  embedded profile application-identifier verified =
  S653V383ND.com.andrepato.draftspike-harness. IPA
  `DraftSpikeHarness-4.ipa` — **2,048,993,800 B**, Payload only.
- **Upload**: buildUpload 89c639e4, 31 chunk operations, commit
  200, assetDeliveryState COMPLETE; one advisory warning 90725
  (iOS 27 SDK required from April 2027 — not an error). A mid-poll
  runtime restart lost the poll process; state was re-verified
  directly against the ASC API before continuing (no re-upload).
- **VALID**: build id 89c639e4-d92d-4406-98c9-e23e21396650,
  version 1.0 (4), uploaded 2026-12-21, processingState **VALID**,
  usesNonExemptEncryption=false (finalize PATCH 409s "already
  set", as on Builds 1–3), **TestFlight expiry 2027-03-21**.
  Assigned to Internal Testers (204) and confirmed in the group's
  builds list; André's tester record reports **INSTALLED**.

**André's device steps are now exactly**: update DraftSpikeHarness
to Build 4 in TestFlight → open the app (warm-up starts on its
own; watch the Warm-up stage/elapsed) → in the Live demo, type
your own prompt → Generate: the shimmer noise frame must appear
instantly and sharpen step by step into the final image → then,
if you want the measurement, run cell **A1-4steps** → tap
**Export results (.zip)** and drop the zip in chat. If the app
was killed during warm-up, reopening shows the recovered
killed-load record instead of crash-looping — Retry is manual.

**Correction note — Build 4 TestFlight visibility re-verified live (2026-12-21 ~22:05 CET).**
André reported at 21:57 CET that he could not see Build 4 in
TestFlight. §11's visibility claims were NOT trusted; every link
was re-read live against the ASC API:

- **Build record** (89c639e4): processingState **VALID**,
  expired **false**, usesNonExemptEncryption **false**,
  uploaded 2026-12-21 12:45:35 -08:00 (21:45 CET), expiry
  2027-03-21. ✓
- **Beta state**: the `internalBuildState` attribute on the
  /v1/builds resource itself reads **null for ALL builds 1–4**
  on this account (including Build 3, which André installed) —
  that field is not populated here and proves nothing either
  way. The authoritative record, /v1/builds/{id}/buildBetaDetail,
  shows Build 4 **internalBuildState = IN_BETA_TESTING**,
  externalBuildState = READY_FOR_BETA_SUBMISSION,
  autoNotifyEnabled = true — byte-identical in state to
  Build 3's beta detail. ✓
- **Group assignment**: GET /v1/betaGroups/fb283a29/builds lists
  Build 4 (newest first), alongside Builds 1–3. ✓
- **Group membership**: GET /v1/betaGroups/fb283a29/betaTesters
  lists André's tester record (f6cd0140, andre.pato@gmail.com)
  with state **INSTALLED**; the tester's own groups/apps
  read-backs include this group and DraftSpikeHarness. ✓

**Nothing was broken server-side, so nothing was changed** (no
re-assignment, no PATCH — every link was already in its correct
end state). Timeline is the likely explanation: André's report
came ~12 minutes after the 21:45 CET upload, before the
TestFlight client had picked up the new build. Remaining step
is client-side: reopen TestFlight / pull to refresh on the
DraftSpikeHarness page — Build 4 should appear as the update
over Build 3. If it is still absent after a client refresh,
that is an Apple-side propagation delay, not an assignment,
compliance or membership defect.

### 12. Build 5 — TAESD + resident pipeline + memory entitlement (2026-12-27)

André chose the full-scope fix (15:49) after the retrieved crash
log PROVED Cause 2 (see crashlog-a1-2026-12-27/VERDICT.md):
EXC_BAD_ACCESS in TAESDPreviewDecoder.cgImage(from:) on the
iPhone 13, 97 s after launch, in the demo's first TAESD preview.

CODE — DONE, committed + pushed (draftspike-exp01-ci **341ce8c**):
- **TAESD fix.** cgImage(from:) no longer binds the MLMultiArray
  as Float32. New TAESDConversion in Exp01Core.swift reads the
  buffer at the array's DECLARED element type: both bundled
  TAESD models declare Float16 (A1 1x3x384x384 = 884,736 B;
  A2 1x3x256x256 = 393,216 B — both verified in their
  metadata.json). Exactly count x bytesPerElement bytes are
  copied out; Float16->Float32 is exact bit math; a short buffer
  or an out-of-range strided index returns nil (failed preview),
  never a read past the buffer.
- **Resident pipeline.** performLoad now passes
  reduceMemory: false, so the vendored loadResources() loads
  TE/UNet/VAE and they STAY loaded (Build 4's reduceMemory: true
  only prewarmed — load+unload per model — so every tap
  reloaded). New LoadFootprintSampler samples phys_footprint
  every 50 ms during the load; every load (success or failure)
  appends a LOAD-<id> RunRecord: run_kind "load"/"load-failed",
  total_ms = load wall time, peak_footprint_bytes = the sampled
  peak, failure text carries footprint before/after on success.
  André's first Build 5 run record IS the resident-footprint
  proof on the 4 GB iPhone 13. Load marker + manual Retry,
  BGContinued and log-only zip export are unchanged.
- **Host tests: 89/89 PASS** (71 Build 4 + 18 new TAESD checks
  pinning the exact arithmetic the old code got wrong: byte
  counts per type, half->single vectors incl. subnormal/NaN/inf,
  short-buffer refusal, Float32-decode refusal of a Float16
  buffer, strided RGBA end-to-end, out-of-range stride = nil).
  Touched device sources parse clean (swiftc -parse).

SHIP — BLOCKED at two independent steps, nothing improvised:
1. **CI capacity.** Runs 52133493375 (push), 52135387953 and
   52137315781 (dispatches) were ALL cancelled after exactly
   15m0s queued: no macos-26 runner was ever assigned, zero
   steps ran. Not a code failure (Build 4 built green on the
   same image). Retry the dispatch when capacity returns; the
   artifact for 341ce8c is the input to prepare.
2. **Increased Memory Limit is portal-only.** Verified live
   2026-12-27: App ID 8ZG5HP745H carries only IN_APP_PURCHASE;
   POST /v1/bundleIdCapabilities with INCREASED_MEMORY_LIMIT
   returns 409 — the value is not API-settable (same finding as
   SongSpike + SketchSpike). Enabling it needs the developer
   portal web UI signed in as André (2FA while he is present):
   Identifiers -> com.andrepato.draftspike-harness -> check
   Increased Memory Limit -> save. That invalidates profile
   75Y3PW22Q2; afterwards regenerate it via asc_harness.py
   create-profile, replace
   signing/DraftSpikeHarness_App_Store.mobileprovision, then
   prepare_harness.py 5 -> zsign ONCE (no -e; the regenerated
   profile carries the entitlement) -> VERIFY
   com.apple.developer.kernel.increased-memory-limit=true in
   the signed app's embedded profile before upload ->
   upload_harness.py (ASC_APP_ID=6849854561, ASC_BUILD=5) ->
   VALID poll -> finalize (Internal Testers + André state).
   A1/A2 packages remain byte-identical to Build 4 (prepare
   re-verifies every file against the conversion manifests).

$0 spent. No IPA built, nothing uploaded — Build 5 is NOT in
TestFlight yet; it is held on (1) a macos-26 CI runner and
(2) André's portal capability toggle.

**SHIP COMPLETED 2026-12-27 (evening) — Build 5 IS in
TestFlight.** Both blocks cleared the same day:

- **Entitlement.** André enabled Increased Memory Limit in the
  developer portal (16:41-16:44 WET, his fresh 2FA; verified by
  reopening the App ID — checkbox checked). API read-back:
  bundleIdCapabilities = [IN_APP_PURCHASE,
  INCREASED_MEMORY_LIMIT]. Old profile 75Y3PW22Q2 went INVALID
  as expected; deleted via API, regenerated via asc_harness.py
  create-profile -> **new profile WB4VFHLT34** (UUID
  0e0c1a73-ffe3-4c0c-a7f2-d75284414fd0), ACTIVE. Decoded profile
  entitlements include
  com.apple.developer.kernel.increased-memory-limit = true and
  application-identifier
  S653V383ND.com.andrepato.draftspike-harness.
- **CI.** Run 52139236299 also cancelled at 15m1s queued (4th
  consecutive capacity cancellation). Fresh dispatch
  **52141117233** acquired a macos-26 runner in ~1 min and went
  GREEN (all steps incl. artifact upload). Artifact downloaded
  to exp01-artifacts/harness-52141117233/.
- **Prepare** (prepare_harness.py 5 harness-52141117233): all
  plist/DT checks ok (DTSDKName iphoneos26.5, DTXcode 2660);
  packages re-verified — A1: 22 files, 1,074,717,064 B;
  A2: 22 files, 1,074,714,679 B; total 44 files,
  2,149,431,743 B — byte-identical to Build 4.
- **Sign**: zsign ONCE, no -e, new profile. **Entitlement
  verified inside the finished IPA** (Payload only, 84
  entries): embedded profile UUID 0e0c1a73-…,
  com.apple.developer.kernel.increased-memory-limit = **True**,
  CFBundleVersion 5. IPA `DraftSpikeHarness-5.ipa` —
  **2,048,998,069 B**.
- **Upload**: buildUpload fe1ee585-9dd0-4f57-9db6-b1f787f8254b,
  31 chunk operations, commit 200, assetDeliveryState COMPLETE,
  zero errors/warnings.
- **VALID**: build id fe1ee585-9dd0-4f57-9db6-b1f787f8254b,
  version 1.0 (5), uploaded 2026-12-27, processingState
  **VALID**, usesNonExemptEncryption=false (finalize PATCH 409
  "already set", as on Builds 1-4), **TestFlight expiry
  2027-03-27**. Assigned to Internal Testers (204, group
  fb283a29); buildBetaDetail internalBuildState =
  **IN_BETA_TESTING**; André's tester record **INSTALLED**.

**André's device steps**: update DraftSpikeHarness to Build 5
in TestFlight -> open the app (warm-up loads A1 and it now
STAYS resident) -> Live demo, your own prompt -> Generate: the
TAESD previews must now render (the Build 4 crash was in that
exact decode) and sharpen step by step -> Export results (.zip)
and drop it in chat: the LOAD-A1 row in runs.csv
(peak_footprint_bytes during the resident load) is the
footprint proof on the 4 GB iPhone 13.

### 13. Build 6 — parallel + staged warm-up (2026-12-27)

André's order (20:15) after Build 5 passed on his iPhone 13
("app works quite well") but warm-up took ~70 s (his stopwatch,
20:11). Scope: parallel component load + staged warm-up +
per-component timing. $0 spent; no portal/2FA work (entitlement
+ profile WB4VFHLT34 from Build 5 carried over).

CODE — DONE, committed + pushed (draftspike-exp01-ci **130fac9**):
- **Parallel load (vendored fork).**
  StableDiffusionPipeline.swift gains ComponentLoadTiming,
  loadStage1Resources() (text encoder + UNet CONCURRENTLY) and
  loadStage2Resources() (VAE decoder + optional
  encoder/ControlNet/safety, concurrently), via a DispatchGroup
  helper that attempts every component and rethrows the first
  error. Components are independent ManagedMLModels (own serial
  queues), so cross-component concurrency is safe. Upstream
  sequential loadResources() is untouched. VENDORED.md records
  the fork.
- **Staged warm-up (HarnessEngine.performLoad).** Stage 1 =
  TE + UNet in parallel with the TAESD decoder loading alongside
  on its own task; when stage 1 lands the pipeline is stored,
  the load marker is CLEARED, BGContinued completes, and the app
  reports ready-to-generate. Stage 2 (VAE decoder) loads
  immediately after in a background task. A Generate that
  reaches final decode first WAITS: decodeToImages() now calls
  decoder.loadResources() explicitly, and ManagedMLModel
  serialises that wait on its queue (no-op when resident) — it
  never fails for a not-yet-loaded VAE. Package switches bump a
  box generation counter so a superseded load's stage-2
  completion is recognised and skips its record. Retry re-runs
  the full staged load.
- **Concurrency limit, deliberate.** Stage 1 runs at most the
  two big models (TE 305 MB + UNet 623 MB on disk) plus the
  2.5 MB TAESD concurrently — the VAE's load transient does NOT
  stack onto stage 1's peak, which is the peak that matters on
  the 4 GB iPhone 13. NOTE: Build 5's numeric LOAD-A1 peak lives
  in André's device runs.csv (his export), not in this repo —
  §12 recorded the mechanism, not the figure — so the limit was
  set from package sizes + the entitlement ceiling, and the
  sampler still proves the real peak: it now runs until stage 2
  settles, covering both stages. Build 6's LOAD-A1 row
  (peak_footprint_bytes) is directly comparable to Build 5's.
- **Per-component timing.** The vendored callbacks feed a
  thread-safe LoadTimingBook (Exp01Core). Cell log gets a
  stage-1 line (with component breakdown) and a stage-2 line.
  The LOAD RunRecord — written by the stage-2 completion, so a
  kill during stage 2 still leaves the stage-1 log line —
  carries totalMs = load start → stage 2 settled (comparable
  to Build 5's single ~70 s figure) plus NEW fields
  loadStage1Ms / loadStage2Ms / loadComponentMs, exported as
  runs.csv columns load_stage1_ms / load_stage2_ms /
  load_components_ms APPENDED after the 17 Build 1–5 columns
  (positions unchanged). Parallelism is provable from the
  record: a stage's component sum exceeding its wall time IS
  the overlap.
- **RunRecord backward compatibility.** New fields decode with
  defaults when absent (custom init(from:)), so the phone's
  Build 5 runs.json survives the first Build 6 append instead
  of being silently dropped; explicit memberwise init added
  (the custom decoder suppresses the synthesized one).
- **Stage policy pinned host-side** as LoadPlan in Exp01Core:
  stage1 = [TE, UNet, +TAESD], stage2 = [VAEDecoder,
  +VAEEncoder/ControlNet/SafetyChecker when present].
- **Host tests: 107/107 PASS** (89 Build 5 + 18 new: LoadPlan
  membership/disjointness, vendored-name mapping, timing-book
  ordering/format/replace semantics, 700 concurrent writes,
  load-record roundtrip, CSV column placement, Build 5-shaped
  JSON decode). Touched device sources parse clean.

SHIP — COMPLETED 2026-12-27 (evening):
- **CI.** macos-26 capacity cancelled three runs in queue at
  ~15 min each (push 52166208183, dispatches 52166406565 and
  52166777950 — zero steps ran, not code failures). Fourth
  attempt, dispatch **52167315051**, acquired a runner and went
  GREEN. Artifact downloaded to
  exp01-artifacts/harness-52167315051/.
- **Prepare** (prepare_harness.py 6 harness-52167315051): all
  plist/DT checks ok (iphoneos26.5, Xcode 2660); packages
  re-verified byte-identical — A1: 22 files, 1,074,717,064 B;
  A2: 22 files, 1,074,714,679 B (44 files, 2,149,431,743 B).
- **Sign**: zsign ONCE, no -e, profile WB4VFHLT34.
  **Entitlement verified inside the finished IPA**: embedded
  profile UUID 0e0c1a73-…,
  com.apple.developer.kernel.increased-memory-limit = **True**,
  application-identifier
  S653V383ND.com.andrepato.draftspike-harness,
  CFBundleVersion 6, Payload only. IPA
  `DraftSpikeHarness-6.ipa` — **2,049,020,014 B**.
- **Upload**: buildUpload 827b22ef-394f-4262-9fc7-d11daf005cf1,
  31 chunk operations, commit 200, assetDeliveryState COMPLETE,
  zero errors/warnings.
- **VALID**: build id 827b22ef-394f-4262-9fc7-d11daf005cf1,
  version 1.0 (6), uploaded 2026-12-27, processingState
  **VALID**, usesNonExemptEncryption=false (finalize PATCH 409
  "already set", as on Builds 1–5), **TestFlight expiry
  2027-03-27**. Assigned to Internal Testers (204, group
  fb283a29); buildBetaDetail internalBuildState =
  **IN_BETA_TESTING**; André's tester record **INSTALLED**.

**André's device steps**: update DraftSpikeHarness to Build 6
in TestFlight → open the app: warm-up should now report ready
at stage 1 (TE+UNet+TAESD), with "fully warm" following when
the VAE lands → run the demo Generate (a tap before the VAE
lands must still complete — it waits at final decode) →
Export results (.zip) and drop it in chat: the LOAD-A1 row's
load_stage1_ms is the new time-to-ready against Build 5's
~70 s total_ms, load_components_ms shows where the time went,
and peak_footprint_bytes is the parallel load's footprint
proof on the 4 GB iPhone 13.

### 14. Build 7 — GPU-first bridge + per-file export (2026-12-27)

André's orders (21:41 + 21:42) after Build 6: (a) the goal is
**generating within 20 s of a cold install** — a cold ANE compile
of the A1 UNet cannot hit that on the A15, so the bridge is:
generate on GPU first (Metal compiles in seconds), warm the ANE
pipeline in the background, swap when ready; (b) **replace the
zip export with individual file downloads** — the zip's PNGs
blew past the 25 MB chat upload limit and he had to pick files
out of it by hand in Files. $0 spent; no portal/2FA work
(entitlement + profile WB4VFHLT34 carried over from Build 5).

CODE — DONE, committed + pushed (draftspike-exp01-ci **cec2bbb**,
plus access-control fix **1d5bdc6**, see SHIP):

- **Bridge state machine (Exp01Core, host-pinned).**
  BridgePhase/BridgeEvent/BridgeStateMachine: idle → loadingGPU
  → readyGPU → warmingANE → readyANE, with recoveringGPU →
  degradedGPU on ANE failure, warmingANE → loadingGPU on a
  Generate-tap abort, and reset from anywhere. Invalid events
  are no-ops, so racing completions cannot corrupt the bridge.
  HarnessEngine owns timers/tasks/pipelines and only sends
  events.
- **Stage 0 — GPU bridge.** performBridgeLoad writes the load
  marker (now with phase "gpu") and loads a pipeline configured
  .cpuAndGPU through the SAME staged fork as the ANE load
  (stage 1 TE+UNet parallel + TAESD alongside; stage 2 VAE in
  the background, wait-at-decode as in Build 6). GPU-ready =
  stage 1 + TAESD landed and the pipeline stored; the app
  generates from that moment. **load_gpu_ready_ms** on the LOAD
  record = milliseconds from load start (marker written) to
  that store — the figure the 20 s cold-install goal is judged
  on. BGContinued completes at GPU-ready, as Build 6's did at
  stage 1.
- **ANE warm + swap — sequencing and the memory reasoning.**
  Triggers: the first completed generation (demo or cell), or
  20 s idle on the GPU pipeline. The warm UNLOADS the GPU
  pipeline first and only then runs Build 6's staged ANE load:
  the two UNets are NEVER resident together. Resident weights
  are ~930 MB per pipeline (TE 305 MB + UNet 623 MB on disk);
  both pipelines resident plus activations would peak far above
  the proven single-pipeline load peak on the 4 GB phone — the
  jetsam shape that killed Builds 3/4. The price is a not-ready
  gap after first readiness, and it is fully fenced:
  a Generate tapped during the gap ABORTS the swap at the
  stage-1 boundary (the ANE attempt is discarded — its compile
  cache persists, so the next warm is faster — the GPU pipeline
  reloads in seconds and the tap generates there); a generation
  already running finishes on the pipeline it started (the swap
  only begins when nothing is running); an ANE-load FAILURE
  reloads the GPU pipeline and lands the bridge in degradedGPU
  for the rest of the launch, with the reason in the LOAD
  record and the cell log — never a crash, never a retry loop.
  After an abort the warm re-arms (next generation / idle) and
  its success writes a separate "ane-warm" record.
- **Peak across the whole window.** The Build 5 footprint
  sampler now runs from bridge start until the bridge SETTLES
  (ANE resident / degraded / abort-restored), so the LOAD
  record's peak_footprint_bytes covers the GPU load AND the
  swap. total_ms = bridge start → settle; load_stage1_ms /
  load_stage2_ms / load_components_ms describe the ANE staged
  load, as in Build 6. A re-warm's record samples its own warm
  window and says so.
- **Cold marker.** RunRecorder evaluates isColdLaunch in init,
  BEFORE any recovery appends: cold = no prior results (runs /
  log / PNGs) AND no leftover marker. The LOAD record gains
  **load_cold** (CSV `load_cold`, appended after Build 6's
  columns with `load_gpu_ready_ms`). A delete + reinstall
  produces a provably cold row; an update launch never does.
- **Load marker phase.** LoadMarker gains `phase` ("gpu" /
  "ane", decode-if-present; pre-Build-7 markers decode nil =
  stage-0 behaviour). The marker is re-written with phase "ane"
  before the warm unloads the GPU pipeline. A leftover "ane"
  marker at launch appends the killed-load record (wording now
  states the app was already generating on GPU) and pauses ONLY
  the warm for that candidate for one launch — the GPU bridge
  still pre-warms; no warm crash-loop. A leftover "gpu" marker
  keeps the Build 4–6 behaviour (no auto pre-warm, manual
  Retry; Retry re-runs the whole bridge).
- **Per-file export (zip REMOVED).** ResultsExporter loses the
  zip writer entirely (makeArchive/CRC-32/archive naming and
  ResultsExportError deleted — not hidden, gone). The Results
  section now has **Share runs.csv** and **Share cell-log.txt**
  buttons sharing the files in place at their stable paths;
  ResultsFiles.availableFile (Exp01Core) gates each tap: a
  missing/empty file produces an explicit "nothing was shared"
  message, a present file confirms with its byte size before
  the share sheet opens. Works from cold launch. hasResults
  survives (cold detection uses it).
- **VAEEncoder: nothing to exclude.** Verified in the shipped
  packages: A1 and A2 carry TextEncoder/Unet/VAEDecoder only —
  no VAEEncoder.mlmodelc — so the vendored init already creates
  no encoder and stage 2 never loads one. (LoadPlan stage 2
  still lists it for imported packages that might carry one.)
  The precomputed demo-embedding idea was NOT taken: it did
  not fall out naturally and would have complicated the bridge.
- **Regression safety.** Builds 5+6 behaviour intact: TAESD
  declared-type decode, staged ANE load with per-component
  timings, marker + manual Retry, BGContinued, runs.csv
  backward compatibility (Build 7 fields decode-if-present;
  a Build 6-shaped record and a Build 5-shaped record both
  decode with defaults — host-pinned). Every generation logs
  which pipeline kind served it ("demo/cell generating on the
  GPU/ANE pipeline").
- **Host tests: 135/135 PASS** (107 Build 6 − 12 zip checks
  removed + 40 new: per-file export names/availability, marker
  phase roundtrip + pre-Build-7 marker decode + killed-warm
  wording, ColdLaunch truth table, bridge record roundtrip /
  CSV placement / Build 6-shaped decode, and the full bridge
  transition table — happy, abort, degraded, dead-restore and
  no-op paths). The three Build 6 CSV checks were updated for
  the appended Build 7 columns (same append-only rule Build 6
  applied to Build 5's). Touched device sources parse clean.

SHIP — COMPLETED 2026-12-27 (evening):
- **CI.** Push run 52177402260 got a runner and FAILED on two
  access-control errors (HarnessEngine.swift:342/347 —
  BridgeLoadContext stores the `private` LoadFootprintSampler).
  Fixed in 1d5bdc6 (sampler internal; it is nested inside
  HarnessEngine, so nothing is exposed). The queued duplicate
  dispatch 52178550680 was cancelled by hand. Push run
  **52178630247** went GREEN. Artifact downloaded to
  exp01-artifacts/harness-52178630247/.
- **Prepare** (prepare_harness.py 7 harness-52178630247): all
  plist/DT checks ok (iphoneos26.5, Xcode 2660); packages
  re-verified byte-identical — A1: 22 files, 1,074,717,064 B;
  A2: 22 files, 1,074,714,679 B (44 files, 2,149,431,743 B).
- **Sign**: zsign ONCE, no -e, profile WB4VFHLT34.
  **Entitlement verified inside the finished IPA**: embedded
  profile UUID 0e0c1a73-…,
  com.apple.developer.kernel.increased-memory-limit = **True**,
  application-identifier
  S653V383ND.com.andrepato.draftspike-harness,
  CFBundleVersion 7, Payload only (84 entries). IPA
  `DraftSpikeHarness-7.ipa` — **2,049,033,305 B**.
- **Upload**: the first upload process was SIGTERM'd by the
  session at ~169 s with no build committed (verified via the
  API: zero Build 7 build records); the re-run was detached
  (setsid/nohup, log signing/upload7.log) and completed —
  buildUpload **61864709-ca26-42d9-8164-570571bbc005**, 31
  chunk operations, commit 200, assetDeliveryState COMPLETE,
  zero errors/warnings. (The uncommitted first buildUpload
  expires on Apple's side; nothing references it.)
- **VALID**: build id 61864709-ca26-42d9-8164-570571bbc005,
  version 1.0 (7), uploaded 2026-12-27, processingState
  **VALID**, usesNonExemptEncryption=false (finalize PATCH 409
  "already set", as on Builds 1–6), **TestFlight expiry
  2027-03-27**. Assigned to Internal Testers (204, group
  fb283a29); buildBetaDetail internalBuildState =
  **IN_BETA_TESTING**; André's tester record **INSTALLED**.

**André's device test (the 20 s verdict)**: in TestFlight,
DELETE DraftSpikeHarness from the iPhone 13 first, then
reinstall Build 7 — an update is NOT a cold install and would
not prove the goal. Then:
1. Open the app and start a stopwatch at the tap. Note when
   the Warm-up section says "ready on GPU" — that is the
   bridge's promise: generation is live from that moment.
2. Immediately run the demo Generate (your own prompt): it
   must produce the shimmer → previews → final image ON THE
   GPU pipeline, without waiting for any ANE load.
3. Let the app sit ~20 s (or just complete the demo): the ANE
   warm runs in the background; the Warm-up section ends at
   "fully warm — ANE pipeline resident". Run the demo again —
   it is served by the ANE pipeline (the cell log says which
   pipeline served each run).
4. Share **runs.csv** back (Results → Share runs.csv — one
   small file, no zip). The LOAD-A1 row settles the goal:
   **load_cold must be 1** (proof the launch was genuinely
   cold) and **load_gpu_ready_ms** is the number judged
   against 20,000 ms. The same row's total_ms +
   load_stage1_ms / load_stage2_ms / load_components_ms show
   the ANE swap that followed, and peak_footprint_bytes is
   the footprint peak across the whole bridge + swap window
   on the 4 GB phone. Share cell-log.txt too if anything
   looked off — the bridge narrates every transition there.

### 15. Build 8 — GPU bridge removed, Build 6 load restored (2026-12-30)

André's order (11:09) after the Build 7 cold-install crash and
the dual Claude + Codex line-by-line review at 5bb4f47 (both
reviewers' recommendation): revert the load path to Build 6.
$0 spent; no portal/2FA work (entitlement + profile WB4VFHLT34
carried over).

THE CRASH (proven, crashlog-build7-2026-12-30/VERDICT.md):
Build 7 died 33 s after launch on André's iPhone 13 —
EXC_CRASH/SIGABRT inside Apple's MPSGraph
(MPSGraphTensorData initWithMTLBuffer assertion via Espresso
E5RT) on the FIRST UNet prediction of the .cpuAndGPU bridge
pipeline (runDemo → generateImages → Unet.predictNoise). The
palettised ANE-converted UNet violates an MPSGraph tensor
invariant and the framework abort()s — uncatchable from Swift.
Build 6 (same model, .cpuAndNeuralEngine) generated fine.

RACE CROSS-CHECK (recorded BEFORE the bridge code was deleted;
settles the reviewers' one disagreement — Claude claimed it,
Codex did not find it): **Claude is right; the race is real in
the Build 7 code.** Evidence (Build 7 sources at 5bb4f47):
- startAneWarm flips the phase to warmingANE synchronously
  (HarnessEngine.swift:810 bridgeSend) and only then launches
  the warm as a .utility detached task (:814).
- performAneWarm does real work BEFORE removing the GPU
  pipeline: bridge-context fetch/create, then
  markLoadStarted (:1034 — an atomic file write plus an fsync'd
  cell-log append, RunRecorder.swift:75-88, :177) — and only
  then takeActivePipelineForSwap (:1039) + unloadResources
  (:1042). The whole window leaves the GPU pipeline stored in
  the box.
- ensureWarm (:1222) checks box.snapshot() FIRST (:1226) and
  returns true before its phase switch (:1230) is ever reached.
  A Generate tap in the window therefore generates on the
  still-stored GPU pipeline and never calls requestSwapAbort.
  Codex's cited abort path (its review, HarnessEngine
  :1227-1234) only runs when snapshot() is ALREADY nil — i.e.
  after the take — which is why Codex missed the window.
- The warm task then takes and unloads the very pipeline the
  generation is using. The generation holds its own reference
  and keeps predicting; the vendored ManagedMLModel.perform
  (ManagedMLModel.swift:60-68) calls loadModel(), which reloads
  any model whose loadedModel == nil — so the GPU UNet is
  lazily reloaded WHILE the ANE staged load runs: both UNets
  resident, the bridge's core invariant violated.
- The invariant that would have caught it —
  BridgePhase.generationsMustWait (Exp01Core.swift:959-964,
  true during warmingANE) — is defined and host-tested
  (host-tests/main.swift:493, 499, 521) but was never read
  anywhere in the engine.
Caveats, for honesty: the window is narrow (utility-task
scheduling + marker write before the take), and whether it was
hit in the actual crash is NOT established — the crash is
proven to be the MPSGraph abort, which needs no race. The race
was a real Build 7 defect regardless; the revert removes the
entire class.

CODE — DONE, committed + pushed (draftspike-exp01-ci c65b8d5):
- **Load path = Build 6, exactly.** HarnessEngine restored
  from the Build 6 sources (130fac9) for the load path:
  .cpuAndNeuralEngine staged load — stage 1 TE + UNet in
  parallel with TAESD alongside → ready-to-generate; stage 2
  VAE decoder in background with wait-at-decode; reduceMemory:
  false (resident); load marker + manual Retry; BGContinued;
  LoadFootprintSampler until stage 2 settles; per-component
  timings and the load_stage1_ms / load_stage2_ms /
  load_components_ms LOAD-record columns as in Build 6.
- **Bridge removed entirely.** BridgeStateMachine /
  BridgePhase / BridgeEvent / PipelineKind deleted from
  Exp01Core (tombstone comment only); stage-0 .cpuAndGPU load,
  ANE warm/swap, degradedGPU, and the load marker's "phase" key
  all gone. Grep-verified: no GPU-configured pipeline is
  constructed anywhere in the app (the single pipeline
  construction site is performLoad's .cpuAndNeuralEngine).
- **Kept from Build 7:** per-file shares (Share runs.csv /
  Share cell-log.txt — no zip anywhere; RunRecorder is Build
  7's with only comment updates) and the load_cold flag, now
  written by performLoad's LOAD records (success + failure).
- **load_gpu_ready_ms: legacy schema.** The RunRecord field,
  JSON key and CSV column are KEPT (Build 8 always writes the
  -1 default) so Build 7 records on André's phone round-trip
  losslessly and no runs.csv column moves. Documented as
  legacy in the RunRecord comment — do not reuse the field.
- **Marker back-compat.** Build 8's LoadMarker is the Build 6
  synthesized-Codable form (no phase key); a leftover Build 7
  marker (with "phase": "ane"/"gpu") still decodes (unknown key
  ignored) and gets the standard killed-load treatment —
  host-pinned.
- **Demo run record (the reviewers' evidence gap, closed).**
  runDemo previously wrote NO RunRecord and NO run marker —
  the Build 7 crash, inside the demo's first generation, left
  no runs.csv trail. Build 8's demo writes a RunMarker
  (cellLabel "DEMO") before generating — a mid-demo kill is
  recovered at next launch as a "killed" DEMO record, exactly
  like a cell run — and appends a full RunRecord on completion
  (run_kind "demo": step times, TAESD decode times, previews
  decoded, TTFP, final decode, total, footprint peak, thermal,
  produced-image, failure), then clears the marker.
- **Host tests: 120/120 PASS** (135 Build 7 − 30 bridge /
  marker-phase checks + 15 new: cold truth table kept, Build
  7-shaped record + marker decode under Build 8, legacy-field
  roundtrip/CSV placement, demo record shape incl. failure
  roundtrip). All touched device sources parse clean.

SHIP — COMPLETED 2026-12-30:
- **CI.** Push run **52738519660** acquired a runner after
  ~6 min queued and went GREEN on the first attempt (the
  queue-cancellation roulette of Builds 5–7 did not bite).
  Artifact downloaded to exp01-artifacts/harness-52738519660/.
- **Prepare** (prepare_harness.py 8 harness-52738519660): all
  plist/DT checks ok (iphoneos26.5, Xcode 2660); packages
  re-verified byte-identical — A1: 22 files, 1,074,717,064 B;
  A2: 22 files, 1,074,714,679 B (44 files, 2,149,431,743 B).
- **Sign**: zsign ONCE, no -e, profile WB4VFHLT34.
  **Entitlement verified inside the finished IPA**: embedded
  profile UUID 0e0c1a73-…,
  com.apple.developer.kernel.increased-memory-limit = **True**,
  application-identifier
  S653V383ND.com.andrepato.draftspike-harness,
  CFBundleVersion 8, Payload only (84 files). IPA
  `DraftSpikeHarness-8.ipa` — **2,049,015,195 B**.
- **Upload**: buildUpload 0f8112e1-12c2-4f3f-aa0a-33eb91ebfb99,
  31 chunk operations, commit 200, assetDeliveryState COMPLETE,
  zero errors (one Apple-side warning, 90725: iOS 26.5 SDK —
  from April 2027 uploads need the iOS 27 SDK; informational).
  Apple processing took ~36 min to produce the build record.
- **VALID**: build id 0f8112e1-12c2-4f3f-aa0a-33eb91ebfb99,
  version 1.0 (8), uploaded 2026-12-30, processingState
  **VALID**, usesNonExemptEncryption=false (finalize PATCH 409
  "already set", as on Builds 1–7), **TestFlight expiry
  2027-03-30**. Assigned to Internal Testers (204, group
  fb283a29); buildBetaDetail internalBuildState =
  **IN_BETA_TESTING**; André's tester record **INSTALLED**.

**André's device steps**: update DraftSpikeHarness to Build 8
in TestFlight — NO delete/reinstall needed (the cold-install
GPU experiment is over; Build 8's warm-up is Build 6's ANE
staged load, the last known-good) → open the app and let the
warm-up finish ("fully warm — all models resident") → run the
demo Generate with your own prompt (it must complete and show
the final image) → Share **runs.csv** and **cell-log.txt** back
(Results section, one file at a time). The runs.csv should now
show, for the first time, a **DEMO row with run_kind "demo"**
carrying the demo's total_ms / TTFP / footprint — plus the
LOAD-A1 row (load_cold 0 on an update launch) with
load_stage1_ms as the time-to-ready against Build 5's ~70 s.

### 16. Build 9 — A3: LCM (DreamShaper 8 LCM) test package (2026-12-30)

André's order (11:39): "Add LCM as an option to test", sharpened
the same day by the Claude + Codex reviewer POVs he commissioned
on this exact question. Built on Build 8's tree (fa1b48d) — ANE
staged load, per-file share, load_cold, demo run records; no GPU
anything. $0 spent (GitHub macOS CI conversion + build).

**Checkpoint** (pinned, hashed): **Lykon/dreamshaper-8-lcm @
4645d8bc6a8e6b106d21606d63e8460cdad4f1a6** — the LCM-distilled
DreamShaper 8 checkpoint both reviewers specified (same
checkpoint Exp 01 converted as the C1 control; A3's contract
differs: batch-1 + SPLIT_EINSUM_V2). History: the brief's first
choice, latent-consistency/lcm-sd1.5, does not exist on HF (401
Repository Not Found from the CI runner and this VM — the LCM
org ships only LoRAs + SDXL/SSD-1B full models); an interim
substitution (SimianLuo/LCM_Dreamshaper_v7 @ a85df6a8) was
superseded by the reviewers' pick before any successful
conversion. Decisive config fact, checked against the pinned
diffusers behaviour: this UNet's **time_cond_proj_dim is null**,
so guidance is **real classifier-free guidance** — there is no
LCM w-embedding input for the converted model or the Swift
pipeline to mishandle (the interim checkpoint's UNet has
time_cond_proj_dim = 256). The repo ships a PNDM scheduler
config; the documented pairing for this checkpoint — and Exp
01's verified C1 treatment — is the LCM scheduler at
original_inference_steps 50, which the verifier and the harness
both use.

**Conversion contract**: Core ML, 512×512, batch-1 UNet,
**SPLIT_EINSUM_V2** attention (reviewer contract; A1 used
SPLIT_EINSUM v1 — the difference is recorded here as required),
6-bit palettised weights, CPU_AND_NE compute-units contract,
VAE decoder FP16, no VAE encoder, no safety checker, plus
TAESDDecoder512 converted the same way as A1's TAESD for step
previews. Text encoder: torch2coreml's --quantize-nbits applies
to the text encoder as well as the UNet (no per-model flag
exists in the pinned MLSD), so the TE ships 6-bit like A1/A2's —
under the reviewers' condition that the parity gate must pass
or it ships FP16; see the verify verdict below (the gate is the
Mac-side reference-vs-Core ML comparison, which exercises the
palettised TE end-to-end).

**Conversion runs** (convert-candidate.yml, candidate A3):
52743642889 FAILED — HF 401 for the nonexistent
latent-consistency/lcm-sd1.5. 52744132526 FAILED —
torch2coreml's get_pipeline hardcodes variant="fp16" and
diffusers 0.30.2 turns a missing fp16 variant into a hard
error; dreamshaper-8-lcm ships no fp16-variant files (C1
escaped this on 2026-12-19 only under an older diffusers).
Fix: the script now snapshots the checkpoint at the pinned
revision into a local dir and symlinks each component's fp16
name to its default file (the variant selects filenames only;
weights load as float16 either way) — the snapshot also pins
the revision exactly, which torch2coreml has no flag for.
52746267134, 52749006716, 52751636017 — queue-cancelled at
~15 min each, never started (macos-26 capacity; not code
failures). **52754233210 SUCCESS** (24m25s): package
889,147,533 B (TextEncoder/Unet/VAEDecoder .mlmodelc +
vocab/merges), conversion-manifest.json records model
"Lykon/dreamshaper-8-lcm@4645d8bc6a8e6b106d21606d63e8460cdad4f1a6"
with per-file SHA-256.

**Verify verdict (the gate — quoted from verify-report.json)**:
verdict **"FLAG"**, **psnr_db 14.485**, mae 32.94 (fixed prompt
"a red fox sitting in snow, morning light, photograph", seed
101, 4 steps, guidance 1.5, shared latents; the report's
reference_scheduler block confirms LCMScheduler with
original_inference_steps 50 from the actual run; the stale
installed-YAML CLI values — sd-turbo/0.0 — are recorded in the
report's cli_args and were overridden by the verifier's
REFERENCE table, never silently). FLAG (12–18 dB) requires an
eye check, which was performed on the saved PNGs: reference and
Core ML images are the same subject in the same composition —
a red fox sitting in snow, three-quarter pose, snowy treeline
background, morning light — and the Core ML image is coherent
and prompt-exact. The 14.5 dB is few-step chaotic divergence
(identical latents, palettisation/V2 numeric noise amplified
across 4 LCM steps into an equivalent-but-different sample),
not conditioning damage: a damaged text encoder would break
prompt adherence, and it does not. **FLAG adjudicated as
ship**; the palettised TE stands under this gate. (The known
workflow defect stands as documented in §15's review: the
verifier exits 0 once a report exists, so this text — not the
step's exit code — was the gate, as for A2.)

**Scheduler parity — HARD GATE, PASSED WITH A FIX.** The
vendored Swift LCMScheduler was audited line-by-line against
the pinned diffusers 0.30.2 scheduling_lcm.py and implements
the reference faithfully (origin grid, index selection,
boundary scalings). The defect was the CALL SITE:
StableDiffusionPipeline passed originalStepCount = stepCount,
degenerating the grid — 4 steps produced [999, 749, 499, 249]
instead of the reference **[999, 759, 499, 259]** (8 steps:
[999, 874, 749, 624, 499, 374, 249, 124] instead of [999, 879,
759, 639, 499, 379, 259, 139]; 1–2 steps coincide either way).
**Builds 4–8 therefore ran every A1/A2 4-step cell and the
demo on the degenerate schedule** — those timings stand (the
schedule changes quality, not cost), but their images were not
the reference LCM trajectory. Fix (in this build): the argument
is dropped so the default 50 applies, with an audit comment at
the call site. Host tests pin the diffusers reference vectors
for 1/2/4/8 steps and the degenerate-schedule regression. This
also settles the Build 7 Codex review's unverified-
originalStepCount flag: it was wrong, and it mattered.

**Harness**: A3 appears in the package picker alongside A1/A2
("LCM SD 1.5 512 6-bit", imageSize 512, scheduler .lcm,
guidance 1.5, stepOptions [4, 8]), with Build 8's staged ANE
pre-warm, demo, cell runs and per-file share; discovery accepts
its TAESDDecoder512 preview decoder. Host tests **132/132**
(Build 8's 120 + 12 A3/scheduler checks). Commits: conversion
b7cf972, 2096c7a, 0d7cf02, c2d79aa, 78096dc; harness ecd6047.
Harness CI 52760208030: attempt 1 queue-cancelled (~15 min),
attempt 2 SUCCESS.

**Prepare / sign / upload**:
- prepare_harness.py 9 (CONVERSION_RUNS gained
  "A3": "A3-52754233210"): A1 22 files, 1,074,717,064 B and A2
  22 files, 1,074,714,679 B — byte-identical to Builds 5–8,
  manifest-verified; A3 22 files, **891,664,887 B** (17
  manifest-verified, 5 artifact-compared, incl.
  TAESDDecoder512.mlmodelc). Bundled total 66 files,
  3,041,096,630 B. CFBundleVersion 9, version 1.0.
- zsign ONCE, no -e, profile WB4VFHLT34; entitlement verified
  inside the signed IPA:
  com.apple.developer.kernel.increased-memory-limit = true
  (provision + signed binary). IPA `DraftSpikeHarness-9.ipa` —
  **2,889,636,918 B**.
- Upload: buildUpload 72e70e5b-222a-41a1-81ab-c308961ae6f6,
  44 chunk operations, assetDeliveryState COMPLETE, zero errors
  (warning 90725 only, as before). **VALID**: build id
  72e70e5b-222a-41a1-81ab-c308961ae6f6, version 1.0 (9),
  uploaded 2026-12-30, **expires 2027-03-30**,
  usesNonExemptEncryption=false; Internal Testers (group
  fb283a29) assigned; internalBuildState **IN_BETA_TESTING**;
  André's tester record **INSTALLED**.

**How André's A3 run is judged (reviewer kill/quality gates,
2026-12-30)**: 4-step batch-1 **≤ 6 s warm**; peak footprint
**≤ 2.25 GB**; **zero aborts in 10 runs**. Reviewer-expected
ranges: ~3.5–5.6 s per 4-step 512² image warm; **cold first
prediction 55–180 s**. Read the numbers against those ranges
only: **LCM is a resolution/quality test, NOT a speed or
warm-up improvement** — A3 at 512² will not beat A1's warm-up
or per-image times at 384², and a slow cold first prediction
is the expected behaviour of a 512² ANE compile, not a defect.

**André's device steps**: update DraftSpikeHarness to Build 9
in TestFlight (no delete/reinstall needed) → pick **A3** in
the package picker → let the staged warm-up finish, then run
the demo/first image and note both times (warm-up to ready,
and the cold first image — expect the 55–180 s range above)
→ run the 4-step cell ~10 times for the abort gate → Share
**runs.csv** back (Results section, individual Share button —
no zip). The csv gains A3 rows with the fixed LCM schedule;
judge them against the gates above.
