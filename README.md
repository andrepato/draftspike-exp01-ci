# DraftSpike Experiment 01 — CI mirror (sources only)

Conversion scripts + throwaway device harness for DraftSpike's
Experiment 01 (zero-wait live image generation, iPhone 13).
No model weights live here — packages are workflow artifacts.

**Workflows are NOT installed yet**: the automation token lacks the
GitHub `workflow` scope, so `.github/workflows/*` cannot be pushed.
The two workflow files are commit-ready under `workflows-to-install/`
— see `conversion/README.md` for the exact two-minute web-UI step
that installs them, after which conversion (candidate A2 first) and
the harness build can be dispatched.
