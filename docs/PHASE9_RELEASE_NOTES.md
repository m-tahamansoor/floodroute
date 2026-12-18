# Phase 9 release notes

## Release status

**Prepared locally; GitHub release is pending.** The Phase 8 Ubuntu comparison command passed its checks, but the generated Ubuntu summary, environment record, timing CSV, comparison report, and chart still need to be pushed from the Ubuntu clone.

The current source base is commit c8b0542. The WSL2 identification and reporting correction is commit d5f292f in the local publish worktree. The final release commit will be recorded after publication.

## Included deliverables

- Final report source, DOCX, and PDF.
- Editable 11-slide presentation and slide PDF.
- Five-minute demonstration instructions.
- Reproduction and verification scripts.
- Final scaling and communication-cost charts derived from the committed Windows summary.

## Verification completed

- The saved Windows summary contains 21 configurations, five repeats, seed 7, static routing, and matching parallel histories.
- The report’s displayed 8,000-person medians and speedups were checked against that summary.
- The report DOCX and PDF were generated and reviewed. The PDF renders as seven readable pages.
- The presentation contains 11 slides, three native editable charts, and source notes on every slide.
- Artifact Tool package, font, layout, and chart checks passed with no findings.
- The final slide deck was reopened, rendered, and visually inspected. Its PDF contains 11 slides.
- The Phase 9 release verification script passed.

## Environment and interpretation

The benchmark uses one Windows laptop with an RTX 3070 Ti Laptop GPU. MPI ranks are processes on that same laptop. The Ubuntu environment used for cross-platform validation is Ubuntu 26.04 under WSL2. WSL2 adds virtualization overhead, so those timings describe Ubuntu under WSL2.

The model and district are synthetic. Exposure values are simplified comparison scores. The application does not use live city data and is not an evacuation advice tool.

## Publish steps

1. Push the local source update to GitHub.
2. In the Ubuntu clone, pull the update, re-export the existing Ubuntu summary and environment, rerun the comparison command, then commit and push the generated Phase 8 comparison bundle.
3. Pull the completed comparison bundle into the Windows project clone.
4. Rerun scripts/verify_phase9_release.py, then commit and push the final release.

See [the Phase 8 guide](PHASE8_CROSS_PLATFORM_GUIDE.md) for the exact Ubuntu commands and file list.

