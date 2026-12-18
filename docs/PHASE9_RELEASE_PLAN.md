# Phase 9 — Final report, presentation, and release

## Purpose

Turn FloodStride and its saved benchmark evidence into a course-ready report, presentation, demonstration sequence, and source release. Keep every performance claim traceable to committed evidence. Describe the Linux environment as Ubuntu 26.04 under WSL2.

## Current evidence and dependency

The comparison command completed 21 matched Windows and Ubuntu-on-WSL2 configurations. Its output reported that all rows passed the history and evacuation-step checks. The Ubuntu summary, environment record, timing CSV, report, and chart still need to be committed and pushed from the Ubuntu clone. Do not invent or reconstruct those missing medians. Phase 9 can use the saved Windows matrix and published Phase 3–7 reports while the Phase 8 bundle is finalized.

Before finalizing the report and slides, confirm that the Phase 8 bundle exists in GitHub main. If it does not, follow [the Phase 8 guide](PHASE8_CROSS_PLATFORM_GUIDE.md).

## Deliverables

1. docs/FINAL_PROJECT_REPORT.md as the editable, versioned report source.
2. docs/FINAL_PROJECT_REPORT.docx and docs/FINAL_PROJECT_REPORT.pdf for submission.
3. docs/FINAL_PRESENTATION.pptx and an exported PDF for presentation.
4. A reproducible five-minute live-demo checklist with exact commands and expected evidence.
5. A release note identifying the source commit, environment scope, verification results, and model limitations.
6. Updated README and project phase status linking to the final deliverables.

The report and deck explain what runs in parallel, how MPI runs on one laptop, what CUDA measures, how deterministic results are checked, and why simulation speed may differ from end-to-end speed. They state that the district and exposure model are synthetic and are not emergency guidance.

## Work sequence

### 9.1 — Freeze evidence

- Confirm the branch, working tree, and source commit.
- Confirm the Phase 8 summaries, environment records, timing comparison, report, and chart are committed.
- Read reported numbers from saved result files only.
- Confirm both environments use the same scenario, seed, policy, populations, worker counts, and repeats.
- Label the Ubuntu measurements as Ubuntu 26.04 under WSL2.
- Describe ratios as Windows versus Ubuntu under WSL2 on one laptop, never as bare-metal dual-boot results.

Gate: no missing input data, unexplained row mismatch, or unsupported numeric claim.

### 9.2 — Write the technical report

Include the project question, motivation, synthetic model and assumptions, serial reference, deterministic capacity rules, OpenMP/CUDA/MPI algorithms, benchmark method, correctness checks, hardware and software environment, results, bottleneck analysis, limitations, reproducibility instructions, conclusion, and project-source references.

Every table or chart identifies units, population, worker count, environment, timing boundary, and sample count. Report medians. Keep simulation and end-to-end speedup separate. Distinguish OpenMP thread scaling from speedup over the serial Python implementation. Use only committed Phase 8 values for cross-platform statements.

### 9.3 — Build the presentation

Create a 10–12 slide short course talk covering the project question, flood map, assumptions, serial method, OpenMP, CUDA, MPI, correctness, cross-platform results, bottlenecks, limitations, and reproduction commands.

Use project figures or charts derived from committed data. Add source notes to slides with measured claims. Avoid hardware illustrations that imply unmeasured CPU or GPU activity.

### 9.4 — Prepare the live demo

The demo should take about five minutes on this laptop:

1. Show the fictional flood map, closed main road, shortcuts, and gates.
2. Run a short serial example and show its summary and step history.
3. Run one parallel mode and show the serial history match.
4. Open the saved dashboard and explain simulation versus setup-inclusive time.
5. Show CUDA transfer or MPI communication measurements.
6. State that MPI processes share one laptop and Ubuntu ran under WSL2.

Do not rerun the full 210-execution matrix per environment during the talk.

### 9.5 — Verify the release

- Check document links, charts, units, captions, table arithmetic, and source paths.
- Recalculate speedups from committed medians.
- Confirm no speedup mixes Windows and WSL2 timings in one ratio.
- Check consistency across report, slides, charts, README, and demo.
- Render DOCX and PDF and inspect every page.
- Render PPTX and inspect every slide for clipping, small text, chart readability, contrast, and sequence.
- Run the documented short Windows smoke command. Do not repeat the full Ubuntu matrix if saved summaries and comparison checks pass.
- Keep raw output under ignored results folders.

### 9.6 — Commit and publish

Commit source, documentation, submission files, and selected charts. Exclude virtual environments, raw sweeps, profiler output, machine-specific paths, and temporary build folders. Push the release to main.

## Acceptance criteria

- Report, editable presentation, and exported submission formats exist and render cleanly.
- Every reported number traces to committed JSON/CSV data or a cited phase report.
- Figures identify workload, workers, units, timing boundary, and environment.
- Windows and Ubuntu under WSL2 are labeled accurately. No claim implies multi-computer MPI or native-boot Ubuntu testing.
- Correctness, performance, costs, and model limits use plain language.
- The demo fits one laptop and uses saved results instead of a long benchmark run.
- The short smoke command confirms backend history agreement where available.
- Phase 8 evidence and Phase 9 deliverables are pushed, and the repository has no intended uncommitted changes.

## Fixed decisions

- Freeze the model and four modes unless a correctness issue blocks reporting.
- Use the Phase 8 workload and the serial result as the correctness reference.
- Treat MPI as a local multi-process experiment.
- Report slower backends honestly.
- Do not modify firmware, drivers, operating-system configuration, or hardware settings.

