# Phase 8 — Final cross-platform benchmark plan

## Goal and scope

Check that FloodStride's static-routing workload and parallel backends produce
the same evacuation histories on Windows and an Ubuntu environment on this one
laptop, then compare their measured times. Record whether Ubuntu runs natively
or under WSL2. WSL2 timings include its virtualization layer and must be
described as Windows versus Ubuntu on WSL2, not as a bare-metal OS comparison.
This is not a distributed multi-machine experiment. Do not change firmware,
drivers, GPU settings, or operating-system configuration for this phase.

## Fixed experiment

Use the same inputs on each OS:

- Scenario: `scenarios/heavy_flood_crowded.json`.
- Seed: 7; routing policy: `static`.
- Populations: 400, 2,000, and 8,000 people.
- OpenMP: 1, 2, and 4 threads; CUDA: the laptop's RTX 3070 Ti; MPI: 1, 2,
  and 4 local ranks.
- Five repeats for every backend/worker/population configuration.
- Each parallel sample is checked against the serial reference run with the
  same OS, scenario, seed, population, and routing policy.

This is 21 backend configurations and 210 total executions per OS (five
serial references plus five backend runs per configuration). Run configurations
sequentially. Do not compare timing medians from different workloads or
different worker counts as if they were paired.

## Work sequence

1. Record OS release/build, Python and dependency versions, CPU architecture
   and logical processor count, GPU model/driver/memory, and MPI library. Do
   not collect the computer name or account name.
2. Run the Windows matrix and record its compact median summary and metadata.
3. Run the same matrix in the selected Ubuntu environment. Keep raw samples
   under the ignored `results/` directory and let the metadata record whether
   the environment is native Linux or WSL2.
4. Validate both reports contain the exact matrix, five repeats, seed 7,
   static routing, complete evacuation, and matching backend/serial histories.
5. Compare step counts for each matching population/backend/worker row across
   operating systems. Compare simulation and end-to-end times separately;
   report Ubuntu/Windows time ratios and same-OS speedups.
6. Generate a cross-platform chart and report that include environment details,
   medians, ratios, correctness results, and limitations.

## Reporting rules

- Preserve each OS's median timings independently. Never average Windows and
  Ubuntu measurements together.
- Define time ratio as `Ubuntu median / Windows median`; values above 1 mean
  Ubuntu took longer for that metric.
- Define each OS's speedup as its own paired serial median divided by its
  backend median, using the same timing boundary.
- Report simulation time and setup-inclusive end-to-end time separately.
- Keep CUDA kernel/transfer and MPI communication costs attached to the
  relevant OS; driver and MPI library versions may differ.
- State that machine load, OS, Python/runtime versions, and drivers can affect
  the measurements. The results describe this laptop and software environment.
- If the captured Linux kernel identifies WSL2, state that WSL2 virtualization
  is part of the measured environment; do not present those timing ratios as a
  native dual-boot Windows/Ubuntu comparison.

## Exit gates

- Each OS completes all 21 configurations with five repeats.
- All 105 parallel executions per OS match their same-OS serial histories;
  every run evacuates the full selected population.
- The same population/backend/worker rows have identical evacuation step
  counts across Windows and Ubuntu.
- Both environment records include the required versions and devices without
  account or computer names.
- The report and chart identify each timing boundary and use only data in the
  saved summaries. The README and Ubuntu setup instructions point to the final
  commands and results.
- The report identifies native Ubuntu or WSL2 accurately and limits timing
  claims to the environment actually measured.

## Expected files

- Ignored raw samples and full summaries under
  `results/phase8-cross-platform/` on each OS.
- Compact, sanitized Windows and Ubuntu summary/environment JSON files under
  `docs/data/` so the cross-platform comparison can be reproduced from Git.
- `docs/PHASE8_CROSS_PLATFORM_REPORT.md` and
  `docs/assets/platform_comparison.png` after both OS runs are available.
