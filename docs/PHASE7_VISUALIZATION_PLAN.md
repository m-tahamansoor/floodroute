# Phase 7 — Visualization and explanation plan

## Goal and boundary

Make FloodStride easier to present and easier to interpret by showing how
measured execution changes with population and worker count. The dashboard
must distinguish simulation time from setup-inclusive time and show the costs
that users otherwise miss: CUDA kernel and transfer time/bytes, and MPI
communication time. Add a concise demo guide that explains the flooded map,
the four execution modes, and the limits of one-laptop measurements.

Keep the existing animated district map and its visual meaning: flood zones,
closed roads, shortcuts, distributed gates, pedestrians, and exit queues. Do
not depict physical cores or hardware activity that the program does not
measure. All benchmarks, images, and documentation are project-scoped; no
other machine or system configuration is involved.

## Data source and experiment

Use the reproducible `heavy_flood_crowded.json` workload with seed 7, static
routing (the default), and five repeats. Run the full single-laptop scaling
matrix:

- Populations: 400, 2,000, and 8,000 people.
- OpenMP: 1, 2, and 4 threads.
- CUDA: the laptop's RTX 3070 Ti.
- MPI: 1, 2, and 4 local ranks.
- Every configuration runs serial with the same scenario, seed, population,
  and routing policy as its correctness reference.

The sweep has 21 backend configurations and writes raw samples and summaries
under the ignored `results/phase7-static-sweep/` folder. Do not run different
configurations concurrently; this is one laptop and overlapping GPU/CPU work
would distort timing.

## Implementation plan

1. Preserve CUDA host-to-device and device-to-host median time in the benchmark
   summary, alongside its existing byte and kernel counters.
2. Preserve those CUDA transfer-time medians in the combined scaling CSV.
3. Add `scripts/plot_scaling.py` to validate and chart the completed sweep:
   - simulation and setup-inclusive runtime across all populations and
     OpenMP/MPI worker counts;
   - simulation and end-to-end speedup relative to the paired serial run;
   - MPI communication time by rank count and population;
   - CUDA kernel time, transfer time, and transfer bytes by population.
4. Save the overview and measured-overhead graphics in `docs/assets/`. Base
   every plotted value on the scaling report; do not hand-enter sample values.
5. Retain the existing Phase 6 congestion-policy comparison as a separate
   single-workload chart. Label the new scaling chart as the static-routing
   baseline so the two routing policies cannot be confused.
6. Add `docs/DEMO_GUIDE.md` with a short course presentation order, ready-to-run
   commands, simple chart explanations, and the one-laptop/measurement limits.
7. Update the README and project plan only after the sweep, chart validation,
   and visual review pass.

## Validation gates

- The sweep completes all 21 configurations with five repeats each.
- Every parallel run matches its same-configuration serial history.
- All expected populations and worker counts appear exactly once in the
  combined summary, with no missing or non-finite timing/cost values.
- CUDA transfer time and bytes are nonzero and separately represented; MPI
  communication time is present for each rank/population row.
- The chart tool rejects missing backend/population/worker data instead of
  drawing an incomplete comparison.
- Both generated graphics open successfully and their labels agree with the
  source report's scenario, seed, routing policy, repeats, and worker counts.
- The existing animation remains readable and accurately depicts the model;
  no physical hardware visualization is introduced.
- README/demo commands and all changed local document links are checked.

## Completion deliverables

- A five-repeat static-routing scaling report for all selected sizes and
  worker counts.
- A multi-population runtime/speedup dashboard and a CUDA/MPI cost graphic.
- A five-minute demo guide and updated README/project plan.
- A Phase 7 report containing correctness results, artifact paths, measured
  costs, and interpretation limits.
