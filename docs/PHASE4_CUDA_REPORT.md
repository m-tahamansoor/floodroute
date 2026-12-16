# Phase 4 — CUDA profiling and optimization results

**Recorded:** 2026-12-16  
**Baseline commit:** `6c244a5` (Phase 3 OpenMP optimization)  
**Machine:** one Windows 11 laptop with an NVIDIA GeForce RTX 3070 Ti Laptop
GPU (8 GiB), driver 610.91, Python 3.13.11. See [the baseline record](BASELINE.md)
for the full environment.

## Plan and implementation

The [Phase 4 plan](PHASE4_CUDA_PLAN.md) called for a measured CUDA baseline,
buffer reuse, removal of an unused kernel output, exact serial-history checks,
and repeated uninstrumented comparisons.

The backend now allocates 11 reusable device buffers and 3 reusable host output
buffers for each simulation population. Each step copies current CPU-owned
state into those buffers, runs the same CUDA kernels, and copies the results
back at the existing CPU arbitration boundary. The CPU still owns road
capacity, exit queues, and history. The CUDA proposal kernel no longer computes
or copies `proposed_node`; the CPU already calculates the accepted target from
the route table.

## Allocation and transfer evidence

The instrumented profile at 8,000 people previously allocated 6,896 device
arrays and 3,879 host output arrays during the 431-step run. With buffer reuse,
the run makes zero transient device-array or host-output allocations; its 11
device and 3 host buffers are allocated once for the simulation. The persistent
buffers use 288,000 device bytes and 48,000 host bytes at this population.

| 8,000 people, five-run median | Baseline | Phase 4 |
|---|---:|---:|
| Host-to-device bytes | 148,273,856 | 148,273,856 |
| Device-to-host bytes | 117,232,000 | 103,440,000 |
| Host-to-device seconds | 1.996 | 1.405 |
| Device-to-host seconds | 0.446 | 0.420 |
| GPU kernel seconds | 0.524 | 0.256 |
| Kernel launches | 862 | 862 |

Removing the unused 32-bit target-node output saves 13,792,000 device-to-host
bytes across the 8,000-person run (about 11.8%). Host-to-device volume is
unchanged because the CPU remains the state owner. Allocation counters and
transfer totals are included in the benchmark output.

## Uninstrumented five-run medians

Each before/after batch used `scripts/benchmark.py` with five serial and five
CUDA runs per population and identical inputs within each batch. Times are
seconds. Speedups compare serial and CUDA medians from the same batch. Raw
reports remain in the ignored `results/phase4-baseline/` and
`results/phase4-final/` folders on the laptop.

| People | Mode | Simulation | Setup plus simulation | Simulation speedup vs serial | End-to-end speedup vs serial |
|---:|---|---:|---:|---:|---:|
| 400 | Baseline serial | 0.039 | 0.097 | 1.00x | 1.00x |
| 400 | Baseline CUDA | 0.642 | 4.396 | 0.06x | 0.02x |
| 400 | Phase 4 serial | 0.041 | 0.101 | 1.00x | 1.00x |
| 400 | Phase 4 CUDA | 0.439 | 4.101 | 0.09x | 0.02x |
| 8,000 | Baseline serial | 2.026 | 2.385 | 1.00x | 1.00x |
| 8,000 | Baseline CUDA | 3.690 | 7.795 | 0.55x | 0.31x |
| 8,000 | Phase 4 serial | 2.484 | 2.974 | 1.00x | 1.00x |
| 8,000 | Phase 4 CUDA | 2.455 | 6.815 | 1.01x | 0.44x |

At 8,000 people, CUDA simulation time moved from 3.69 seconds to 2.45 seconds,
roughly matching serial simulation time. Its setup-plus-simulation time is
still 6.82 seconds versus 2.97 seconds for serial. At 400 people, CUDA remains
slower than serial both during simulation and end to end. Small GPU grids and
setup/transfer costs dominate those workloads.

The serial medians differed between the before and after batches, so the table
uses within-batch ratios for backend comparison. The raw per-run summaries are
available for review; all CUDA histories matched their corresponding serial
history hashes.

## Correctness checks

- Heavy-flood-and-crowding CUDA runs at 400, 2,000, and 8,000 people matched
  serial step histories and summary results.
- Five-repeat serial/CUDA runs at 400 and 8,000 people matched serial on every
  repetition.
- Four-thread OpenMP and two-rank local MPI also matched serial in a final
  400-person all-backend smoke run.
- CUDA at 400 people matched serial on `normal.json`, `main_road_flood.json`,
  and `heavy_flood.json`.
- Profile counters showed zero per-step device-array or host-output
  allocations after the change; the persistent buffer counts remained 11 and
  3. Native `.prof` files loaded successfully.
- Python compilation, final whitespace checks, and documentation-link checks
  passed.

No dedicated unit-test modules exist in the repository, so the correctness gate
uses the benchmark's per-step CSV SHA-256 comparison.

## Limitations and decision

Keep buffer reuse and the unused-output removal. They preserve exact results,
remove thousands of repeated allocations, reduce transfer volume and time, and
improve the large-case simulation median. Report that CUDA still does not win
end to end on this one laptop: host-device synchronization, per-step state
movement, and setup remain costly. This phase did not redesign the simulation
to keep authoritative state on the GPU, change kernel-launch count, or test a
second GPU or computer.

Phase 5 can now profile and improve local MPI communication separately.

## Reproduction commands

Run from the repository root in the Windows virtual environment:

```bat
:: Diagnostic CUDA profile; timings include profiler overhead
.\.venv\Scripts\python.exe scripts\profile_cuda.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000

:: Five-repeat serial/CUDA comparison
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --modes serial cuda --output results\phase4-reproduction
```
