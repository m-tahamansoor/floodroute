# Phase 5 — Local MPI profiling and optimization report

**Recorded:** 2026-12-16  
**Project boundary:** FloodStride project files and ignored `results/` outputs only  
**Machine:** one Windows laptop; MPI ranks are local user-space processes  
**Scenario:** `heavy_flood_crowded.json`, seed 7

## Result

Phase 5 replaces per-agent Python loops in the MPI rank-owned proposal and
movement work with NumPy operations over each rank's contiguous slice. The
packed `Allgatherv` exchanges remain deterministic and reconstruct records in
the original pedestrian order. Per-step MPI collectives fell from 9 to 3.

The change passed all selected serial-history checks. In five-repeat Windows
benchmarks at 8,000 people, MPI simulation medians were 3.0–3.7× faster than
serial across 1, 2, and 4 local ranks. MPI also finished faster end to end for
this workload. Small cases still show the expected process and communication
overhead, particularly with 2 or 4 ranks at 400 people.

## What changed

- Proposal eligibility, gate checks, route lookup, movement progress, arrival,
  and exposure updates now operate on NumPy slices and masks rather than a
  Python loop for each owned agent.
- Each rank stores only its own proposal and movement records. The proposal
  phase gathers one packed `int32` record; movement gathers packed `int32`
  state and a `float64` exposure vector.
- Rank ownership remains the existing contiguous split. Uneven populations
  preserve rank order, and empty ownership slices use valid zero-count
  collectives.
- Capacity arbitration, exit queues, seeded priorities, and history writing
  remain shared deterministic simulation logic.
- MPI summaries and benchmark CSV now include the rank number, rank loads,
  rank-local logical send bytes, and aggregate logical send bytes.

The old backend made 9 collective calls per step (3 proposal reductions and 6
movement reductions). The final backend makes 3 calls per step (1 proposal
gather and 2 movement gathers). At 8,000 people and 431 steps, this is 3,879
calls reduced to 1,293.

## Correctness evidence

- One-repeat MPI/serial history checks passed at 400, 2,000, and 8,000 people
  for 1, 2, and 4 ranks (all nine configurations).
- Five-repeat MPI/serial comparisons passed on every run at 400 and 8,000
  people for 1, 2, and 4 ranks.
- Population 401 over 4 ranks passed with loads `[100, 100, 100, 101]`.
- Population 2 over 4 ranks passed with loads `[0, 1, 0, 1]`, including
  zero-count rank slices.
- The four-mode 400-person smoke run and the five-repeat four-mode 8,000-person
  run passed for serial, OpenMP, CUDA, and MPI.
- MPI profiles confirmed all 8,000 agents evacuated in 431 steps and saved a
  matching history digest for all four ranks.

The benchmark compares SHA-256 hashes of the complete per-step history CSV.
The raw correctness runs, five-repeat samples, profiler output, and logs remain
in ignored `results/phase5-*` directories on the laptop.

## Five-repeat MPI medians

Times are seconds. The baseline and final columns come from separate five-run
serial/MPI batches. Simulation and setup-plus-simulation measurements are
reported separately. `MPI comm.` is the median backend communication counter.
The speedup compares final MPI simulation time with serial from that same
final batch.

| People | Ranks | Rank loads | Baseline MPI simulation | Final MPI simulation | Baseline MPI end to end | Final MPI end to end | Baseline MPI comm. | Final MPI comm. | Final simulation speedup |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 400 | 1 | `[400]` | 0.133538 | 0.044616 | 0.217673 | 0.111157 | 0.004192 | 0.003571 | 1.08× |
| 400 | 2 | `[200, 200]` | 0.101492 | 0.052867 | 0.175868 | 0.132970 | 0.015903 | 0.012559 | 1.03× |
| 400 | 4 | `[100, 100, 100, 100]` | 0.088631 | 0.060785 | 0.169646 | 0.143273 | 0.026894 | 0.017586 | 0.89× |
| 8,000 | 1 | `[8000]` | 9.821178 | 0.655555 | 10.278500 | 1.121233 | 0.043711 | 0.035873 | 3.69× |
| 8,000 | 2 | `[4000, 4000]` | 6.210638 | 0.727093 | 6.685503 | 1.210324 | 0.615157 | 0.135097 | 3.28× |
| 8,000 | 4 | `[2000, 2000, 2000, 2000]` | 3.796867 | 0.790871 | 4.319024 | 1.302801 | 0.656346 | 0.189749 | 3.00× |

At Phase 5 completion, the README chart used a separate, consistent
five-repeat four-mode run at 8,000 people and 2 MPI ranks:

| Mode | Workers | Simulation median | Setup plus simulation median |
|---|---:|---:|---:|
| Serial | — | 2.447080 | 2.895741 |
| OpenMP | 4 threads | 0.392672 | 1.966894 |
| CUDA | RTX 3070 Ti Laptop GPU | 2.823118 | 6.839842 |
| MPI | 2 local ranks | 0.488843 | 1.226564 |

Every history in this four-mode run matched serial. Phase 6 later refreshed the
shared README chart for congestion-aware routing; the current chart and its
measurements are in the [Phase 6 report](PHASE6_MODEL_REPORT.md).

## Communication and profiling

`logical_collective_bytes` counts the rank-local user buffer bytes supplied to
the gathers; `aggregate_collective_bytes` sums those rank-local logical
payloads across ranks. These are logical input sizes, not hardware network
traffic or MPI's internal copies. For a 400-person run, rank 0's logical send
volume is 1,296,000 bytes at 1 rank, 648,000 bytes at 2 ranks, and 324,000
bytes at 4 ranks. The aggregate payload remains 1,296,000 bytes because each
pedestrian record is contributed once. The old implementation had every rank
prepare full-population zero-filled buffers, multiplying this logical input
volume by the number of ranks.

The saved 8,000-person, 4-rank diagnostic profiles show 3,879 baseline calls
and 1,293 final calls. Under cProfile, rank-0 communication time changed from
about 1.014 seconds to 0.248 seconds; the vectorized `advance_pedestrians`
function used about 0.254 cumulative seconds in the final capture. These
instrumented values are diagnostic only. The uninstrumented five-repeat
communication medians in the table are the benchmark evidence.

Run the per-rank profiler on this laptop with:

```bat
.\.venv\Library\bin\mpiexec.exe -n 4 .\.venv\Scripts\python.exe scripts\profile_mpi.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --output results\mpi-profiles\pop-8000-ranks-4
```

## Limits and decision

Keep the vectorized rank-local calculations and packed gathers. They preserve
exact histories, reduce the MPI collective count by two thirds, reduce
measured communication time for the 8,000-person workload, and substantially
improve simulation and end-to-end time at that size. MPI with 4 ranks is still
slower than serial at 400 people end to end; process launch and communication
costs are larger than the saved work. MPI at 8,000 people is a local shared
memory experiment on one laptop, not evidence of multi-computer cluster
scaling.

An experimental custom MPI datatype combining movement state and exposure was
discarded because it slowed the measured run. The final version uses standard
typed `Allgatherv` operations. No hardware, firmware, operating-system
settings, drivers, or other applications were changed.

## Reproduction

```bat
:: Correctness across populations and ranks
for %P in (400 2000 8000) do for %R in (1 2 4) do .\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population %P --repeats 1 --ranks %R --modes serial mpi --output results\phase5-check\pop-%P-ranks-%R

:: Five-run rank scaling for the 8,000-person workload
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --ranks 4 --modes serial mpi --output results\phase5-final\pop-8000-ranks-4

:: Four-mode chart source and chart generation
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --threads 4 --ranks 2 --modes all --output results\phase5-four-mode-final-8000
.\.venv\Scripts\python.exe scripts\plot_benchmark.py results\phase5-four-mode-final-8000\benchmark_summary.json --output docs\assets\benchmark_comparison.png
```
