# Phase 7 — Visualization and explanation report

- **Completed:** 2026-12-17
- **Machine scope:** one Windows laptop; RTX 3070 Ti Laptop GPU; local MPI
- **Scenario:** `heavy_flood_crowded.json`, seed 7, static routing
- **Matrix:** 400, 2,000, and 8,000 people; OpenMP 1/2/4 threads; CUDA; MPI 1/2/4 ranks; five repeats

## Result

Phase 7 adds a validated scaling dashboard, a measured-cost graphic, and a
short presentation guide. The animated fictional district map remains the
same. It shows flood zones, closed roads, shortcuts, exit gates, pedestrians,
and queues; it does not pretend to show physical CPU or GPU activity.

The sweep completed all 21 backend/population/worker configurations. Each
configuration included five serial reference runs and five runs of its
backend, for 210 total executions. Every one of the 105 backend repetitions
matched its paired serial per-step history. All populations evacuated
completely. The source summaries and raw samples are in the ignored local
folder `results/phase7-static-sweep/`.

## Runtime measurements

Times are median seconds. Speedups compare each row to the serial runs paired
with that configuration. `E2E` includes setup and simulation; Numba startup or
compilation costs are included where they occur. MPI ranks are local processes
on the same laptop.

| People | Backend | Workers | Simulation | E2E | Simulation speedup | E2E speedup |
|---:|---|---:|---:|---:|---:|---:|
| 400 | OpenMP | 1 thread | 0.022009 | 1.158622 | 2.04× | 0.09× |
| 400 | OpenMP | 2 threads | 0.019867 | 1.059587 | 2.48× | 0.11× |
| 400 | OpenMP | 4 threads | 0.021374 | 1.071339 | 1.53× | 0.08× |
| 400 | CUDA | RTX 3070 Ti | 0.374636 | 3.614284 | 0.11× | 0.03× |
| 400 | MPI | 1 rank | 0.032401 | 0.089791 | 0.99× | 0.96× |
| 400 | MPI | 2 ranks | 0.042405 | 0.112307 | 0.96× | 0.96× |
| 400 | MPI | 4 ranks | 0.051839 | 0.127336 | 0.80× | 0.79× |
| 2,000 | OpenMP | 1 thread | 0.057706 | 1.124071 | 3.14× | 0.26× |
| 2,000 | OpenMP | 2 threads | 0.053184 | 1.156555 | 3.59× | 0.25× |
| 2,000 | OpenMP | 4 threads | 0.061961 | 1.122792 | 3.10× | 0.26× |
| 2,000 | CUDA | RTX 3070 Ti | 0.699327 | 4.204805 | 0.27× | 0.08× |
| 2,000 | MPI | 1 rank | 0.101482 | 0.254175 | 2.66× | 1.55× |
| 2,000 | MPI | 2 ranks | 0.116708 | 0.280278 | 2.25× | 1.40× |
| 2,000 | MPI | 4 ranks | 0.130439 | 0.291911 | 1.45× | 1.02× |
| 8,000 | OpenMP | 1 thread | 0.314826 | 1.609862 | 5.33× | 1.25× |
| 8,000 | OpenMP | 2 threads | 0.316496 | 1.653828 | 5.34× | 1.21× |
| 8,000 | OpenMP | 4 threads | 0.341078 | 1.625533 | 5.03× | 1.23× |
| 8,000 | CUDA | RTX 3070 Ti | 2.484489 | 6.059765 | 0.69× | 0.33× |
| 8,000 | MPI | 1 rank | 0.484458 | 0.826384 | 3.42× | 2.37× |
| 8,000 | MPI | 2 ranks | 0.627461 | 1.105215 | 2.83× | 1.80× |
| 8,000 | MPI | 4 ranks | 0.704539 | 1.210079 | 2.62× | 1.82× |

The measurements show that faster simulation does not always mean faster
startup-to-finish execution. OpenMP's Numba compilation/setup cost dominates
the end-to-end time at 400 and 2,000 people, while its simulation work is
faster. At 8,000 people, OpenMP improves both measured boundaries. MPI's best
result in this local experiment is one rank at 8,000 people; additional local
ranks add communication and coordination costs. CUDA is slower than serial
here, including at 8,000 people. That is a valid result for this workload and
hardware, not a claim that CUDA is always slower.

## Measured communication and transfer costs

CUDA stage times and byte counts are medians across five runs. MB uses decimal
bytes (one million bytes). MPI communication time is shown for each local rank
count and population.

| People | CUDA kernel (s) | Host → GPU (s) | GPU → host (s) | Host → GPU (MB) | GPU → host (MB) |
|---:|---:|---:|---:|---:|---:|
| 400 | 0.042430 | 0.235976 | 0.073702 | 1.403 | 0.972 |
| 2,000 | 0.071460 | 0.418563 | 0.133643 | 11.018 | 7.680 |
| 8,000 | 0.232990 | 1.425589 | 0.504538 | 148.274 | 103.440 |

| People | MPI 1 rank (s) | MPI 2 ranks (s) | MPI 4 ranks (s) |
|---:|---:|---:|---:|
| 400 | 0.003264 | 0.007446 | 0.015697 |
| 2,000 | 0.008728 | 0.018823 | 0.031135 |
| 8,000 | 0.032259 | 0.100142 | 0.168725 |

CUDA stage times do not add up to total simulation time: Python-side work,
route decisions, synchronization, and other operations are also included in
the simulation. The end-to-end value additionally includes setup and runtime
startup. These charts report measured software timings and transfer counts;
they do not claim to show hardware utilization.

## Artifacts and reproduction

- [Scaling dashboard](assets/scaling_dashboard.png)
- [MPI/CUDA cost chart](assets/scaling_costs.png)
- [Five-minute demo guide](DEMO_GUIDE.md)
- Full machine-local scaling summary: `results/phase7-static-sweep/scaling_summary.json` (ignored by Git)

Recreate the measurements on this Windows environment:

```bat
.\.venv\Scripts\python.exe scripts\sweep_benchmarks.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5 --routing-policy static --output results\phase7-static-sweep
.\.venv\Scripts\python.exe scripts\plot_scaling.py
```

The chart builder checks the required scenario, seed, policy, repeats,
population/worker matrix, history agreement, and finite CUDA/MPI costs. The
full sweep is sequential because concurrent runs on one laptop would change
the measured timings. Results depend on this laptop, operating system, Python
runtime, driver, and current system load; they are not multi-machine scaling
claims or evacuation guidance.
