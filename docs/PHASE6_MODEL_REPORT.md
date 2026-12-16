# Phase 6 — Congestion-aware route choice report

- **Recorded:** 2026-12-17
- **Scenario:** `heavy_flood_crowded.json`, seed 7
- **Machine:** one Windows laptop; CUDA uses its installed NVIDIA GPU and MPI uses local processes

## Summary

The new `congestion` routing policy is opt-in; `static` remains the default.
People keep their originally assigned exit. People already on a road finish
that trip. At intersections, the congestion policy can choose another open
route to the same exit based on recent demand for each road.

The policy works in serial, OpenMP, CUDA, and MPI. At 8,000 people it produced
4,349 admitted route entries that differed from the static next-edge choice
and reduced the serial run's maximum exit queue from 655 to 639 (2.4%). The
evacuation still took 431 steps. Mean exposure increased from 17.5365 to
17.6805 (0.8%), and five-step route searches added about 0.41 seconds. This is
a measurable routing tradeoff, not a claim that congestion routing improves
every outcome or runs faster. Keep it as an opt-in model policy.

## Rule and implementation

At the end of each step, each road's demand utilization is
`min(proposals / capacity_per_step, 1.0)`. The pressure value is smoothed:

```text
pressure = 0.7 * previous_pressure + 0.3 * demand_utilization
```

Every five steps, before new proposals, the simulation rebuilds one shortest
route tree per exit using:

```text
dynamic_edge_cost = static_edge_cost + 8.0 * pressure
static_edge_cost = travel_steps + 3.0 / capacity_per_step + 2.0 * exposure
```

Route order and tie-breaking remain deterministic. Route refresh uses the same
tables for all backends in that step. CUDA copies the refreshed edge-choice
table to its existing device buffer and includes those bytes and time in its
normal transfer counters. MPI rank-local work and collectives are unchanged.
Pressure, route refresh count/time, and admitted route changes are recorded in
each run summary and benchmark CSV.

The reported mean pressure averages the per-step, across-road mean for the
whole run; the maximum is the highest road pressure observed in any step.

## Correctness checks

- The default static policy reproduced the Phase 5 per-step history hashes
  for all four modes at 400 and 8,000 people.
- Under congestion routing, serial, OpenMP (4 threads), CUDA, and MPI (2 local
  ranks) matched the congestion serial history at 400, 2,000, and 8,000 people.
- Five-repeat congestion MPI runs matched at 8,000 people with 1, 2, and 4
  ranks. The four-mode 8,000-person five-repeat benchmark also matched on
  every repetition.
- MPI congestion routing passed 401 people over 4 ranks (`[100, 100, 100,
  101]`) and 2 people over 4 ranks (`[0, 1, 0, 1]`).
- Serial congestion runs completed on `normal.json`, `main_road_flood.json`,
  and `heavy_flood.json` as well as the crowded case.
- Route invariant checks confirmed finite costs, open-road-only next edges,
  valid fixed exit assignments, and pressure in `[0, 1]`.

Benchmark correctness uses exact SHA-256 equality of each complete
per-step-history CSV against the serial reference for the same policy.

## Static versus congestion model outcomes

Five-repeat serial medians, seconds, same scenario and seed:

| People | Policy | Steps | Max exit queue | Mean exposure | Rerouted entries | Mean pressure | Route refreshes | Route update seconds | Simulation seconds | End-to-end seconds |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | Static | 81 | 20 | 15.6150 | 0 | 0.00000 | 0 | 0.000000 | 0.044076 | 0.116063 |
| 400 | Congestion | 81 | 20 | 15.6150 | 14 | 0.00854 | 16 | 0.081228 | 0.134673 | 0.198127 |
| 8,000 | Static | 431 | 655 | 17.5365 | 0 | 0.00000 | 0 | 0.000000 | 2.213814 | 2.629706 |
| 8,000 | Congestion | 431 | 639 | 17.6805 | 4,349 | 0.03988 | 86 | 0.409618 | 2.689450 | 3.061892 |

The static and congestion policies evacuate these workloads in the same number
of steps. At 8,000 people, congestion routing lowers the maximum queue by 16
people and raises mean exposure by 0.1440. At 400 people it does not change
these model outcomes and adds proportionally more route-search time.

## Congestion policy performance across backends

Five-repeat medians at 8,000 people, seed 7. Times are seconds; MPI ranks are
on the same laptop.

| Mode | Workers | Simulation | Setup plus simulation | Speedup vs serial simulation | Speedup vs serial end to end |
|---|---:|---:|---:|---:|---:|
| Serial | — | 2.403498 | 2.797184 | 1.00× | 1.00× |
| OpenMP | 4 threads | 0.773858 | 2.137421 | 3.11× | 1.31× |
| CUDA | RTX 3070 Ti Laptop GPU | 2.952233 | 6.820404 | 0.81× | 0.41× |
| MPI | 2 local ranks | 1.155270 | 1.633534 | 2.08× | 1.71× |

All runs in this comparison matched the congestion serial history. CUDA's
host/device transfers and setup remain costly. MPI and OpenMP help this large
workload, while the route-search work is shared simulation overhead.

For congestion MPI scaling, five-repeat results were:

| Ranks | Agent loads | Simulation | End to end | Communication | Simulation speedup vs same-batch serial |
|---:|---|---:|---:|---:|---:|
| 1 | `[8000]` | 0.989008 | 1.378504 | 0.031875 | 2.59× |
| 2 | `[4000, 4000]` | 1.155270 | 1.633534 | 0.151445 | 2.08× |
| 4 | `[2000, 2000, 2000, 2000]` | 1.143325 | 1.617358 | 0.226655 | 2.19× |

The independent 1- and 4-rank batches used their own five-run serial reference;
the 2-rank row comes from the four-mode congestion batch. Small differences
between batches are normal timing variation.

## CUDA route transfer cost

At 8,000 people, five-repeat CUDA host-to-device bytes rose from 148,273,856
with static routes to 148,604,096 with congestion routes. The additional
330,240 bytes are 86 refreshed edge-choice tables. The feature does not copy
the full route table every simulation step.

## Reproduction and result files

```bat
:: Compare all backends under the same congestion policy
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --threads 4 --ranks 2 --routing-policy congestion --modes all --output results\phase6-four-mode-final-8000

:: Compare model outcomes in the serial reference
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --routing-policy static --modes serial --output results\phase6-policy-comparison\pop-8000-static
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --routing-policy congestion --modes serial --output results\phase6-policy-comparison\pop-8000-congestion

:: Rebuild the README comparison chart from the four-mode report
.\.venv\Scripts\python.exe scripts\plot_benchmark.py results\phase6-four-mode-final-8000\benchmark_summary.json --output docs\assets\benchmark_comparison.png
```

Benchmark samples, summaries, and logs are under ignored `results/phase6-*`
folders. The updated chart is `docs/assets/benchmark_comparison.png`.

## Decision and limits

Keep congestion routing as an opt-in policy. It provides deterministic
intersection rerouting, produces measurable alternate route use, and lowers
the peak exit queue slightly in the crowded case. The cost is additional
route-search time and a small increase in mean exposure on that workload.
Static routing remains the default for repeatability and lower overhead. The
model is synthetic and is not real evacuation guidance. All work ran in the
project environment on this one laptop; no hardware or operating-system
configuration was changed.
