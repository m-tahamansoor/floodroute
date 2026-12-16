# Phase 2 — Serial profiling plan and results

## Goal

Measure where the serial reference spends its time as the crowd grows, then use
that evidence to select a focused optimization for Phase 3. The serial engine
continues to define the simulation's behavior; profiling must not change its
rules or random seed.

## Scope and experiment design

- **Machine scope:** the project laptop only. This run used Windows 11 and its
  Python virtual environment; CUDA and MPI are not involved in serial profiling.
- **Scenario:** `scenarios/heavy_flood_crowded.json`.
- **Population sizes:** 400, 2,000, and 8,000 pedestrians.
- **Random seed:** 7, read from the scenario.
- **Execution mode:** serial, with the scenario's normal maximum of 1,000 steps.
- **Measurements:** profile setup (scenario load and simulation construction)
  separately from `simulation.run()` (all simulation steps and per-step history
  creation). File output and profile-report generation are outside those
  measurements.
- **Warm-up:** one one-person serial run happens before any case is profiled.
  It initializes lazy numeric/runtime components and is excluded from results.
- **Profiler:** Python `cProfile`, sorted by cumulative time. Each case writes
  separate setup and run `.prof` and readable `.txt` files, plus JSON summaries.
- **Interpretation:** each size was profiled in three independent warmed
  invocations. The table reports medians of diagnostic elapsed and cumulative
  function times across those captures. `cProfile` adds overhead, so its
  elapsed seconds are not benchmark timings and are not used to claim speedup.
  Use the benchmark runner for performance comparisons.

## Correctness and completion checks

The profiler is considered successful when all three cases finish, the reports
contain both profile stages, the binary and text artifacts exist, and the
serial summary reports all pedestrians evacuated. The JSON report includes a
SHA-256 digest of the ordered per-step history; a second run with the same seed
must reproduce that digest. The recorded run completed at 81, 128, and 431
steps respectively. Profile artifacts are generated under the ignored
`results/serial-profiles/` directory and are not committed.

## Results

Times below are medians from three warmed `cProfile` captures on the Windows
laptop. They are useful for identifying where work accumulates, not for
comparison with the unprofiled baseline timings.

| Population | Evacuated / steps | Profiled setup (s) | Profiled run (s) | Setup: `_initialize_pedestrians` cumulative (s) | Run: `_serial_proposals` cumulative (s) |
|---:|---:|---:|---:|---:|---:|
| 400 | 400 / 81 | 0.035 | 0.043 | 0.020 | 0.010 (22% of run) |
| 2,000 | 2,000 / 128 | 0.113 | 0.252 | 0.099 | 0.097 (39% of run) |
| 8,000 | 8,000 / 431 | 0.410 | 2.485 | 0.396 | 1.741 (70% of run) |

At 8,000 pedestrians, `_serial_proposals` is the largest measured run-time
function. It gathers each active pedestrian's next road request into
capacity-arbitration groups. Its cumulative share grows with population and
steps, reaching about 70% of the profiled simulation run at 8,000 people.
`_advance_serial` is the next largest run stage at about 0.501 seconds (20%).

Setup has a separate scaling cost: `_initialize_pedestrians` takes about 0.396
seconds of the 0.410-second profiled setup at 8,000 people. It chooses starting
intersections and assigns people to exits while balancing expected queues.
These assignments depend on earlier queue loads, so they must not be naively
parallelized without changing behavior.

## Phase 3 decision

Use proposal generation and the work immediately around deterministic
capacity-arbitration grouping as the first OpenMP optimization target. Profile
the OpenMP path independently before editing it, since its parallel proposal
kernel and Python-side grouping are not identical to the serial function.
Preserve agent priority, road capacities, seeded results, and exact per-step
history agreement with serial. Treat pedestrian-to-exit initialization as a
second measured cost; investigate it only if profiling the end-to-end OpenMP
path shows that it limits a useful workload and an equivalent deterministic
algorithm is available.

## Reproduction

Run from the repository root in the Windows virtual environment:

```bat
.\.venv\Scripts\python.exe scripts\profile_serial.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000
```

The table above uses three runs. Repeat the command with distinct output paths
such as `results/serial-profiles/repeat-1`, `repeat-2`, and `repeat-3` to retain
each capture and compute the medians without overwriting earlier artifacts.

To inspect or convert a binary profile interactively, use Python's `pstats`
module with one of the `.prof` files in `results/serial-profiles/`.
