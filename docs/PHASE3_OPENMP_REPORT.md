# Phase 3 — OpenMP profiling and optimization results

**Recorded:** 2026-12-16  
**Baseline commit:** `915c4f4` (Phase 2 serial profiling)  
**Machine:** the project laptop, Windows 11, Python 3.13.11; see [the baseline
record](BASELINE.md) for hardware and package details.

## Change made

The OpenMP kernel already calculated each pedestrian's next-road request in
parallel. The costly part was the Python loop that revisited the priority order
and appended every request to a per-road list.

The optimized path now gathers the requested road IDs into NumPy arrays and
stable-sorts them by road. Since the sort is stable, people requesting the
same road keep the order they had in the seeded priority permutation. Capacity
arbitration still accepts the first candidates for each road. Exit arrivals
continue through the existing gate queue and tie-break rules. The serial path
was left unchanged as the correctness reference.

## OpenMP diagnostic profile

`scripts/profile_openmp.py` profiles setup and simulation, and times the Numba
kernel calls separately from their surrounding Python work. The table shows
one diagnostic capture per configuration at 8,000 people. cProfile and wrapper
timers add overhead, so these are hotspot indicators, not benchmark results.

| OpenMP threads | Before: proposal Python remainder (s) | After: proposal Python remainder (s) |
|---:|---:|---:|
| 1 | 2.172 | 0.100 |
| 2 | 2.298 | 0.098 |
| 4 | 2.385 | 0.099 |

Before the change, proposal kernel calls themselves took about 0.028–0.035
seconds in these diagnostic captures. The Python work around them was the
dominant cost. Stable grouping removed the per-person Python dictionary/list
loop from that path.

## Uninstrumented five-run medians

Each row comes from a five-repeat `benchmark.py` run. Simulation and
setup-plus-simulation medians are shown separately. `Sim speedup` compares
serial and OpenMP medians within that same benchmark run. Generated raw reports
are retained under the ignored `results/phase3-baseline/` and
`results/phase3-final/` folders on the laptop.

| People | Threads | Serial sim (s) | OpenMP sim (s) | OpenMP end-to-end (s) | Sim speedup vs serial | End-to-end speedup vs serial |
|---:|---:|---:|---:|---:|---:|---:|
| 400 | 1 | 0.044904 | 0.021329 | 1.172837 | 2.11x | 0.09x |
| 400 | 2 | 0.050305 | 0.026616 | 1.341508 | 1.89x | 0.09x |
| 400 | 4 | 0.049855 | 0.027877 | 1.349302 | 1.79x | 0.10x |
| 8,000 | 1 | 2.497534 | 0.437417 | 1.915310 | 5.71x | 1.56x |
| 8,000 | 2 | 2.584235 | 0.426873 | 2.109879 | 6.05x | 1.46x |
| 8,000 | 4 | 2.668960 | 0.412421 | 2.175114 | 6.47x | 1.46x |

In a separate five-repeat baseline batch before the change, OpenMP simulation
medians were 0.0310, 0.0306, and 0.0316 seconds for 400 people, and 1.7172,
1.6525, and 0.7777 seconds for 8,000 people at 1, 2, and 4 threads. The final
medians were lower for every listed configuration. Baseline serial timings
also varied between batches, so use the within-run speedup columns above when
comparing backends.

The 400-person end-to-end result remains slower than serial because Numba
initialization dominates this short run. At 8,000 people, OpenMP is faster than
serial even including setup. The changed proposal-grouping helper is shared by
all parallel modes, so CUDA and two-rank local MPI received correctness smoke
checks at 400 and 8,000 people. Their kernels, MPI communication, and
performance were not optimized or benchmarked in this phase.

## Thread scaling interpretation

The serial/OpenMP speedup includes the optimized array grouping and compiled
Numba path; it is not a pure measure of adding threads. To show thread scaling
separately, compare the OpenMP simulation median with its one-thread OpenMP
median:

| People | OpenMP threads | Speedup vs 1-thread OpenMP | Efficiency vs 1-thread OpenMP |
|---:|---:|---:|---:|
| 400 | 1 | 1.00x | 100% |
| 400 | 2 | 0.80x | 40% |
| 400 | 4 | 0.77x | 19% |
| 8,000 | 1 | 1.00x | 100% |
| 8,000 | 2 | 1.02x | 51% |
| 8,000 | 4 | 1.06x | 27% |

The measured 8,000-person workload benefits strongly from replacing the
Python grouping path, while the remaining Numba work is too small for 2 or 4
threads to scale much further on this run. The small workload does not benefit
from extra workers. These limits are part of the result and should be shown in
the course presentation.

## Correctness checks

- Heavy-flood-and-crowding: 400, 2,000, and 8,000 people at 1, 2, and 4
  OpenMP threads; all nine step-history hashes matched serial.
- Five-repeat timing runs at 400 and 8,000 people for 1, 2, and 4 threads; all
  recorded histories matched serial.
- One-repeat serial/OpenMP/CUDA/two-rank MPI comparisons at 400 and 8,000
  people; all four mode histories matched serial in both cases.
- Additional four-thread, 400-person checks on `normal.json`,
  `main_road_flood.json`, and `heavy_flood.json`; all histories matched serial.
- All tested cases evacuated their populations and retained the expected step
  counts for each scenario and seed.
- Python compilation, profile artifact loading, and whitespace checks passed.

No test modules existed in the repository, so the correctness gate used the
project's history-hashing benchmark rather than a separate unit-test suite.

## Reproduction commands

Run from the repository root in the Windows virtual environment:

```bat
:: Diagnostic profile; timings are not benchmarks
.\.venv\Scripts\python.exe scripts\profile_openmp.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4

:: Correctness and five-repeat performance comparison
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --repeats 5 --threads 4 --modes serial openmp --output results\phase3-reproduction
```

## Decision and next phase

Keep stable proposal grouping. It preserves exact history hashes, cuts the
profiled Python grouping remainder sharply, and improves the large-workload
simulation median. Report that the measured thread-count scaling itself is
modest and that setup dominates small runs. Phase 4 can now profile the CUDA
path separately.
