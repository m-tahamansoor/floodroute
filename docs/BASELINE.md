# FloodStride baseline record

**Recorded:** 2026-12-16  
**Repository:** `m-tahamansoor/floodroute`  
**Branch:** `main`  
**Baseline commit:** `c9a8695997a517f1a70d9a2ce4ffbf25e934a821`

This record captures the known-good state before performance optimization. It lets later runs compare against the same source and model.

## One-laptop environment

| Item | Recorded environment |
|---|---|
| Windows | Windows 11, build 26300 |
| Ubuntu | Dual-boot install; version not captured in the run output |
| Windows Python | 3.13.11 |
| Ubuntu Python | 3.14 |
| CPU | 16 logical CPUs; exact marketing model was unavailable to the restricted Windows query |
| GPU | NVIDIA GeForce RTX 3070 Ti Laptop GPU, 8,192 MiB, driver 610.91 |
| Windows Python packages | NumPy 2.4.6, Matplotlib 3.11.2, mpi4py 4.1.2, Numba 0.68.1 |
| MPI setup | Local processes on this laptop |

No second computer or remote worker is part of this project. MPI results describe multiple processes sharing this laptop. CUDA results describe the single local GPU.

## Correctness checkpoint

- The 400-person heavy-flood case evacuated everyone in 81 steps on both OS installs.
- Serial, OpenMP, CUDA, and two-rank MPI histories matched for that smoke case.
- The 8,000-person heavy-flood-and-crowding case evacuated everyone in 431 steps.
- Five repetitions per mode completed on Windows and Ubuntu; each parallel history matched its serial reference.
- The benchmark uses the same scenario, seed, population, and stopping condition for each compared mode.

## Five-repeat performance medians

Each cell is **simulation time / setup-plus-simulation time**, in seconds. The Windows and Ubuntu measurements were collected in separate operating-system environments on the same laptop. Compare modes within each OS; Python and operating-system differences affect absolute timings.

| Mode | Windows | Ubuntu |
|---|---:|---:|
| Serial | 1.754 / 2.063 | 0.920 / 1.050 |
| OpenMP, 4 threads | 1.251 / 2.650 | 0.656 / 1.149 |
| CUDA | 4.011 / 7.879 | 2.669 / 4.865 |
| MPI, 2 local ranks | 5.056 / 5.398 | 2.903 / 3.089 |

OpenMP improved simulation-only time on both OS installs. Setup/JIT time made its end-to-end median slower than serial. CUDA and MPI also ran slower end to end for this model and population. Keep those results visible; the project measures overhead as well as useful parallel work.

Numba emitted CUDA low-occupancy warnings in the small smoke run and some GPU launches in the larger run. All CUDA histories still matched serial. This is a performance observation, not a correctness failure.

## Reproduction commands

Run from the repository root with the project virtual environment active.

Windows CMD:

```bat
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood.json --population 400 --repeats 1 --threads 4 --ranks 2 --output results\phase0-smoke
```

Ubuntu:

```bash
python scripts/benchmark.py --scenario scenarios/heavy_flood.json --population 400 --repeats 1 --threads 4 --ranks 2 --output results/phase0-smoke
```

For the recorded five-repeat crowded baseline, run the same command on either OS with `scenarios/heavy_flood_crowded.json`, `--repeats 5`, and an output folder such as `results/baseline-8000`.

Generated CSV and JSON reports are kept under ignored `results/` folders. The benchmark checks per-step history hashes against serial and emits `matches_serial` for each run.

