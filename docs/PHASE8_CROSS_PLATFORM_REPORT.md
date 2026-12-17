# Phase 8 — Windows and Ubuntu 26.04 LTS under WSL2 comparison

## Experiment and environment

Scenario: `scenarios/heavy_flood_crowded.json`; seed 7; static routing; five repeats.
Windows and Ubuntu 26.04 LTS under WSL2 were measured on the same laptop. The Linux run used WSL2. These timing ratios include the WSL2 virtualization layer and do not represent bare-metal Windows versus native-boot Ubuntu performance. MPI ranks are local processes.

| Item | Windows | Ubuntu |
|---|---|---|
| OS | Windows 11; build 10.0.26300 | Ubuntu 26.04 LTS; kernel 6.18.33.2-microsoft-standard-WSL2 |
| Python | CPython 3.13.11 | CPython 3.14.4 |
| CPU | AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD; AMD64; 16 logical processors | not reported; x86_64; 16 logical processors |
| GPU | NVIDIA GeForce RTX 3070 Ti Laptop GPU (driver 610.91, 8192 MiB) | NVIDIA GeForce RTX 3070 Ti Laptop GPU (driver 610.91, 8192 MiB) |
| MPI | Intel(R) MPI Library 2021.19.2 for Windows* OS | Open MPI v5.0.10, package: Debian OpenMPI, ident: 5.0.10, repo rev: v5.0.10, Feb 23, 2026 |
| Packages | numpy 2.4.6; numba 0.68.1; numba-cuda 0.30.4; mpi4py 4.1.2; matplotlib 3.11.2 | numpy 2.4.6; numba 0.68.1; numba-cuda 0.30.4; mpi4py 4.1.2; matplotlib 3.11.2 |

All three population sizes (400, 2,000, 8,000), OpenMP thread counts (1, 2, 4), CUDA, and MPI rank counts (1, 2, 4) were measured on each OS.
Each OS completed 21 backend configurations. All parallel runs matched their same-OS serial histories. The paired OS rows have equal evacuation step counts.

The time ratio is `Ubuntu median / Windows median`; values above 1 mean Ubuntu took longer. Each OS speedup uses its own same-workload serial reference. Simulation and setup-inclusive end-to-end times remain separate.

## Relative timing

![Ubuntu-to-Windows timing ratios by population and backend](assets/platform_comparison.png)

| People | Backend | Workers | Windows simulation (s) | Ubuntu simulation (s) | Ubuntu/Windows | Windows end-to-end (s) | Ubuntu end-to-end (s) | Ubuntu/Windows | Steps |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 400 | CUDA | 1 | 0.365350 | 0.238054 | 0.652× | 3.494928 | 2.018126 | 0.577× | 81 |
| 400 | MPI | 1 | 0.033760 | 0.021620 | 0.640× | 0.105190 | 0.046993 | 0.447× | 81 |
| 400 | MPI | 2 | 0.050432 | 0.030473 | 0.604× | 0.121099 | 0.057451 | 0.474× | 81 |
| 400 | MPI | 4 | 0.063778 | 0.031777 | 0.498× | 0.145168 | 0.067223 | 0.463× | 81 |
| 400 | OPENMP | 1 | 0.017790 | 0.009334 | 0.525× | 1.038373 | 0.325519 | 0.313× | 81 |
| 400 | OPENMP | 2 | 0.019541 | 0.012001 | 0.614× | 1.043724 | 0.310084 | 0.297× | 81 |
| 400 | OPENMP | 4 | 0.022454 | 0.012018 | 0.535× | 1.077416 | 0.319350 | 0.296× | 81 |
| 2,000 | CUDA | 1 | 0.673269 | 0.382522 | 0.568× | 4.235540 | 2.167178 | 0.512× | 128 |
| 2,000 | MPI | 1 | 0.096587 | 0.045724 | 0.473× | 0.214350 | 0.103949 | 0.485× | 128 |
| 2,000 | MPI | 2 | 0.140175 | 0.048509 | 0.346× | 0.291892 | 0.099770 | 0.342× | 128 |
| 2,000 | MPI | 4 | 0.157561 | 0.078491 | 0.498× | 0.339848 | 0.158496 | 0.466× | 128 |
| 2,000 | OPENMP | 1 | 0.059350 | 0.028129 | 0.474× | 1.343735 | 0.355097 | 0.264× | 128 |
| 2,000 | OPENMP | 2 | 0.065445 | 0.035960 | 0.549× | 1.219414 | 0.374185 | 0.307× | 128 |
| 2,000 | OPENMP | 4 | 0.073348 | 0.031647 | 0.431× | 1.346875 | 0.356493 | 0.265× | 128 |
| 8,000 | CUDA | 1 | 2.385549 | 1.379255 | 0.578× | 6.165220 | 3.326610 | 0.540× | 431 |
| 8,000 | MPI | 1 | 0.550473 | 0.363588 | 0.661× | 0.906956 | 0.535078 | 0.590× | 431 |
| 8,000 | MPI | 2 | 0.742907 | 0.283344 | 0.381× | 1.273059 | 0.455536 | 0.358× | 431 |
| 8,000 | MPI | 4 | 0.781757 | 0.386632 | 0.495× | 1.340862 | 0.626323 | 0.467× | 431 |
| 8,000 | OPENMP | 1 | 0.362524 | 0.177421 | 0.489× | 1.856290 | 0.687635 | 0.370× | 431 |
| 8,000 | OPENMP | 2 | 0.354906 | 0.171795 | 0.484× | 1.748546 | 0.622229 | 0.356× | 431 |
| 8,000 | OPENMP | 4 | 0.386396 | 0.173912 | 0.450× | 1.787910 | 0.624280 | 0.349× | 431 |

## Same-OS speedups

| People | Backend | Workers | Windows simulation | Ubuntu simulation | Windows end-to-end | Ubuntu end-to-end |
|---:|---|---:|---:|---:|---:|---:|
| 400 | CUDA | 1 | 0.135× | 0.072× | 0.033× | 0.018× |
| 400 | MPI | 1 | 1.540× | 0.769× | 1.143× | 0.743× |
| 400 | MPI | 2 | 0.756× | 0.553× | 0.788× | 0.609× |
| 400 | MPI | 4 | 0.599× | 0.546× | 0.658× | 0.536× |
| 400 | OPENMP | 1 | 2.076× | 1.805× | 0.091× | 0.108× |
| 400 | OPENMP | 2 | 1.847× | 1.390× | 0.083× | 0.114× |
| 400 | OPENMP | 4 | 1.652× | 1.407× | 0.084× | 0.112× |
| 2,000 | CUDA | 1 | 0.318× | 0.248× | 0.084× | 0.063× |
| 2,000 | MPI | 1 | 2.490× | 1.986× | 1.675× | 1.274× |
| 2,000 | MPI | 2 | 1.534× | 1.960× | 1.180× | 1.406× |
| 2,000 | MPI | 4 | 1.849× | 1.200× | 1.286× | 0.857× |
| 2,000 | OPENMP | 1 | 3.607× | 3.350× | 0.267× | 0.388× |
| 2,000 | OPENMP | 2 | 3.524× | 2.619× | 0.283× | 0.363× |
| 2,000 | OPENMP | 4 | 3.186× | 2.870× | 0.269× | 0.371× |
| 8,000 | CUDA | 1 | 0.797× | 0.629× | 0.362× | 0.301× |
| 8,000 | MPI | 1 | 3.716× | 2.357× | 2.635× | 1.862× |
| 8,000 | MPI | 2 | 2.475× | 3.062× | 1.703× | 2.210× |
| 8,000 | MPI | 4 | 2.402× | 2.390× | 1.651× | 1.736× |
| 8,000 | OPENMP | 1 | 5.241× | 4.960× | 1.223× | 1.504× |
| 8,000 | OPENMP | 2 | 5.513× | 5.375× | 1.326× | 1.722× |
| 8,000 | OPENMP | 4 | 4.822× | 4.883× | 1.226× | 1.582× |

## Correctness and interpretation

All parallel-to-serial history checks passed within each environment, and the corresponding Windows/Ubuntu 26.04 LTS under WSL2 entries have the same simulated evacuation step count. Timing differences reflect the full software environment, including OS, Python packages, MPI implementation, GPU driver, and system load. The Linux run used WSL2. These timing ratios include the WSL2 virtualization layer and do not represent bare-metal Windows versus native-boot Ubuntu performance. These are measurements from one laptop, not a multi-computer scaling result or real evacuation guidance.

The complete sanitized source summaries and environment snapshots are in `docs/data/`. The numeric comparison is in `docs/data/platform_timing_comparison.csv`.
