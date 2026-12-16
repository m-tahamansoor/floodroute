# Ubuntu benchmark results

## Test setup

- Scenario: heavy flood and crowding, 8,000 pedestrians, seed 7.
- Repetitions: five per mode; the benchmark checked each step-history CSV against serial.
- Hardware: NVIDIA GeForce RTX 3070 Ti Laptop GPU.
- OpenMP: four threads.
- MPI: two local processes on the same laptop.
- Python: 3.14, based on the environment path in the run output.
- Outcome: every run evacuated all 8,000 pedestrians in 431 steps; every parallel history matched serial.

## Median timings

| Mode | Median simulation time | Median setup + simulation | Simulation speedup vs serial | End-to-end speedup vs serial |
|---|---:|---:|---:|---:|
| Serial | 0.920 s | 1.050 s | 1.00× | 1.00× |
| OpenMP, 4 threads | 0.656 s | 1.149 s | 1.40× | 0.91× |
| CUDA | 2.669 s | 4.865 s | 0.34× | 0.22× |
| MPI, 2 local ranks | 2.903 s | 3.089 s | 0.32× | 0.34× |

OpenMP was about 1.40 times faster during the simulation portion, but its setup/JIT time made the full one-run experience slightly slower than serial. CUDA and MPI were slower on this case because transfer, launch, and communication overhead exceeded the computation they saved. These are measurements from one laptop and should not be generalized to other systems.

Numba printed CUDA low-occupancy warnings during this run. The warnings did not prevent execution or affect correctness; all CUDA results matched serial. The small 400-pedestrian smoke run is especially too small to keep the GPU busy.

The summary and chart were generated on Ubuntu under `results/ubuntu-final/`. That folder is runtime output and is intentionally excluded from Git; the medians above are kept here for the project record.

