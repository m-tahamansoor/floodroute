# FloodStride

**FloodStride: Parallel Urban Evacuation Simulator** is a Parallel and Distributed Computing course project. It models a fictional district with severe flooding on the west side, a closed section of the main road, six pedestrian shortcuts, and ten small exit gates spread around safer edges.

The same seeded simulation can run as a serial reference, with OpenMP CPU threads, with CUDA on an NVIDIA GPU, or with MPI processes. It records evacuation progress, exit queues, shortcut use, flood-exposure scores, and backend timing and communication details.

## Project status

The working prototype runs all four modes on Windows and Ubuntu 26.04 under WSL2 and produces an animated map. The benchmark utility repeats runs, checks each mode's step history against the serial reference, and reports median timing. Both environments use the RTX 3070 Ti, OpenMP, and MPI. WSL2 timings include its virtualization layer, so they do not represent native-boot Ubuntu performance. The known-good source, environment, and benchmark medians are recorded in [the baseline](docs/BASELINE.md); Ubuntu measurements are also in [the Ubuntu results note](docs/UBUNTU_BENCHMARK_RESULTS.md). Phase 3 replaced the OpenMP path's Python proposal-list loop with stable array grouping; its [plan](docs/PHASE3_OPENMP_PLAN.md) and [report](docs/PHASE3_OPENMP_REPORT.md) document results and limits. Phase 4 added reusable CUDA buffers and removed an unused GPU output; see the [Phase 4 plan](docs/PHASE4_CUDA_PLAN.md) and [report](docs/PHASE4_CUDA_REPORT.md). Phase 5 vectorized MPI rank-local calculations and reduced collectives; see its [plan](docs/PHASE5_MPI_PLAN.md) and [measured report](docs/PHASE5_MPI_REPORT.md). Phase 6 adds opt-in congestion-aware routing that preserves assigned exits; see its [plan](docs/PHASE6_MODEL_PLAN.md) and [results](docs/PHASE6_MODEL_REPORT.md). The [single-laptop development plan](docs/PROJECT_PLAN.md), [semester proposal](docs/PROJECT_PROPOSAL.md), and [Ubuntu guide](docs/UBUNTU_SETUP.md) cover the broader project.

![Flooded road network with closures, shortcuts, gates, and moving pedestrians](docs/assets/floodstride_heavy_flood.gif)

The chart below is a five-repeat Windows run of the heavy-flood crowding case at 8,000 people using congestion-aware routing. OpenMP and two-rank local MPI improve both simulation and end-to-end medians; CUDA still spends more time setting up and transferring data than it saves on this workload. The congestion policy lowers the maximum exit queue modestly, at the cost of route-search time and slightly higher exposure. It is opt-in; static routing remains the default. See the [Phase 5 report](docs/PHASE5_MPI_REPORT.md) and [Phase 6 report](docs/PHASE6_MODEL_REPORT.md) for measurements and limits. Ubuntu results are documented separately; results depend on hardware and workload.

![Five-run sample comparing median runtime and speedup](docs/assets/benchmark_comparison.png)

## Scaling and measured parallel costs

The static-routing scaling dashboard compares serial, OpenMP, CUDA, and local
MPI results for 400, 2,000, and 8,000 pedestrians. It shows simulation and
setup-inclusive time separately, plus paired speedup against serial. The
companion graphic shows measured MPI communication time, CUDA kernel and
transfer time, and transfer volume. These charts use repeated measurements
from this one laptop; small workloads can be dominated by setup and transfer
overhead. MPI ranks are local processes, not remote computers.

![Static-routing runtime and speedup across populations and worker counts](docs/assets/scaling_dashboard.png)

![Measured MPI communication and CUDA kernel and transfer costs](docs/assets/scaling_costs.png)

See the [five-minute demo guide](docs/DEMO_GUIDE.md) for an easy presentation
order, commands, and chart explanations, and the [Phase 7 report](docs/PHASE7_VISUALIZATION_REPORT.md)
for the measured results and limitations. The scaling figures come from the
static-routing sweep; the chart above remains the separate Phase 6 congestion
policy comparison.

## Final cross-platform check

The Windows matrix is complete. The Ubuntu comparison command reported 21
matched configurations passing history and evacuation-step checks. The
captured environment was Ubuntu 26.04 under WSL2, so its timings include the
WSL2 virtualization layer. The generated Ubuntu summary, environment, CSV,
report, and chart still need to be committed and pushed from the Ubuntu clone.
Follow the [Phase 8 guide](docs/PHASE8_CROSS_PLATFORM_GUIDE.md) and see its
[fixed matrix and correctness gates](docs/PHASE8_CROSS_PLATFORM_PLAN.md).

Phase 9 prepares the [final report, presentation, demonstration, and release](docs/PHASE9_RELEASE_PLAN.md).

The Phase 9 course report is available in [Markdown](docs/FINAL_PROJECT_REPORT.md), [DOCX](docs/FINAL_PROJECT_REPORT.docx), and [PDF](docs/FINAL_PROJECT_REPORT.pdf). The [11-slide presentation](docs/FINAL_PRESENTATION.pptx) and [slide PDF](docs/FINAL_PRESENTATION.pdf) are ready for review. Use the [five-minute demo guide](docs/PHASE9_DEMO_GUIDE.md) for the live run. The [release notes](docs/PHASE9_RELEASE_NOTES.md) record the validation and remaining publish steps. The final cross-platform report bundle still needs to be pushed from the Ubuntu clone before Phase 8 and the release are closed.

## Windows setup

Use Python 3.13 and open Command Prompt or the VS Code terminal in this repository:

```bat
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
```

The Windows MPI package installs into this environment. CUDA runs require a compatible NVIDIA driver and GPU; this project was exercised on an RTX 3070 Ti Laptop GPU.

## Run each mode

```bat
:: Serial correctness reference
.\.venv\Scripts\python.exe run_project.py --mode serial --scenario scenarios\heavy_flood.json

:: OpenMP CPU threads
.\.venv\Scripts\python.exe run_project.py --mode openmp --threads 4 --scenario scenarios\heavy_flood.json

:: CUDA GPU
.\.venv\Scripts\python.exe run_project.py --mode cuda --scenario scenarios\heavy_flood.json

:: Four MPI processes on this laptop
.\.venv\Library\bin\mpiexec.exe -n 4 .\.venv\Scripts\python.exe run_project.py --mode mpi --scenario scenarios\heavy_flood.json
```

Append `--animate` to a run to save and display the animated map. The animation shows water, closed roads, shortcuts, gates, moving pedestrians, and exit queues. It shows the simulated people and streets, not physical CPU cores. OpenMP parallel loops work on pedestrian records, CUDA launches GPU threads for those records, and MPI assigns each process a slice; the timing chart and run summaries show the actual worker counts and measured costs. Local MPI ranks are processes sharing this laptop, not separate computers.

## Try congestion-aware routing

Static routing remains the default. To let people waiting at intersections
reconsider a route to their already assigned exit based on recent road demand,
add `--routing-policy congestion` to a run:

```bat
.\.venv\Scripts\python.exe run_project.py --mode serial --routing-policy congestion --scenario scenarios\heavy_flood_crowded.json
```

The policy updates congestion pressure every step and refreshes route tables
every five steps. Its summary reports rerouted entries, pressure, and route
search time. It does not change the assigned exit or interrupt pedestrians
already on a road.

## Repeatable comparison

The benchmark command uses the same seed, scenario, and population for every mode. It verifies per-step histories against serial and writes raw runs plus median summaries under `results/`:

```bat
.\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood_crowded.json --repeats 5 --threads 4 --ranks 2
.\.venv\Scripts\python.exe scripts\plot_benchmark.py
```

To compare several population sizes and local worker counts, run the laptop scaling sweep. It repeats every listed configuration and can take longer:

```bat
.\.venv\Scripts\python.exe scripts\sweep_benchmarks.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5
```

Combined medians are written to `results/scaling-sweep/scaling_medians.csv`; per-configuration reports stay under the same ignored results folder.

Add `--routing-policy congestion` to the sweep command to compare local
workers while using congestion-aware routes. The default sweep continues to
measure the static policy.

To inspect serial Python hotspots at the same population sizes, collect diagnostic profiles. The script warms runtime imports and reports setup separately from simulation. These cProfile timings include profiler overhead and are used to find hotspots, not to claim speedups. See the [Phase 2 profile report](docs/PHASE2_PROFILE.md) for the measured result and next-step decision:

```bat
.\.venv\Scripts\python.exe scripts\profile_serial.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000
```

Text, JSON, and `.prof` files are written under `results/serial-profiles/`.

To inspect the OpenMP path before and after CPU changes, profile the Numba calls and their Python wrappers. These measurements include instrumentation overhead; use the benchmark command above for performance comparisons:

```bat
.\.venv\Scripts\python.exe scripts\profile_openmp.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4
```

OpenMP diagnostic profiles are written under `results/openmp-profiles/`.

To inspect Python work and collective costs for local MPI ranks, run the MPI profiler through the same `mpiexec` launcher used by the project. Profiled times include instrumentation overhead; use the benchmark command above for performance comparisons:

```bat
.\.venv\Library\bin\mpiexec.exe -n 4 .\.venv\Scripts\python.exe scripts\profile_mpi.py --scenario scenarios\heavy_flood_crowded.json --population 8000 --output results\mpi-profiles\pop-8000-ranks-4
```

The profiler writes one text, JSON, and `.prof` file per rank, plus a combined report under `results/`.

To inspect CUDA allocations, kernel launches, transfers, and Python host costs, run the CUDA diagnostic profiler. Instrumented timings are not benchmark timings:

```bat
.\.venv\Scripts\python.exe scripts\profile_cuda.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000
```

CUDA diagnostic profiles are written under `results/cuda-profiles/`.

It reports simulation time separately from setup/JIT time and includes CUDA transfers and MPI communication. Small laptop workloads may run slower on a GPU or multiple MPI ranks because launch, transfer, and communication overhead can exceed the saved computation; report measured results honestly.

The project folder includes separate Windows and Ubuntu requirement files. The Windows guide above covers initial setup; Ubuntu commands are in `docs/UBUNTU_SETUP.md`.

## Scenarios

- `scenarios/normal.json` — ordinary streets without floodwater.
- `scenarios/main_road_flood.json` — west-side water slows travel and closes the main-road segment.
- `scenarios/heavy_flood.json` — a wider flood zone and additional closures.
- `scenarios/heavy_flood_crowded.json` — heavy flooding with a larger crowd.

Each scenario describes a 12-by-8 intersection network, ten small distributed exits, and six shortcut links. Scenario files let you change the population, flood footprint, closures, and capacities.

## Outputs and model limits

Each run writes a per-step CSV and summary JSON. CUDA summaries include kernel and transfer measurements; MPI summaries include process count, owned-agent slice sizes, collective count, and logical payload. `results/` and `.venv/` are ignored by Git.

This is a course-scale route-and-queue model, not a full social-force model or a real city's live map. Flood-exposure values are simplified comparison scores, so the simulator is not for real evacuation advice.

The program is an ordinary user-space Python application. It does not inspect other applications, read or change their data, or modify Windows. CPU/GPU work is limited to the simulation arrays created by this project.
