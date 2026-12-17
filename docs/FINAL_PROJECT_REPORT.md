# FloodStride: Parallel Urban Evacuation Simulator

## Course project report

**Course:** Parallel and Distributed Computing  
**Project type:** Reproducible simulation and performance study  
**Hardware scope:** One laptop with an NVIDIA GeForce RTX 3070 Ti Laptop GPU  
**Execution modes:** Serial, OpenMP, CUDA, and local MPI

## Abstract

FloodStride models pedestrian movement through a fictional district during a flood. Some roads slow down or close, shortcuts provide alternate routes, and small exit gates serve people at limited rates. The same seeded workload runs in a serial reference implementation and three parallel implementations: CPU threads with OpenMP, GPU kernels with CUDA, and multiple local processes with MPI.

The project asks how those execution modes affect both correctness and runtime on one laptop. Each parallel run is checked against the serial per-step history. The five-repeat Windows scaling matrix covered 400, 2,000, and 8,000 pedestrians. On the 8,000-person case, OpenMP with four threads completed the simulation in a median 0.386 seconds and had a 1.23× end-to-end speedup. One-rank MPI reached 2.63× end-to-end speedup. CUDA was slower than serial on this workload because GPU setup and data movement cost more than the parallel work saved. These measurements show that performance depends on workload size and overhead. A GPU or extra workers do not always run faster.

A separate cross-platform check ran Windows and Ubuntu 26.04 under WSL2 on the same laptop. Its comparison command reported 21 matched configurations passing history and evacuation-step checks. WSL2 timing includes virtualization overhead. This project is an educational synthetic model, not a live city system or a source of evacuation advice.

## 1. Problem and project question

During a flood, a district’s roads can become slow or unusable while people gather at a limited number of exits. A planner may want to explore how closures, alternate paths, road capacity, and gate service rates affect evacuation time and queues. Running the same scenario for several population sizes and execution modes also creates a useful computing workload.

FloodStride addresses this problem with a reproducible route-and-queue simulation. Its main computing question is:

> For the same modeled evacuation workload, how do serial execution, OpenMP CPU threads, CUDA GPU kernels, and local MPI processes compare in correctness and runtime on one laptop?

The project focuses on the practical effects of parallel programming: dividing independent pedestrian calculations, keeping shared capacity decisions deterministic, moving data to and from a GPU, and communicating process-owned records through MPI.

## 2. Model and assumptions

The district is represented as a 12 by 8 grid of intersections. In the heavy-flood-and-crowding scenario, 65% of the initial population starts in the four western columns. A wide flood zone slows travel on the west side. Four sections of the main east-west road are closed. Six shortcuts connect alternative parts of the road network, and ten small gates are spread along the safer north, east, and south edges.

Roads have a travel duration, per-step entry capacity, and flood exposure score. A pedestrian receives an assigned gate and route. The scenario uses a fixed random seed, so the serial and parallel modes start with the same generated state and priority order. At each step, people request road entry, roads limit how many can enter, travelers advance, and gates serve queued arrivals at limited rates.

The model uses simplified shortest-path and queue rules. Flood exposure is a comparison score. Pedestrians do not interact through a full physical crowd model. The simulation does not use live geographic or weather data, and it does not represent a real district.

The optional congestion-aware route policy refreshes routes at intersections using recent road demand while keeping each pedestrian’s assigned exit fixed. Static routing remains the default and is the policy used by the final scaling matrix.

## 3. Serial reference and deterministic rules

The serial implementation defines the expected behavior. It initializes the seeded population, creates routes to the gates, and then processes each time step. Capacity rules decide which requests may enter each road. Exit queues apply the configured service rates.

Parallel workers calculate independent pedestrian proposals or movement state. Shared road and exit limits still require a single consistent decision order. Stable grouping preserves seeded priority among pedestrians who request the same road. The MPI ranks synchronize rank-owned records before the shared decisions are applied. This design lets the project compare different execution modes without changing the simulated rules.

## 4. Parallel implementations

### OpenMP CPU threads

Numba OpenMP loops compute per-pedestrian route requests and movement updates in parallel. Each worker handles independent array entries. A stable array-based grouping step collects requests by road while preserving their seeded priority order. The program applies road capacity decisions after grouping.

This mode demonstrates data-parallel CPU work. Its setup-inclusive time includes Numba initialization or compilation where applicable. The optimization also changed Python-side proposal grouping, so its speedup against the serial Python implementation is not a pure measure of adding CPU threads. OpenMP thread scaling must also be compared with the one-thread OpenMP run.

### CUDA GPU

CUDA kernels compute independent pedestrian work on the NVIDIA GPU. The host prepares arrays, transfers them to the device, launches kernels, and brings results back for the shared road and gate decisions.

The project records kernel time and host-to-device and device-to-host costs and byte counts. The GPU has many execution lanes, but a workload must provide enough parallel work to offset setup, kernel-launch, synchronization, and transfer costs. The measured results retain those costs rather than treating kernel time as the complete run.

### MPI processes

MPI divides pedestrians into contiguous rank-owned slices. Each rank calculates proposals and movement for its pedestrians. It then uses collective gathers to synchronize those records so every process applies the same global road and gate decisions.

MPI ranks run as local processes on this laptop and share its processor, memory, and system resources. They are not remote computers and do not form a multi-machine cluster. The benchmark records rank count, rank-owned population sizes, collective counts, logical payload, communication time, and total runtime.

## 5. Benchmark and correctness method

The final scaling workload uses:

- Scenario: heavy flood and crowding
- Routing: static
- Seed: 7
- Populations: 400, 2,000, and 8,000
- OpenMP: 1, 2, and 4 threads
- CUDA: the laptop’s RTX 3070 Ti
- MPI: 1, 2, and 4 local ranks
- Repetitions: five per configuration

The sweep runs configurations sequentially to avoid competing benchmarks on the same laptop. For each configuration, it runs a paired serial reference and compares every parallel repetition’s per-step history with the serial output. The benchmark reports medians.

Simulation time covers the simulation loop. End-to-end time includes setup and simulation. CUDA kernel and transfer times are measured components within the computation; they do not sum to the full simulation time. MPI communication time is measured separately. Speedup is the paired serial median divided by the parallel median for the same workload and time boundary. A value above 1 means the parallel run was faster.

The Windows matrix completed all 21 configurations. Each of the 105 parallel repetitions matched its serial history, and each selected population evacuated. The separate Ubuntu comparison command reported 21 matched Windows/Ubuntu configurations passing history and evacuation-step checks. Its Linux environment metadata identifies Ubuntu 26.04 under WSL2.

## 6. Performance results

The table highlights the 8,000-person Windows workload from the saved Phase 8 Windows summary. Times are medians from five runs. Simulation and setup-inclusive end-to-end results use their own paired serial denominator.

| Mode and workers | Simulation median | End-to-end median | Simulation speedup | End-to-end speedup |
|---|---:|---:|---:|---:|
| OpenMP, 4 threads | 0.386 s | 1.788 s | 4.82× | 1.23× |
| CUDA, RTX 3070 Ti | 2.386 s | 6.165 s | 0.80× | 0.36× |
| MPI, 1 local rank | 0.550 s | 0.907 s | 3.72× | 2.63× |
| MPI, 2 local ranks | 0.743 s | 1.273 s | 2.47× | 1.70× |
| MPI, 4 local ranks | 0.782 s | 1.341 s | 2.40× | 1.65× |

![Windows Phase 8 scaling dashboard for the static-routing workload](assets/final_scaling_dashboard.png)

The OpenMP implementation reduced the 8,000-person simulation time and its setup-inclusive time. At 400 and 2,000 people, the simulation work was faster but Numba setup made the end-to-end result slower than serial. At 8,000 people, four-thread OpenMP took longer than one- and two-thread OpenMP in the five-repeat matrix. The larger gain over the serial implementation comes from the optimized compiled array path as well as the parallel programming changes. It should not be described as five-fold scaling from four CPU threads.

The best measured MPI result at 8,000 people used one rank. Two and four local ranks took longer because process coordination and communication added cost on this single laptop. At 400 people, extra MPI workers also add overhead that can exceed the saved computation.

In the Windows matrix, CUDA was slower than serial for both measured time boundaries in this workload. At 8,000 people, the median kernel time was 0.256 seconds, while host-to-device transfer took 1.369 seconds and device-to-host transfer took 0.418 seconds. The benchmark transferred about 148.274 MB to the GPU and 103.440 MB back. Python work, route decisions, and synchronization also contribute to simulation time, so the three CUDA stage times are not a complete additive breakdown.

MPI communication in the Windows matrix at 8,000 people measured 0.032 seconds for one rank, 0.117 seconds for two ranks, and 0.194 seconds for four ranks. Those values help explain why adding local ranks did not improve runtime here.

![Measured MPI communication and CUDA kernel and transfer costs](assets/final_scaling_costs.png)

## 7. Cross-platform validation

The same static-routing matrix was run on Windows and Ubuntu 26.04 under WSL2 on this laptop. The comparison command reported 21 matched configurations and stated that each row passed history and evacuation-step checks. This report uses the Windows medians from the saved Phase 8 Windows summary and makes no Windows-to-WSL2 timing-ratio claim. WSL2 adds a virtualization layer, so its timing describes Ubuntu under WSL2 rather than native-boot Ubuntu.

WSL2 adds a virtualization layer to the Ubuntu environment. The comparison is Windows versus Ubuntu under WSL2, not a bare-metal dual-boot operating-system comparison. Differences may also reflect Python, package, MPI-library, GPU-driver, and system-load differences. The measurements describe this laptop and software setup.

## 8. Bottlenecks and lessons

The project exposed several different cost sources:

1. **Python orchestration:** profiling found proposal collection to be a major serial cost. Stable array grouping removed per-person Python list-building from the OpenMP path.
2. **JIT startup:** OpenMP can save simulation time while still taking longer from startup to finish on small cases.
3. **GPU movement:** transferring arrays and launching work can cost more than the GPU calculation saves for this route-and-queue model.
4. **MPI coordination:** ranks divide agent work, but synchronized decisions require collecting records. More local ranks can increase communication and coordination cost.
5. **Shared decision rules:** capacity arbitration limits how much work can run independently. Preserving deterministic priority is necessary for exact history comparisons.

Parallel execution is a tool for matching computation to workload. A method that is useful for a larger case may be inefficient for a small one. Reporting both simulation time and end-to-end time prevents startup and movement costs from disappearing from the comparison.

## 9. Limitations and safe interpretation

- The district, population generation, road network, flood effects, and exposure values are synthetic.
- The route-and-queue model omits many real pedestrian, infrastructure, and emergency-response factors.
- The simulator does not ingest live maps, flood forecasts, or city data.
- It is a course prototype and must not guide a real evacuation.
- Results use one laptop. MPI ranks share its local resources, so the experiment does not show cluster scaling.
- Ubuntu timings come from WSL2 and include its virtualization overhead.
- Timings depend on the hardware, software environment, background load, and workload. They are not universal performance guarantees.
- The model’s deterministic arbitration and same-seed history checks establish implementation consistency, not real-world model validity.

## 10. Reproduction

From the repository root on Windows, run the short correctness benchmark:

    .\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood.json --population 400 --repeats 1 --threads 4 --ranks 2 --output results\phase9-smoke

To rerun the five-repeat Windows matrix and generate charts for that new run:

    .\.venv\Scripts\python.exe scripts\sweep_benchmarks.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5 --routing-policy static --output results\phase9-reproduction
    .\.venv\Scripts\python.exe scripts\plot_scaling.py results\phase9-reproduction\scaling_summary.json --dashboard docs\assets\final_scaling_dashboard.png --costs docs\assets\final_scaling_costs.png

To recreate the final charts directly from the committed Windows summary without rerunning the matrix:

    .\.venv\Scripts\python.exe scripts\plot_scaling.py docs\data\windows_scaling_summary.json --dashboard docs\assets\final_scaling_dashboard.png --costs docs\assets\final_scaling_costs.png

A new sweep may produce different medians under a different system load. The report’s table and final charts use the committed Windows summary.

The cross-platform workflow and WSL2 labeling steps are in [the Phase 8 guide](PHASE8_CROSS_PLATFORM_GUIDE.md). The five-minute presentation sequence is in [the demo guide](DEMO_GUIDE.md).

## 11. Conclusion

FloodStride demonstrates serial reference execution, CPU threading, GPU kernels, and MPI process ownership within one reproducible simulation. The strongest practical result is that performance depends on workload size and on where setup, transfer, and communication costs occur. The 8,000-person Windows workload benefited from the optimized OpenMP path and local MPI, while CUDA and additional MPI ranks added more overhead than useful speed for this workload. Correctness checks matched the parallel histories to serial, and the cross-platform comparison command reported matching histories and evacuation steps across Windows and Ubuntu under WSL2.

The project therefore answers its PDC question with a measured trade-off: parallel methods can help when enough computation is available, but their overhead must be included, and a correct simulation result does not establish that the synthetic model describes a real emergency.

## Project sources

- [Project proposal](PROJECT_PROPOSAL.md)
- [Development plan](PROJECT_PLAN.md)
- [Baseline and environment](BASELINE.md)
- [Phase 3 OpenMP report](PHASE3_OPENMP_REPORT.md)
- [Phase 4 CUDA report](PHASE4_CUDA_REPORT.md)
- [Phase 5 MPI report](PHASE5_MPI_REPORT.md)
- [Phase 6 model report](PHASE6_MODEL_REPORT.md)
- [Phase 7 scaling report](PHASE7_VISUALIZATION_REPORT.md)
- [Phase 8 comparison plan](PHASE8_CROSS_PLATFORM_PLAN.md)
- [Benchmark source data](data/windows_scaling_summary.json)
- [Environment metadata](data/windows_environment.json)
- [Benchmark runner](../scripts/sweep_benchmarks.py)
- [Cross-platform checker](../scripts/compare_platforms.py)

