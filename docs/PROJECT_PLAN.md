# FloodStride project plan

**Full title:** FloodStride: Parallel Urban Evacuation Simulator  
**Course:** Parallel and Distributed Computing  
**Platform:** Python on Windows first, with an Ubuntu run guide  
**Purpose:** Compare how serial, OpenMP, CUDA, and MPI compute the same crowded flood evacuation model.

## 1. Problem and agreed map

The fictional district is a 12-by-8 intersection network with city blocks between streets. Its west side is heavily flooded. The main east-west road is cut through that zone. The map contains six narrow, flood-resilient pedestrian shortcuts and ten small exit gates spread along the safer north, east, and south edges. Each exit serves only a few people per time step, so people queue.

Deep-flooded streets are closed. Other roads in the flood area take longer and add to a simple exposure score. The shortcuts bypass blocks and provide alternate ways toward the distributed exits. The model tracks use of every shortcut and service at every exit.

The map and flood are synthetic and configurable. Exposure is a model score for comparing scenarios, not a real-world safety prediction.

## 2. Scenario set

1. **Normal streets:** no flood zone or road closure.
2. **Main road flooded:** the west-side zone slows travel and closes the west section of the main road.
3. **Heavy flood:** the flood extends farther east and closes additional links.
4. **Heavy flood and crowding:** same map as heavy flood with a larger population.

Every scenario uses the same movement rules. We verify that all intersections used for starting pedestrians have a route to an exit.

## 3. Simulation rules

- The road network is represented as intersection nodes connected by two-way street or shortcut links.
- A route is selected using shortest travel cost, adjusted for flood exposure and exit queue load.
- Each link has an entry capacity per time step and a travel duration. Flooded-side links take longer; closed links cannot be used.
- Pedestrians compete for link capacity using a seeded priority order that is identical in all execution modes.
- Each exit has its own FIFO queue and service limit per time step.
- Repeated runs with the same scenario, population, and seed must produce matching step histories across modes.
- Population size, seed, flood zone, link closures, and exit capacities come from scenario inputs or command-line options.

## 4. Parallel execution modes

- **Serial:** one process performs route requests and movement updates in order; this is the correctness reference.
- **OpenMP:** Numba parallel loops calculate each pedestrian's route request and advance road travel across CPU threads.
- **CUDA:** one GPU thread handles each pedestrian's request and road-travel update. Host/device transfer time is recorded separately from kernel time.
- **MPI:** ranks own slices of the pedestrian array, calculate requests and travel updates for those pedestrians, then combine state with collectives. All ranks apply the same global road and exit capacity rules.
- **Hybrid:** combine backends only after the standalone modes match and benchmarks justify the added complexity.

MPI runs on this laptop use local processes, not separate computers. The current MPI backend synchronizes a compact shared-state model with collectives; it does not claim multi-node network performance.

## 5. Visualization plan

The shared map animation shows the evacuation itself. A separate benchmark chart compares measured simulation and end-to-end time and speedup. Run summaries include the actual OpenMP thread count, CUDA device/kernel/transfer data, and MPI rank/slice/collective data. A future detailed workload view may use these recorded metrics; it must not imply that the animation depicts physical core scheduling.

## 6. Fair performance comparison

Keep the scenario, population, seed, and stopping rule identical.

- Compare step histories and final counts against serial.
- Warm up JIT-compiled OpenMP/CUDA paths before timing.
- Repeat each configuration at least five times and report median time.
- Report setup/compile time separately from simulation time.
- Include data transfers and MPI communication in end-to-end time, and also show their component timings.
- Run one, two, and four local MPI ranks. Label them as processes on one laptop.
- Calculate speedup as serial runtime divided by parallel runtime. Calculate efficiency as speedup divided by worker count where applicable.
- Use larger populations for performance claims. The current 2,000-agent default is a demonstration size; 8,000 agents are available in the crowded scenario. Final benchmark sizes will be set from measured runtime.

## 7. Implementation phases

### Phase 0 — Requirements and setup
Completed: project name, Python environment, OpenMP, CUDA, MPI, and visualization setup checked.

### Phase 1 — Map and scenario model
Implemented: define the road network, flood closures, six shortcuts, ten exits, and configurable scenario files.

**Exit gate:** invalid exits/closures are rejected, and every start area remains connected to an exit.

### Phase 2 — Serial reference
Implemented: routes, link capacity, flood delays/exposure, exit queues, deterministic seeds, and result files.

**Exit gate:** repeated serial runs with the same seed match exactly.

### Phase 3 — Shared map visualization
Implemented: animate pedestrians, flood, road closures, shortcuts, exits, and queues on the changed road-network map.

**Exit gate:** the heavy-flood map clearly shows alternate route and gate queues.

### Phase 4 — OpenMP
Implemented and checked against serial output, including a crowded scenario.

**Exit gate:** matching results and repeatable thread-count timing.

### Phase 5 — CUDA
Implemented and checked against serial output on the RTX 3070 Ti, with kernel and transfer costs recorded.

**Exit gate:** matching results and reported kernel plus end-to-end timings.

### Phase 6 — MPI
Implemented and checked against serial output with multiple local processes; communication costs are recorded.

**Exit gate:** one, two, and four local ranks match serial output.

### Phase 7 — Benchmark and compare
Benchmark utility and comparison chart implemented. A five-repeat 8,000-person heavy-flood run was completed on the development laptop; every backend history matched serial. Repeat other populations/scenarios and include the results in the final report.

### Phase 8 — Final delivery
Windows and Ubuntu setup documents and the semester proposal are prepared. Ubuntu reproduction, the comparison dashboard, demo materials, report, and presentation remain to be completed.

**Final gate:** another student can clone the repository, install the documented packages, run each supported mode, and reproduce the summary results.

## 8. Repository and upload notes

The GitHub repository supplied for this project is named floodroute; FloodStride remains the product title used in source files and documentation. The local virtual environment and generated result files are excluded from uploads.
