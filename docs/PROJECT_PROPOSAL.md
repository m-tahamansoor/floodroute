# Semester Project Proposal

## FloodStride: Parallel Urban Evacuation Simulator

**Course:** Parallel and Distributed Computing  
**Project type:** Software prototype and performance study  
**Target platform:** Windows first, then Ubuntu  
**Team:** Student project

## 1. Problem statement

During a flood, people may need to leave a city district while some streets are closed, slow, or crowded. A planner needs to compare possible conditions: how long evacuation takes, where queues grow, and whether alternate paths and exits help. Repeating a large simulation for many scenarios can take substantial computation, so the project will compare serial execution with CPU threads, a GPU, and multiple processes.

## 2. Proposed solution

Build a reproducible pedestrian route-and-queue simulator for a fictional street district. The west side is heavily flooded, a section of the main road is closed, six narrow shortcuts connect alternate routes, and ten small gates are distributed along the safer edges. Road links have capacities and travel times. Each exit has a limited service rate, creating queues when too many people arrive together.

The model will use a fixed random seed so each execution mode gets the same people, starting points, route assignments, and priority order. A serial implementation will be the reference. OpenMP, CUDA, and MPI will calculate independent per-person route requests and road movement in parallel while preserving the same global capacity and queue rules. The application will save step-by-step CSV data, a JSON summary, and an animated map.

## 3. Parallel and distributed computing methods

| Method | How it is used | What is measured |
|---|---|---|
| Serial | Processes each person's update in a single execution stream; defines expected results. | Simulation and end-to-end time. |
| OpenMP | Numba `prange` loops distribute independent pedestrian calculations across CPU threads. | Thread count, simulation time, setup time, speedup. |
| CUDA | A GPU thread computes route requests or advances one pedestrian; host-device transfers are timed and counted. | GPU model, kernel time, transfer time/bytes, end-to-end time. |
| MPI | Each rank owns a contiguous share of pedestrian records; collectives combine updates before shared road-capacity decisions. | Rank count, owned agents, collective count, logical payload, communication and end-to-end time. |

The MPI version is a local multi-process demonstration on one laptop. It will not be presented as a multi-computer network test. Combining technologies in a hybrid run is a later extension and will only be attempted if the standalone versions remain correct.

## 4. Scope and assumptions

- The map is synthetic, configurable, and small enough for a semester implementation.
- The prototype targets thousands of pedestrians first. It does not claim to model one or two million people.
- Routing, flood exposure, and pedestrian movement are simplified. The project does not implement a full social-force model, live GIS data, or real emergency advice.
- Each execution mode must use identical scenario inputs, population, random seed, and stopping conditions.
- Parallel runs must match the serial per-step results before their timing is compared.
- JIT/setup cost, GPU data transfers, and MPI communication will be reported separately as well as in end-to-end time.

## 5. Evaluation plan

For each scenario, run the serial reference and the available parallel modes with the same seed and population. Repeat configurations at least five times for final results. Report median simulation time and median end-to-end time; show setup/JIT, CUDA transfer, and MPI communication costs separately. Calculate speedup as serial median time divided by parallel median time. For CPU threads and MPI ranks, report efficiency as speedup divided by worker count. GPU results will be reported as a GPU-vs-serial comparison, without treating GPU cores as equivalent CPU workers.

Correctness checks compare every row of the step-history CSV with the serial reference and compare final evacuated counts, queues, shortcut use, and exposure. Performance results will include the scenario name, population, seed, hardware, thread/rank count, and repeat count. Small workloads may not speed up because launch and communication overhead can exceed the parallel work; negative speedup is still a valid result to explain.

## 6. Expected deliverables

1. A configurable synthetic flooded-district map and scenario set.
2. Serial, OpenMP, CUDA, and MPI implementations with reproducible outputs.
3. An animated map that displays flooding, road closures, shortcuts, pedestrians, and gate queues.
4. A benchmark utility that checks backend histories and summarizes repeated timings.
5. Setup instructions for Windows and a later Ubuntu reproduction guide.
6. A written report and presentation explaining algorithms, PDC concepts, measurements, limitations, and lessons learned.

## 7. Semester schedule

| Weeks | Work |
|---|---|
| 1–2 | Confirm requirements, set up Python/CUDA/MPI, define scenario format. |
| 3–4 | Implement map validation, serial route-and-queue simulation, and output files. |
| 5 | Add map animation and verify the flooded-road scenario. |
| 6–7 | Implement and compare OpenMP kernels. |
| 8–9 | Implement CUDA kernels; measure transfers and separate JIT from run time. |
| 10–11 | Implement MPI pedestrian slices and validate with multiple local ranks. |
| 12 | Run repeated benchmarks and make comparison charts. |
| 13 | Reproduce on Ubuntu and resolve platform differences. |
| 14 | Finish report, presentation, and live demonstration. |

## 8. Main risks and responses

- **GPU or MPI is slower for a small case:** increase the benchmark population where practical and report full transfer/communication costs rather than hiding overhead.
- **Parallel modes produce different outputs:** use one serial reference, a fixed seed, deterministic capacity arbitration, and exact history comparisons.
- **Windows and Ubuntu package/runtime differences:** maintain separate requirement files and run the same correctness scenario on each platform.
- **Model oversimplifies real evacuation:** keep claims limited to a course simulator and explicitly document the model assumptions.

