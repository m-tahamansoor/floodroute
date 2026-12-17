# FloodStride single-laptop development plan

**Project:** FloodStride: Parallel Urban Evacuation Simulator

**Course:** Parallel and Distributed Computing

**Target hardware:** one Windows/Ubuntu laptop, one NVIDIA RTX 3070 Ti Laptop GPU, local CPU threads and MPI processes

**Main question:** How do serial, OpenMP, CUDA, and local MPI execution compare for the same reproducible flooded-district evacuation workload?

## Engineering decision and scope

Keep the current road-network, flood, capacity, and exit-queue model as the project baseline. It is already implemented in four execution modes, has an animated map, and produces per-step results. First improve measurement and reduce overhead in the existing algorithms. This keeps the work comparable and within the one-laptop limit.

The current simulation is a course-scale route-and-queue model. It does not claim to be a full social-force model, a live city model, or an operational evacuation tool. A bounded extension such as rerouting at intersections based on measured congestion can be added after the four modes remain correct and profiling shows it is feasible. A million-agent target is outside the project scope unless the laptop demonstrates that scale.

MPI runs use several processes on this one laptop. They are useful for studying partitioning and communication overhead; they do not represent a multi-computer cluster. CUDA runs use the laptop's single GPU. MPI and CUDA will be benchmarked separately. A hybrid MPI+CUDA run is optional and only proceeds if it adds clear course value without destabilizing the standalone modes.

## Existing baseline

- The same seeded map and movement rules run in serial, OpenMP, CUDA, and MPI modes.
- Four scenarios cover normal streets, main-road flooding, heavy flooding, and crowding.
- The map uses a heavily flooded west side, a closed arterial segment, six shortcuts, and ten small exit gates.
- An 8,000-person heavy-flood case completed in 431 steps on Windows and Ubuntu under WSL2; all parallel step histories matched serial.
- Five-repeat results exist for Windows and Ubuntu 26.04 under WSL2 on this laptop. Ubuntu timings include the WSL2 virtualization layer and do not represent native-boot Ubuntu performance. OpenMP reduced simulation time on the measured workloads; CUDA and MPI end-to-end costs include transfers, launches, setup, and communication.
- The repository already has a run benchmark, a result chart, and map animation. Remaining work focuses on deeper scaling measurements and targeted improvements.

## Phases and exit gates

### Phase 0 — Freeze and document the baseline

Record the current commit, hardware, Python versions, benchmark commands, and correctness results. Keep generated outputs out of Git and retain reproducible scripts and selected charts.

**Status:** complete. The pushed baseline commit, laptop environment, four-mode smoke results, and five-repeat Windows/Ubuntu medians are recorded in BASELINE.md. Both OS smoke runs passed, and the Ubuntu results note is pushed.

**Exit gate:** a clean checkout can run the four-mode 400-person smoke benchmark on either OS, and the Ubuntu result note is pushed. Met.

### Phase 1 — Define the one-laptop experiment matrix

Use one scenario, seed, population, and stopping rule for each comparison. Start with 400, 2,000, and 8,000 pedestrians. Measure OpenMP at 1, 2, and 4 threads; CUDA on the one GPU; and MPI at 1, 2, and 4 local ranks. Try larger populations only when runtime and memory remain comfortable.

Use at least five repetitions for final numbers. Warm up JIT paths, preserve each run's summary, and compare every step-history file to serial. The new sweep script automates this matrix and writes combined CSV/JSON summaries under the ignored results folder.

**Status:** tooling complete. A short 400-person sweep passed for OpenMP, CUDA, and MPI; earlier smoke runs also covered four OpenMP threads and two MPI ranks. The full population/worker-count matrix is reserved for final experiments after optimization.

**Exit gate:** the sweep script runs a small configuration set and checks every result against serial. Met.

### Phase 2 — Profile the serial reference

Measure initialization, route proposals, capacity arbitration, movement, exit queues, and result writing separately where practical. Identify which stages dominate as population grows. Keep the serial run as the definition of model behavior.

**Status:** complete. `scripts/profile_serial.py` warms the serial path, profiles setup separately from simulation, and saves text, JSON, and `.prof` artifacts. Across three captures, the 8,000-person profile attributes about 70% of run time to proposal collection and about 20% to serial road advancement. Setup profiling also shows exit assignment taking about 0.396 seconds at 8,000 people. Full methodology, results, and the Phase 3 target are recorded in [the Phase 2 profile report](PHASE2_PROFILE.md). Profiled seconds are diagnostic only, not benchmark timings.

**Exit gate:** profiles for 400, 2,000, and 8,000 pedestrians complete, each evacuates its population, reports both setup and run stages, and reproduces the same per-step history digest on a repeated run. The results identify proposal collection as the first measured OpenMP optimization target. Met.

### Phase 3 — Improve OpenMP on the CPU

Start by profiling the OpenMP path around proposal generation and deterministic capacity-arbitration grouping, since the serial profile attributes about 70% of the 8,000-person run to proposal collection. Parallelize only independent per-pedestrian work. Keep road-capacity arbitration deterministic. Compare 1, 2, and 4 threads, include setup/JIT time, and check exact step-history agreement.

**Status:** complete. Stable array grouping replaced the Python per-pedestrian proposal-list construction while preserving seeded priority within each road. All nine crowded-scenario population/thread histories matched serial, as did additional scenario checks. Five-repeat measurements showed a large-workload simulation improvement, while the measured thread-count scaling remained modest and small runs stayed setup-bound. See the [Phase 3 plan](PHASE3_OPENMP_PLAN.md) and [Phase 3 report](PHASE3_OPENMP_REPORT.md) for the method, measurements, and limitations.

**Exit gate:** report simulation and end-to-end medians, serial/OpenMP speedups, and thread scaling efficiency; retain changes that improve a useful workload or clearly demonstrate parallel scaling. Met.

### Phase 4 — Improve CUDA on the single GPU

Profile kernel time, host-to-device/device-to-host bytes and time, launch count, and host-side work. Reduce repeated allocation and copying where the current control flow permits. Measure small and crowded cases because launch and transfer costs behave differently by size.

**Status:** complete. CUDA now reuses 11 device and 3 host output buffers per simulation and no longer copies the unused target-node proposal. Five-run measurements and allocation/transfer evidence are recorded in the [Phase 4 report](PHASE4_CUDA_REPORT.md); CUDA simulation time at 8,000 people now roughly matches serial, while end-to-end time remains slower due to setup and transfers.

**Exit gate:** CUDA output matches serial at every selected size, and the report separates kernel, transfer, setup, and complete-run time. Report a slowdown accurately if it remains. Met.

### Phase 5 — Improve local MPI scaling

Keep rank ownership explicit and measure 1, 2, and 4 local ranks. Profile the current collective traffic and Python-side rank work. Reduce communication only when the update remains deterministic and can still be checked against serial.

**Status:** complete. NumPy masks and indexed operations replaced Python agent loops in rank-owned proposal and movement calculations. MPI collectives fell from 9 to 3 per simulation step. Uneven and empty rank slices passed; all 400/2,000/8,000-person histories matched serial at 1, 2, and 4 ranks. Five-repeat results at 400 and 8,000 people show the expected small-workload overhead and a 3.0–3.7× simulation speedup at 8,000 people. See the [Phase 5 plan](PHASE5_MPI_PLAN.md) and [measurement report](PHASE5_MPI_REPORT.md). The README chart was refreshed from a five-repeat four-mode 8,000-person run.

**Exit gate:** met. Histories match serial for every selected rank count, and the report includes rank loads, collective counts, rank-local and aggregate logical payload, communication time, and end-to-end time. It identifies the measurements as one-laptop MPI.

### Phase 6 — Optional bounded model improvement

After baseline and backend optimization, decide from the project schedule whether to add congestion-aware route reconsideration at intersections. Preserve road closures, exit service limits, and seeded tie-breaking. Port any model change to the serial reference first, then all backends before timing it.

**Status:** complete. The opt-in congestion policy keeps assigned exits fixed, refreshes open routes at intersections every five steps using smoothed prior-step road demand, and leaves static routing as the default. All four backends matched the congestion serial history at 400, 2,000, and 8,000 people; the static policy reproduced Phase 5 histories. The crowded 8,000-person serial result lowered maximum exit queue from 655 to 639 at the cost of about 0.41 seconds of route-search time and a small exposure increase. See the [Phase 6 plan](PHASE6_MODEL_PLAN.md) and [measurement report](PHASE6_MODEL_REPORT.md).

**Exit gate:** met. The model rule, route-change counters, cross-backend history checks, outcomes, performance costs, and limitations are documented. The route policy remains opt-in.

### Phase 7 — Visualization and explanation

Keep the animated map focused on the fictional district and pedestrian flow. Expand the benchmark chart to compare population sizes and worker counts using measured results. Show GPU transfer and MPI communication costs clearly; do not depict hardware activity that the program has not measured.

**Status:** complete. The animated map retains its district and pedestrian meaning. The validated static-routing dashboard covers 400, 2,000, and 8,000 people; OpenMP 1/2/4 threads; CUDA; and MPI 1/2/4 local ranks, with five repeats per configuration. All 105 parallel repetitions matched their paired serial histories. A separate chart reports measured CUDA kernel/transfer time and bytes plus MPI communication time. The [demo guide](DEMO_GUIDE.md) gives a short presentation order and commands; the [Phase 7 report](PHASE7_VISUALIZATION_REPORT.md) records results and limits. Outputs are derived from the ignored `results/phase7-static-sweep/` data.

**Exit gate:** the charts use only validated measurement data, reject an incomplete matrix, and explain the flood map, an evacuation run, and performance limits in a few minutes. Met.

### Phase 8 — Final benchmark and cross-platform check

Repeat the chosen matrix on Windows and Ubuntu on the same laptop. Record OS/Python version, GPU, thread/rank counts, population, seed, repeats, and medians. Explain timing differences between operating systems and between run-only and end-to-end timing.

**Status:** complete for Windows versus Ubuntu 26.04 LTS under WSL2. Both environments completed the same 21-configuration, five-repeat matrix on this laptop. Every parallel run matched its same-environment serial reference, all populations evacuated, and corresponding rows had equal evacuation step counts. The [cross-platform report](PHASE8_CROSS_PLATFORM_REPORT.md) records environment details, medians, time ratios, costs, and limitations; source summaries are in `docs/data/`. The Ubuntu measurements ran in WSL2, so their time ratios include WSL2 virtualization and do not represent a native dual-boot OS comparison.

**Exit gate:** documented commands recreate matching histories and a benchmark summary in Windows and the recorded Ubuntu environment. Met.

### Phase 9 — Course report and release

Prepare the report and presentation with model assumptions, serial/parallel architecture, correctness method, benchmark charts, bottleneck analysis, and limitations. Follow the [Phase 9 release plan](PHASE9_RELEASE_PLAN.md). Push final documentation and source changes to the GitHub repository.

**Status:** report source, DOCX/PDF, an 11-slide editable presentation and PDF, and a short demo guide are prepared from the committed Windows summary and prior phase reports. The deck passes its structural/layout check with three native editable charts and source notes on all slides. The Ubuntu cross-platform comparison files still need to be pushed before the final report can link to them and Phase 8 can close.

**Exit gate:** the Phase 8 Ubuntu bundle and Phase 9 deliverables are pushed, the repository is clean, the demo commands work, and every performance statement traces to saved benchmark summaries.

## Reporting rules

- Use speedup = serial median / parallel median with the same workload and timing boundary.
- For CPU threads or MPI ranks, report efficiency = speedup / workers as context.
- When the threaded implementation differs substantially from the serial algorithm (for example, Python versus Numba), report thread scaling relative to the one-thread version separately from serial/OpenMP speedup.
- Show simulation time and setup-inclusive end-to-end time separately.
- Include CUDA transfer and MPI communication costs.
- Do not promise that every backend is faster on one laptop. Explain where parallelism helps and where overhead dominates.
- Keep the model educational and synthetic; exposure scores are not safety advice.
