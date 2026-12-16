# Phase 5 — Local MPI communication optimization plan

## Objective and boundary

Reduce avoidable MPI communication and Python/NumPy work for multiple MPI
processes on this one laptop. MPI ranks remain ordinary user-space processes
using the installed project environment. This phase changes only files inside
the FloodStride project; it does not alter hardware, firmware, Windows, GPU
drivers, or machine configuration. No second computer is assumed.

## Audit findings

The baseline MPI backend assigned each rank a contiguous slice of pedestrians,
but allocated zero-filled arrays with the full population length on every
rank. It then performed three full-array `Allreduce` calls for proposals and
six more for movement state and arrivals on every simulated step. Each rank
only computed its own slice; the zeros from other ranks were not useful work.

The shared Python code applies the seeded proposal priority, road capacities,
exit ordering, and history identically on all ranks. Those deterministic rules
remain unchanged.

## Candidate design

1. Calculate each rank's existing contiguous `[start, end)` ownership range,
   including unequal counts when the population is not divisible by the rank
   count.
2. Use NumPy boolean masks and indexed array operations over each owned slice
   for proposal and movement calculations. Keep the same `edge + 1` and
   `node + 1` sentinel encodings and the same arithmetic order for each agent.
3. Store proposal results only for the rank-owned slice. Pack edge request,
   target-node request, and gate-arrival flag into one contiguous `int32`
   record per owned agent.
4. Gather these records with one `Allgatherv`. MPI rank order matches the
   contiguous agent-range order, so the resulting array is in original agent
   index order before shared priority arbitration runs.
5. Pack movement state fields (node, encoded edge, encoded target, progress,
   and arrival flag) into one `int32` record per owned agent. Gather the packed
   movement records and the `float64` exposure vector with two `Allgatherv`
   calls. Write the reconstructed arrays into the same simulation state as
   before.
6. Keep `rank_agent_counts`, collective count, communication time, and logical
   payload metrics. Define `logical_collective_bytes` as this rank's sent slice
   bytes and add an aggregate sent-payload counter that is identical on every
   rank. Avoid an extra collective just to report those metrics.

The final communication count is three collectives per step instead of nine:
one packed proposal gather, one packed integer movement-state gather, and one
exposure gather. Keep the shared deterministic arbitration and route rules
unchanged.

## Workloads and baseline

- Use `heavy_flood_crowded.json`, seed 7, and populations 400, 2,000, and
  8,000.
- Compare local MPI ranks 1, 2, and 4; all ranks share this laptop.
- Before editing the MPI backend, save one diagnostic profile per population
  and rank count, then collect five-run serial/MPI baselines at 400 and 8,000.
- Keep 2,000 in the correctness matrix; it does not require a repeated
  performance batch.
- Use the benchmark's per-step history hashes as the correctness reference.
- Keep generated profiles, logs, and samples under ignored `results/` folders.

## Correctness gate

- Test 400, 2,000, and 8,000 people at 1, 2, and 4 ranks. Every MPI history,
  completion count, step count, exposure, queue, and shortcut result must match
  serial.
- Repeat the 400- and 8,000-person benchmark five times for each rank count;
  every repetition must match serial.
- Test an uneven population (401 people over 4 ranks) to exercise unequal
  `Allgatherv` counts and displacements.
- Test fewer agents than ranks (2 people over 4 ranks) to exercise empty rank
  slices and zero-count collectives.
- Run a four-mode 400-person smoke check so serial, OpenMP, CUDA, and MPI still
  agree after simulation integration changes.
- Run a final five-repeat, four-mode 8,000-person check to refresh the README
  comparison chart with one consistent workload.
- Confirm final rank counts sum to the population and are stable on every step.

Any mismatch blocks the performance comparison and requires a fix or revert.

## Performance and communication gate

- Use uninstrumented five-repeat benchmark results for speedup claims.
- Report simulation-only and end-to-end medians separately.
- Report ranks, per-rank agent counts, collective calls, rank-local logical
  payload, aggregate logical payload, communication seconds, and end-to-end
  time. Keep one-laptop MPI explicitly distinct from a cluster.
- Profile times are diagnostic only and may not be used as benchmark timings.
- Keep the optimization only if it preserves serial histories and gives a
  repeatable large-workload improvement or a clear reduction in the measured
  communication path. Report any MPI slowdown honestly.

## Deliverables and exit criteria

- A repeatable MPI diagnostic profiler for per-rank Python and communication
  costs.
- A report with baseline/final five-run medians, rank loads, payload/call
  counts, exact-history evidence, and limitations.
- Updated README, project plan, and benchmark chart only after correctness and
  performance gates pass.

## Completion status

**Complete.** The MPI-owned proposal and movement calculations now use NumPy
array operations instead of per-agent Python loops. The 400-, 2,000-, and
8,000-person histories matched serial at 1, 2, and 4 ranks; uneven ownership,
empty rank slices, five-repeat 400/8,000-person runs, and four-mode integration
checks passed. At 8,000 people, the MPI simulation median improved by about
3.0–3.7× over serial across 1, 2, and 4 local ranks. Small workloads remain
overhead-bound. The [Phase 5 report](PHASE5_MPI_REPORT.md) contains the raw
medians, communication evidence, and limitations. The benchmark chart now
uses a five-repeat, four-mode 8,000-person run.

Phase 6 begins after the local MPI change is validated and documented, or the
candidate is rejected with a measurement-based explanation.
