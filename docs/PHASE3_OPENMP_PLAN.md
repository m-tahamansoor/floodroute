# Phase 3 — OpenMP CPU optimization plan

## Objective

Improve CPU-thread execution for the existing evacuation model while retaining
exact serial behavior. Phase 2 identified serial proposal collection as the
main 8,000-person run-time cost. Phase 3 first measures the corresponding
OpenMP path, because the Numba kernel and the Python code around it can have a
different cost balance.

## Scope

- Use the existing laptop only: its CPU and Numba's OpenMP threading layer.
- Retain the current road, flood, exit, queue, seed, and stopping rules.
- Profile `heavy_flood_crowded.json` at 400, 2,000, and 8,000 pedestrians.
- Compare OpenMP worker counts 1, 2, and 4; compare each run with the serial
  engine using the same scenario, seed, population, and stop rule.
- Investigate proposal grouping first. Review movement timing as a secondary
  candidate, but change only one measured hot path at a time.
- Leave CUDA and MPI kernels/communication, route assignment, and the serial
  reference unchanged. The Python proposal-grouping helper is shared by all
  parallel modes, so include a CUDA and local-MPI correctness smoke check after
  changing it.

## Baseline and measurement method

1. Warm the Numba kernels before collecting measurements. Keep compilation and
   setup visible as their own measurements, but do not mistake JIT startup for
   simulation work.
2. Profile Python call costs for the OpenMP simulation and measure the proposal
   kernel call and the surrounding proposal grouping separately. Record the
   movement kernel and its Python wrapper separately where the instrumentation
   can do so without changing simulation behavior.
3. Profile representative workload sizes with each thread count. Treat
   cProfile and per-stage timers as diagnostic tools; do not use their elapsed
   times to claim speedup.
4. Use `scripts/benchmark.py` for uninstrumented performance numbers. Warm
   kernels, compare serial and OpenMP with matching inputs, repeat runs, and
   retain per-run summaries and history hashes.
5. Keep generated profiles and benchmark data under ignored `results/` paths.

## Candidate change

The current OpenMP path computes each pedestrian's next road independently,
then walks the seeded priority order in Python to build one list per road. A
candidate implementation will stable-group eligible agent IDs by requested
road using NumPy arrays. Stability is required: for every road, candidates must
remain in the exact order they appeared in the seeded priority permutation.
The capacity-arbitration step will continue to accept only the first
`capacity_per_step` contenders for that road. Gate arrivals remain subject to
the existing queue ordering. The serial proposal implementation stays intact
as the reference.

This is an experiment, not an assumed improvement. Stable sorting can cost more
than Python grouping for small populations. Retain the change only if the
correctness gate passes and repeated uninstrumented runs show a useful result
for the larger workload without an unacceptable end-to-end regression at the
project's demonstration scale. Otherwise, revert the candidate and document
the measured reason.

## Correctness gate

For each population (400, 2,000, 8,000) and OpenMP thread count (1, 2, 4):

- Run the serial and OpenMP engines with the same scenario and seed.
- Require every OpenMP run to produce the same per-step history SHA-256 as
  serial and the same evacuation completion, step count, and summary values.
- Since the regrouping helper is shared, require CUDA and two-rank local MPI
  histories to match serial at 400 and 8,000 people.
- Repeat the small smoke case after any change to catch ordering differences.
- Do not edit CUDA kernels or MPI communication code; confirm their shared-path
  output histories are unchanged.

Any mismatch blocks the performance comparison and requires fixing or
reverting the candidate.

## Performance gate

- Use at least five uninstrumented repetitions per selected configuration.
- Compare simulation-only and setup-plus-simulation medians separately.
- Report speedup as serial median divided by OpenMP median for identical input.
- Report serial/OpenMP speedup for the project comparison. Calculate CPU
  thread-scaling efficiency from the one-thread OpenMP time divided by the
  N-thread OpenMP time and then by N; keep this separate from serial/OpenMP
  speedup because those modes use different execution paths.
- Keep a change only when its result is repeatable and useful at a representative
  population. Report any small-case slowdown and JIT/setup cost plainly.
- Do not claim multi-machine scaling: all threads run on the one laptop.

## Deliverables and exit criteria

- A reproducible OpenMP profiling command and ignored profile artifacts.
- A short report with the measured baseline hotspot, algorithm decision, and
  before/after medians.
- Correctness evidence for the full selected population/thread matrix.
- Updated README and project plan, with Phase 3 marked complete only after both
  gates pass.

Phase 4 begins after the OpenMP change is either validated and documented or
rejected with a clear measurement-based explanation.
