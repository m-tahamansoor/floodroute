# Phase 4 — CUDA single-GPU optimization plan

## Objective

Reduce avoidable CUDA allocation and transfer overhead in the current
pedestrian-by-pedestrian kernels while preserving the serial model's exact
step-by-step behavior. The target is the one RTX 3070 Ti Laptop GPU; no second
machine or multi-GPU assumption is part of this phase.

## Audit findings

The current CUDA backend already keeps read-only route tables on the GPU and
reports kernel time, transfer time, transfer bytes, and launch count. It still
does the following on every simulation step:

- allocates device arrays with `cuda.to_device` for proposal and movement
  inputs;
- allocates proposal and arrival outputs with `cuda.device_array`;
- copies the outputs back to fresh host arrays before the CPU arbitrates road
  capacity and services exit queues;
- computes and copies a proposed target node that the CPU arbitration path
  does not read. The accepted agent's target is computed on the CPU from
  `next_node` instead.

The CPU owns road-capacity arbitration, FIFO exit queues, and per-step history.
Moving those responsibilities onto the GPU is outside this phase because it
would change the synchronization design and enlarge the correctness risk.

## Scope and workload

- Use the local Windows laptop and its single NVIDIA GPU.
- Use `heavy_flood_crowded.json` with seed 7 and populations 400, 2,000, and
  8,000.
- Run five-repeat serial/CUDA comparisons at 400 and 8,000 people; include the
  2,000-person case in the correctness matrix.
- Use all existing GPU counters: kernel time, host-to-device and device-to-host
  time and bytes, and kernel launches. Add explicit persistent-buffer counts
  so allocation behavior is visible in result JSON.
- Keep instrumented profiles diagnostic. Use `scripts/benchmark.py` for
  uninstrumented timing and history hashes.
- Retain a final 400-person all-mode smoke check because simulation proposal
  integration is shared by CPU, CUDA, and MPI code paths.

## Implementation sequence

1. **Freeze the CUDA baseline.** Warm the kernels, run the benchmark at 400 and
   8,000 people with five repetitions, and run a one-repeat 2,000-person
   correctness case. Record launch, kernel, transfer, and full-run timing.
2. **Profile the call path.** Save a diagnostic Python profile and report host
   time alongside the backend's synchronized kernel and transfer counters.
   Confirm the repeated allocation sites from the implementation before
   choosing the smallest safe change.
3. **Reuse fixed-size buffers.** Allocate state input buffers, kernel output
   buffers, and the required host output arrays once for each simulation's
   population. Update the persistent device inputs with `copy_to_device` and
   copy outputs into reusable host arrays. Preserve synchronous visibility at
   the CPU arbitration boundary. Keep device buffers owned by the backend
   instance so they are released with that simulation.
4. **Remove the unused CUDA output.** Stop writing and returning `proposed_node`
   from the CUDA proposal kernel; retain the backend tuple interface with an
   unused placeholder if required by the shared caller. Road targets remain
   computed in the same CPU arbitration loop.
5. **Expose allocation evidence.** Report how many reusable device and host
   buffers were allocated per backend instance. The count should stay fixed as
   the simulation takes more steps.
6. **Validate before measuring.** Require exact serial-history agreement for
   the selected CUDA sizes and repeat counts. Smoke test normal, main-road
   flood, and heavy flood scenarios, and verify OpenMP/MPI paths still match
   after any shared simulation integration edit.
7. **Measure the final implementation.** Repeat the same five-run workloads
   with the same environment and report run-only and setup-plus-run medians,
   speedup, kernel/transfer totals, bytes, launches, and buffer counts.

## Correctness gate

- CUDA and serial use the same scenario, seed, population, and stopping rule.
- Every CUDA run's per-step history hash must match serial exactly.
- Evacuation completion, step count, queue/shortcut totals, and exposure
  summaries must remain equal.
- Use 400, 2,000, and 8,000 people for one-repeat correctness checks; use five
  repeats at 400 and 8,000 for final performance runs.
- Run a 400-person CUDA comparison on the other three scenarios.
- Run an OpenMP/MPI smoke comparison after changes to `simulation.py` or shared
  call signatures.

Any mismatch blocks performance claims and requires fixing or reverting the
change.

## Performance gate

- Compare serial and CUDA medians from the same benchmark invocation and input.
- Report simulation time separately from setup-plus-simulation time.
- Report GPU kernel time, both transfer times and byte counts, launch count, and
  persistent-buffer count. Do not treat kernel time alone as application
  speedup.
- Keep a change only if outputs match and the data shows a real large-workload
  benefit or a clear, measured reduction in avoidable allocation/transfer work.
- Show small-workload overhead honestly; a GPU slowdown is still a valid
  measurement.
- All measurements are from one local GPU, not a distributed or multi-GPU run.

## Deliverables and exit criteria

- A reproducible CUDA diagnostic command and ignored profile outputs.
- A report with baseline/final five-run medians, GPU transfer/kernel counters,
  memory-allocation evidence, correctness results, and limitations.
- Updated README and project plan after both correctness and measurement gates
  pass.

Phase 5 begins only after CUDA's result is either validated and documented or
the candidate is rejected with a measured explanation.
