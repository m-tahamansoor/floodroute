# Phase 6 — Congestion-aware route choice plan

## Goal and project boundary

Add one bounded behavior to the existing fictional evacuation model: people
waiting at an intersection may choose another open path to their already
assigned exit when recent demand shows that a road is busy. People already
traveling on a road keep their current trip. Exit assignment, road capacity,
exit service capacity, seeded conflict priorities, and flood exposure rules
remain in place.

The static routing policy remains the default so previous runs and the
benchmark baseline can be recreated. Congestion-aware routing is opt-in with
`--routing-policy congestion`. All edits and output stay in the FloodStride
project; this phase does not change laptop hardware, firmware, drivers, or
operating-system settings and uses no other machine.

## Current behavior and constraints

- At setup, Dijkstra's algorithm builds one least-cost route tree per exit.
- The static edge cost is `travel_steps + 3 / capacity_per_step + 2 * exposure`.
- Every pedestrian is assigned an exit once during initialization.
- At each time step, pedestrians at intersections request the next edge from
  that static route tree. Road capacity accepts a deterministic prefix of each
  road's contenders; unaccepted people wait at their current intersection.
- OpenMP, CUDA, and MPI calculate proposals through separate backends. The
  shared serial simulation still owns route conflict resolution, queues, and
  history output.

The added policy must provide the same route table to all four backends on a
given step. It must not change CUDA or MPI route data midway through a step.

## Model rule

1. Keep the static distance table and a static next-edge table alongside the
   current route tables. Preserve each pedestrian's originally assigned exit.
2. Track one congestion-pressure value per road, initially zero. After each
   step's proposals are collected, calculate each road's demand utilization:
   `min(proposal_count / capacity_per_step, 1.0)`. Roads with no proposals have
   a utilization of zero.
3. Smooth the signal for the *next* time step:
   `pressure = 0.7 * previous_pressure + 0.3 * utilization`.
4. Rebuild the route tree for each exit every 5 simulation steps, using the
   demand pressure accumulated since the previous refresh. This hold interval
   avoids doing graph searches every step. The first effective refresh occurs
   before step 6. The dynamic edge cost is:
   `static_edge_cost + 8.0 * pressure[edge]`.
5. Only agents at intersections use the refreshed table. Agents already on a
   road finish that road before making another route choice. Agents keep the
   same assigned exit.
6. Resolve equal-cost routes deterministically using the existing stable
   adjacency order and Dijkstra queue tie-break. Do not draw additional random
   values.

The smoothing coefficient and penalty begin as stated above. They are model
parameters, not performance knobs. The evaluation will check that the
congestion policy produces route changes on a crowded workload and will
compare completion steps, queue length, shortcut use, exposure, and route
update cost against the static policy. If those initial values cause route
chatter, longer evacuations without queue relief, or no route changes, revise
them before finalizing the phase and record the evidence.

## Implementation plan

1. Add a `static` / `congestion` policy option to the CLI, simulation
   constructor, repeated benchmark runner, and scaling sweep. Default to
   `static`.
2. Factor route construction so it accepts optional edge costs. Keep the
   original static distance table for initial exit assignment and a copy of
   the static next-edge table for reroute comparisons.
3. Add a shared per-step pressure update and a five-step route refresh cadence
   to the simulation loop. Record route-refresh wall time and refresh count
   separately from total simulation time.
4. Count admitted entries whose selected edge differs from that agent's
   original static next edge. Report that as `congestion_rerouted_entries`;
   also report mean/max pressure and route-update seconds.
5. Add a small CUDA `update_routes` method that copies the refreshed edge-choice
   table into its existing persistent device buffer and accounts for bytes and
   time in existing CUDA transfer statistics. OpenMP and MPI already receive
   route arrays at proposal time.
6. Keep queue arbitration, admissions, movement, and animation structure
   unchanged. Surface the selected policy, reroute count, pressure, refresh
   count, and route-search time in summaries and benchmark CSVs.
7. Document the rule, results, and reproduction commands in a Phase 6 report,
   then update the project plan and README.

## Validation gates

### Backward-compatibility gate

- Run the default static policy at 400, 2,000, and 8,000 people.
- Compare its per-step history SHA-256 against the saved Phase 5 histories for
  the same scenario, seed, and mode. Include serial, OpenMP, CUDA, and MPI.
- Confirm summary values and static route behavior remain unchanged.

### Congestion correctness gate

- Use `heavy_flood_crowded.json`, seed 7, populations 400, 2,000, and 8,000.
- Run serial, OpenMP (4 threads), CUDA, and MPI (2 local ranks) with the
  congestion policy. Require every parallel history to match the congestion
  serial history exactly.
- Test MPI ownership edge cases at 401 people / 4 ranks and 2 people / 4
  ranks under congestion routing.
- Check completion, assigned-exit validity, open-road-only routes, rank loads,
  route-change counts, pressure bounds, and finite route costs.
- Check `normal.json`, `main_road_flood.json`, and `heavy_flood.json` in serial
  to exercise lower-congestion and closure cases.

Any mode mismatch, closed-edge route, invalid exit assignment, or invalid
pressure blocks the phase.

### Model and performance gate

- Compare static and congestion policies with the same backend, scenario,
  seed, population, and repeat count.
- Use five serial repeats at 400 and 8,000 people for both policies; compare
  evacuation steps, end-to-end time, maximum queue, exposure, shortcut use,
  rerouted entries, and route-update seconds.
- Use five repeats for 8,000-person congestion MPI at 1, 2, and 4 ranks to
  ensure the feature remains compatible with Phase 5 scaling.
- Run a four-mode 400-person congestion smoke check and a five-repeat
  four-mode 8,000-person congestion check before refreshing the README chart.
- Report route-update cost separately and include it in simulation time. Do
  not claim the congestion policy improves evacuation unless the measured
  output supports that claim.

### Completion deliverables

- The opt-in route policy, deterministic shared model logic, and CUDA route
  table update support.
- A repeatable benchmark policy selector and route diagnostics in summaries.
- A report with exact-history checks, route-change evidence, model outcomes,
  and timing costs.
- Updated plan and README, with no external-machine dependency.

## Completion status

**Complete.** The static policy remains the default and reproduced the Phase 5
history hashes at 400 and 8,000 people in all four modes. Congestion routing
matched its serial reference in all four modes at 400, 2,000, and 8,000
people. It passed uneven and empty MPI slices and all three additional
scenarios. Five-repeat evidence showed meaningful route changes and a modest
peak-queue decrease at 8,000 people, with added route-search time and slightly
higher exposure. Those tradeoffs are recorded in the [Phase 6 report](PHASE6_MODEL_REPORT.md).
