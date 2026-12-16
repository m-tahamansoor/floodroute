"""Serial and OpenMP engines for FloodStride's road-network model."""

from __future__ import annotations

from collections import deque
import heapq
from time import perf_counter
from typing import Any

import numpy as np

from .roadmap import RoadMap


CONGESTION_PRESSURE_MEMORY = 0.7
CONGESTION_EDGE_PENALTY = 8.0
CONGESTION_ROUTE_REFRESH_STEPS = 5


class EvacuationSimulation:
    """Move pedestrians over roads with link throughput and exit queues.

    A pedestrian follows a shortest safe route to an assigned small exit.
    Roads impose an entry limit per time step; flooded roads take longer, and
    each exit serves only its configured number of people per step. The serial
    engine defines the reference semantics for later parallel implementations.
    """

    def __init__(
        self,
        road_map: RoadMap,
        population: int | None = None,
        seed: int | None = None,
        max_steps: int = 1000,
        mode: str = "serial",
        threads: int | None = None,
        mpi_comm: Any | None = None,
        routing_policy: str = "static",
    ) -> None:
        if mode not in {"serial", "openmp", "cuda", "mpi"}:
            raise ValueError("Available modes are serial, openmp, cuda, and mpi.")
        if routing_policy not in {"static", "congestion"}:
            raise ValueError("Routing policy must be 'static' or 'congestion'.")
        self.road_map = road_map
        self.population = int(population if population is not None else road_map.population)
        self.seed = int(seed if seed is not None else road_map.seed)
        self.max_steps = int(max_steps)
        self.mode = mode
        self.routing_policy = routing_policy
        if self.population < 1:
            raise ValueError("Population must be at least one.")
        if self.max_steps < 1:
            raise ValueError("Maximum steps must be at least one.")

        self.rng = np.random.default_rng(self.seed)
        self.distance, self.next_edge, self.next_node = self._build_routes()
        self.static_next_edge = self.next_edge.copy()
        self.edge_base_cost = np.asarray(
            [
                float(edge.travel_steps)
                + 3.0 / edge.capacity_per_step
                + 2.0 * edge.exposure_per_step
                for edge in road_map.roads
            ],
            dtype=np.float64,
        )
        self.congestion_pressure = np.zeros(len(road_map.roads), dtype=np.float64)
        self.congestion_pressure_sum = 0.0
        self.peak_congestion_pressure = 0.0
        self.congestion_pressure_samples = 0
        self.routing_update_seconds = 0.0
        self.routing_update_count = 0
        self.congestion_rerouted_entries = 0
        self._initialize_pedestrians()
        self.exit_queues: list[deque[int]] = [deque() for _ in road_map.exits]
        self.queued = np.zeros(self.population, dtype=np.bool_)
        self.frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.shortcut_entries = 0
        self.shortcut_usage = {
            road.name: 0 for road in road_map.roads if road.shortcut
        }
        self.max_exit_queue = 0
        self.max_exit_queue_by_exit = np.zeros(len(road_map.exits), dtype=np.int32)
        self.exit_served = np.zeros(len(road_map.exits), dtype=np.int32)
        self.thread_count = 1
        self._parallel_backend = None
        self.gate_nodes = np.asarray([gate.node for gate in road_map.exits], dtype=np.int32)
        self.edge_travel_steps = np.asarray(
            [edge.travel_steps for edge in road_map.roads], dtype=np.int32
        )
        self.edge_exposure = np.asarray(
            [edge.exposure_per_step for edge in road_map.roads], dtype=np.float64
        )

        if self.mode == "openmp":
            from .backends import openmp

            self._parallel_backend = openmp
            self.thread_count = openmp.configure_threads(threads)
            # Compile before run timing so JIT startup is not confused with compute time.
            openmp.warmup()
        elif self.mode == "cuda":
            from .backends.cuda import CudaBackend

            self._parallel_backend = CudaBackend(
                self.next_edge,
                self.next_node,
                self.gate_nodes,
                self.edge_travel_steps,
                self.edge_exposure,
                self.population,
            )
            self._parallel_backend.warmup()
        elif self.mode == "mpi":
            from mpi4py import MPI
            from .backends.mpi import MPIBackend

            communicator = MPI.COMM_WORLD if mpi_comm is None else mpi_comm
            self._parallel_backend = MPIBackend(communicator)

    def _build_routes(
        self, edge_costs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build one shortest route tree per exit for the supplied edge costs."""
        map_data = self.road_map
        gate_count = len(map_data.exits)
        node_count = map_data.node_count
        distance = np.full((gate_count, node_count), np.inf, dtype=np.float64)
        next_edge = np.full((gate_count, node_count), -1, dtype=np.int32)
        next_node = np.full((gate_count, node_count), -1, dtype=np.int32)

        for gate_index, gate in enumerate(map_data.exits):
            distance[gate_index, gate.node] = 0.0
            queue: list[tuple[float, int]] = [(0.0, gate.node)]
            while queue:
                cost_so_far, node = heapq.heappop(queue)
                if cost_so_far != distance[gate_index, node]:
                    continue
                for edge_index in map_data.adjacency[node]:
                    edge = map_data.roads[edge_index]
                    neighbor = edge.end if edge.start == node else edge.start
                    edge_cost = (
                        float(edge_costs[edge_index])
                        if edge_costs is not None
                        else float(edge.travel_steps)
                        + 3.0 / edge.capacity_per_step
                        + 2.0 * edge.exposure_per_step
                    )
                    candidate = cost_so_far + edge_cost
                    if candidate < distance[gate_index, neighbor]:
                        distance[gate_index, neighbor] = candidate
                        next_edge[gate_index, neighbor] = edge_index
                        next_node[gate_index, neighbor] = node
                        heapq.heappush(queue, (candidate, neighbor))

        if not np.isfinite(distance).any(axis=0).all():
            unreachable = np.flatnonzero(~np.isfinite(distance).any(axis=0))
            raise ValueError(
                "Some intersections have no open route to any exit: "
                + ", ".join(map(str, unreachable.tolist()))
            )
        return distance, next_edge, next_node

    def _refresh_congestion_routes(self, step: int) -> None:
        """Rebuild routes from smoothed road demand for the next step."""
        if (
            self.routing_policy != "congestion"
            or (step - 1) % CONGESTION_ROUTE_REFRESH_STEPS != 0
            or not np.any(self.congestion_pressure)
        ):
            return
        started = perf_counter()
        dynamic_costs = (
            self.edge_base_cost
            + CONGESTION_EDGE_PENALTY * self.congestion_pressure
        )
        _, self.next_edge, self.next_node = self._build_routes(dynamic_costs)
        self.routing_update_seconds += perf_counter() - started
        self.routing_update_count += 1
        if self.mode == "cuda":
            self._parallel_backend.update_routes(self.next_edge)

    def _update_congestion_pressure(
        self, proposals: dict[int, list[int] | np.ndarray]
    ) -> None:
        """Smooth this step's road demand into pressure for the next step."""
        utilization = np.zeros(len(self.road_map.roads), dtype=np.float64)
        for edge_index, contenders in proposals.items():
            capacity = self.road_map.roads[edge_index].capacity_per_step
            utilization[edge_index] = min(len(contenders) / capacity, 1.0)
        self.congestion_pressure *= CONGESTION_PRESSURE_MEMORY
        self.congestion_pressure += (1.0 - CONGESTION_PRESSURE_MEMORY) * utilization
        mean_pressure = float(self.congestion_pressure.mean())
        self.congestion_pressure_sum += mean_pressure
        self.peak_congestion_pressure = max(
            self.peak_congestion_pressure,
            float(self.congestion_pressure.max(initial=0.0)),
        )
        self.congestion_pressure_samples += 1

    def _initialize_pedestrians(self) -> None:
        """Choose starting intersections and balance demand across small exits."""
        map_data = self.road_map
        exit_nodes = {gate.node for gate in map_data.exits}
        west_nodes = [
            node
            for node in range(map_data.node_count)
            if map_data.xy(node)[0] < map_data.west_columns and node not in exit_nodes
        ]
        other_nodes = [
            node
            for node in range(map_data.node_count)
            if map_data.xy(node)[0] >= map_data.west_columns and node not in exit_nodes
        ]
        if not west_nodes or not other_nodes:
            raise ValueError("The scenario needs flooded-side and safe-side start areas.")

        choose_west = self.rng.random(self.population) < map_data.west_start_fraction
        self.nodes = np.empty(self.population, dtype=np.int32)
        for agent in range(self.population):
            pool = west_nodes if choose_west[agent] else other_nodes
            self.nodes[agent] = int(self.rng.choice(pool))

        self.assigned_exit = np.full(self.population, -1, dtype=np.int32)
        exit_load = np.zeros(len(map_data.exits), dtype=np.int32)
        assignment_order = self.rng.permutation(self.population)
        for agent in assignment_order:
            node = int(self.nodes[agent])
            costs = []
            for gate_index, gate in enumerate(map_data.exits):
                route_cost = float(self.distance[gate_index, node])
                queue_cost = exit_load[gate_index] / gate.service_capacity
                costs.append(route_cost + 2.0 * queue_cost)
            chosen_gate = int(np.argmin(costs))
            self.assigned_exit[agent] = chosen_gate
            exit_load[chosen_gate] += 1

        self.active = np.ones(self.population, dtype=np.bool_)
        self.current_edge = np.full(self.population, -1, dtype=np.int32)
        self.target_node = np.full(self.population, -1, dtype=np.int32)
        self.progress_steps = np.zeros(self.population, dtype=np.int32)
        self.exposure = np.zeros(self.population, dtype=np.float64)
        self.evacuated_at = np.full(self.population, -1, dtype=np.int32)

    def _serial_proposals(
        self, order: np.ndarray
    ) -> tuple[dict[int, list[int]], list[tuple[int, int]]]:
        """Collect pedestrian requests in the reference priority order."""
        proposals: dict[int, list[int]] = {}
        gate_arrivals: list[tuple[int, int]] = []
        for raw_agent in order:
            agent = int(raw_agent)
            if self.current_edge[agent] >= 0 or self.queued[agent]:
                continue
            gate_index = int(self.assigned_exit[agent])
            node = int(self.nodes[agent])
            if node == self.road_map.exits[gate_index].node:
                gate_arrivals.append((gate_index, agent))
                continue
            edge_index = int(self.next_edge[gate_index, node])
            if edge_index < 0:
                raise RuntimeError(f"Agent {agent} has no route from intersection {node}.")
            proposals.setdefault(edge_index, []).append(agent)
        return proposals, gate_arrivals

    def _parallel_proposals(
        self, order: np.ndarray
    ) -> tuple[dict[int, np.ndarray], list[tuple[int, int]]]:
        """Calculate requests in threads and group them stably by road."""
        edge_ids, _, wants_gate = self._parallel_backend.compute_proposals(
            self.active,
            self.queued,
            self.current_edge,
            self.nodes,
            self.assigned_exit,
            self.next_edge,
            self.next_node,
            self.gate_nodes,
        )

        # `order` is the seeded priority sequence for this step. Stable sorting
        # groups requests by road without changing the priority within a road,
        # which is the order capacity arbitration uses for its winners.
        ordered_edges = edge_ids[order]
        has_road_request = ordered_edges >= 0
        ordered_agents = order[has_road_request]
        ordered_edges = ordered_edges[has_road_request]
        proposals: dict[int, np.ndarray] = {}
        if ordered_agents.size:
            stable_group_order = np.argsort(ordered_edges, kind="stable")
            grouped_agents = ordered_agents[stable_group_order]
            grouped_edges = ordered_edges[stable_group_order]
            group_starts = np.flatnonzero(
                np.concatenate(
                    (np.asarray([True]), grouped_edges[1:] != grouped_edges[:-1])
                )
            )
            group_ends = np.concatenate((group_starts[1:], [grouped_agents.size]))
            for start, end in zip(group_starts, group_ends):
                first = int(start)
                proposals[int(grouped_edges[first])] = grouped_agents[first : int(end)]

        gate_agents = order[wants_gate[order]]
        gate_arrivals = [
            (int(self.assigned_exit[agent]), int(agent)) for agent in gate_agents
        ]
        return proposals, gate_arrivals

    def _advance_serial(self) -> list[tuple[int, int]]:
        """Advance people on roads and report those who reach their exit."""
        arrivals: list[tuple[int, int]] = []
        in_transit = np.flatnonzero(self.active & (self.current_edge >= 0))
        for raw_agent in in_transit:
            agent = int(raw_agent)
            edge = self.road_map.roads[int(self.current_edge[agent])]
            self.progress_steps[agent] += 1
            self.exposure[agent] += edge.exposure_per_step
            if self.progress_steps[agent] >= edge.travel_steps:
                self.nodes[agent] = self.target_node[agent]
                self.current_edge[agent] = -1
                self.target_node[agent] = -1
                self.progress_steps[agent] = 0
                gate_index = int(self.assigned_exit[agent])
                if self.nodes[agent] == self.road_map.exits[gate_index].node:
                    arrivals.append((gate_index, agent))
        return arrivals

    def _advance_parallel(self) -> list[tuple[int, int]]:
        """Advance road travel in OpenMP threads and collect completed arrivals."""
        arrivals = self._parallel_backend.advance_pedestrians(
            self.active,
            self.nodes,
            self.assigned_exit,
            self.current_edge,
            self.target_node,
            self.progress_steps,
            self.exposure,
            self.edge_travel_steps,
            self.edge_exposure,
            self.gate_nodes,
        )
        return [
            (int(self.assigned_exit[agent]), int(agent))
            for agent in np.flatnonzero(arrivals)
        ]

    def run(
        self,
        capture_frames: bool = False,
        progress_callback: Any | None = None,
    ) -> list[dict[str, Any]]:
        """Run one evacuation and return a compact record for every time step."""
        history: list[dict[str, Any]] = []
        if capture_frames:
            self.frames = [self._positions()]
        else:
            self.frames = []

        for step in range(1, self.max_steps + 1):
            if not self.active.any():
                break

            # Pressure from the previous step affects choices made now.
            self._refresh_congestion_routes(step)

            # Every mode uses the same seeded priority for capacity conflicts.
            order = self.rng.permutation(np.flatnonzero(self.active))
            if self.mode in {"openmp", "cuda", "mpi"}:
                proposals, arrivals = self._parallel_proposals(order)
            else:
                proposals, arrivals = self._serial_proposals(order)

            # The first contenders in the shared priority order enter each link.
            for edge_index, contenders in proposals.items():
                edge = self.road_map.roads[edge_index]
                for agent in contenders[: edge.capacity_per_step]:
                    gate_index = int(self.assigned_exit[agent])
                    node = int(self.nodes[agent])
                    if (
                        self.routing_policy == "congestion"
                        and edge_index != self.static_next_edge[gate_index, node]
                    ):
                        self.congestion_rerouted_entries += 1
                    target = int(self.next_node[gate_index, node])
                    self.current_edge[agent] = edge_index
                    self.target_node[agent] = target
                    self.progress_steps[agent] = 0
                    if edge.shortcut:
                        self.shortcut_entries += 1
                        self.shortcut_usage[edge.name] += 1

            if self.routing_policy == "congestion":
                self._update_congestion_pressure(proposals)

            if self.mode in {"openmp", "cuda", "mpi"}:
                arrivals.extend(self._advance_parallel())
            else:
                arrivals.extend(self._advance_serial())

            # Keep gate queues FIFO and use agent ID as a deterministic tie-break.
            arrivals.sort(key=lambda item: (item[0], item[1]))
            for gate_index, agent in arrivals:
                if not self.queued[agent] and self.active[agent]:
                    self.exit_queues[gate_index].append(agent)
                    self.queued[agent] = True

            evacuated_this_step = 0
            for gate_index, gate in enumerate(self.road_map.exits):
                for _ in range(gate.service_capacity):
                    if not self.exit_queues[gate_index]:
                        break
                    agent = self.exit_queues[gate_index].popleft()
                    self.active[agent] = False
                    self.queued[agent] = False
                    self.evacuated_at[agent] = step
                    self.exit_served[gate_index] += 1
                    evacuated_this_step += 1

            queue_sizes = np.asarray([len(queue) for queue in self.exit_queues], dtype=np.int32)
            total_queued = int(queue_sizes.sum())
            self.max_exit_queue = max(self.max_exit_queue, int(queue_sizes.max(initial=0)))
            self.max_exit_queue_by_exit = np.maximum(self.max_exit_queue_by_exit, queue_sizes)
            on_roads = int(np.count_nonzero(self.active & (self.current_edge >= 0)))
            waiting = int(self.active.sum()) - on_roads - total_queued
            row = {
                "step": step,
                "active": int(self.active.sum()),
                "evacuated_this_step": evacuated_this_step,
                "total_evacuated": self.population - int(self.active.sum()),
                "on_roads": on_roads,
                "waiting_at_intersections": waiting,
                "in_exit_queues": total_queued,
                "max_exit_queue": int(queue_sizes.max(initial=0)),
                "shortcut_entries": self.shortcut_entries,
                "mean_exposure": round(float(self.exposure.sum()) / self.population, 4),
            }
            history.append(row)

            if capture_frames:
                self.frames.append(self._positions())
            if progress_callback is not None:
                progress_callback(row)
            if not self.active.any():
                break

        return history

    def _positions(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return drawable locations, active state, and exit-queue state."""
        positions = self.road_map.coordinates[self.nodes].copy()
        for raw_agent in np.flatnonzero(self.active & (self.current_edge >= 0)):
            agent = int(raw_agent)
            edge = self.road_map.roads[int(self.current_edge[agent])]
            start = edge.start if self.nodes[agent] == edge.start else edge.end
            end = self.target_node[agent]
            start_xy = self.road_map.coordinates[start]
            end_xy = self.road_map.coordinates[end]
            fraction = min(1.0, self.progress_steps[agent] / edge.travel_steps)
            positions[agent] = start_xy + fraction * (end_xy - start_xy)
        return positions, self.active.copy(), self.queued.copy()

    def summary(self, history: list[dict[str, Any]], wall_seconds: float) -> dict[str, Any]:
        """Create results suitable for CSV/JSON reports and backend comparison."""
        evacuated = int(np.count_nonzero(self.evacuated_at >= 0))
        steps = int(history[-1]["step"]) if history else 0
        summary = {
            "project": "FloodStride",
            "scenario": self.road_map.name,
            "mode": self.mode,
            "seed": self.seed,
            "population": self.population,
            "evacuated": evacuated,
            "remaining": self.population - evacuated,
            "evacuation_percent": round(100.0 * evacuated / self.population, 2),
            "steps": steps,
            "simulated_seconds": round(steps * self.road_map.step_seconds, 2),
            "wall_clock_seconds": round(float(wall_seconds), 6),
            "max_exit_queue": self.max_exit_queue,
            "shortcut_entries": self.shortcut_entries,
            "shortcut_usage": dict(self.shortcut_usage),
            "exit_served_counts": {
                gate.name: int(self.exit_served[index])
                for index, gate in enumerate(self.road_map.exits)
            },
            "max_queue_by_exit": {
                gate.name: int(self.max_exit_queue_by_exit[index])
                for index, gate in enumerate(self.road_map.exits)
            },
            "mean_exposure": round(float(self.exposure.sum()) / self.population, 4),
            "routing_policy": self.routing_policy,
            "congestion_rerouted_entries": self.congestion_rerouted_entries,
            "mean_congestion_pressure": round(
                self.congestion_pressure_sum / self.congestion_pressure_samples
                if self.congestion_pressure_samples
                else 0.0,
                6,
            ),
            "max_congestion_pressure": round(self.peak_congestion_pressure, 6),
            "routing_update_seconds": round(self.routing_update_seconds, 6),
            "routing_update_count": self.routing_update_count,
            "complete": evacuated == self.population,
        }
        if self.mode == "openmp":
            summary["threads"] = self.thread_count
        elif self.mode == "cuda":
            summary["gpu"] = dict(self._parallel_backend.stats)
        elif self.mode == "mpi":
            summary["mpi"] = dict(self._parallel_backend.stats)
        return summary
