"""MPI-distributed per-pedestrian calculations for FloodStride."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from mpi4py import MPI


class MPIBackend:
    """Split pedestrians into rank-owned chunks and combine each timestep.

    Every process keeps a synchronized copy of the small simulation state. Each
    rank computes proposals and movement for its own pedestrians; collective
    gathers synchronize those updates so every rank applies identical road and
    exit capacity decisions. This keeps conflict resolution deterministic while
    demonstrating real multi-process work and communication.
    """

    def __init__(self, comm: MPI.Comm) -> None:
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.stats = {
            "ranks": self.size,
            "rank": self.rank,
            "rank_agent_counts": [],
            "collective_calls": 0,
            "logical_collective_bytes": 0,
            "aggregate_collective_bytes": 0,
            "communication_seconds": 0.0,
        }
        self._agent_count = 0
        self._agent_counts: list[int] = []

    def _bounds(self, agent_count: int) -> tuple[int, int]:
        self._agent_count = agent_count
        self._agent_counts = [
            (rank + 1) * agent_count // self.size - rank * agent_count // self.size
            for rank in range(self.size)
        ]
        self.stats["rank_agent_counts"] = self._agent_counts.copy()
        start = self.rank * agent_count // self.size
        end = (self.rank + 1) * agent_count // self.size
        return start, end

    def _allgatherv_records(
        self, local_records: np.ndarray, field_count: int
    ) -> np.ndarray:
        """Gather packed, rank-owned records in global pedestrian order."""
        counts = [agents * field_count for agents in self._agent_counts]
        displacements = [
            sum(self._agent_counts[:rank]) * field_count for rank in range(self.size)
        ]
        global_records = np.empty(self._agent_count * field_count, dtype=np.int32)
        self.comm.Allgatherv(
            [local_records.reshape(-1), MPI.INT32_T],
            [global_records, counts, displacements, MPI.INT32_T],
        )
        return global_records.reshape(self._agent_count, field_count)

    def _record_payload(self, local_bytes: int, aggregate_bytes: int) -> None:
        """Record logical send volume for this rank and for all ranks combined."""
        self.stats["logical_collective_bytes"] += local_bytes
        self.stats["aggregate_collective_bytes"] += aggregate_bytes

    def compute_proposals(
        self,
        active: np.ndarray,
        queued: np.ndarray,
        current_edge: np.ndarray,
        nodes: np.ndarray,
        assigned_exit: np.ndarray,
        next_edge: np.ndarray,
        next_node: np.ndarray,
        gate_nodes: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute next-road requests for this rank's pedestrian slice."""
        count = active.size
        start, end = self._bounds(count)
        local_records = np.zeros((end - start, 3), dtype=np.int32)
        owned = slice(start, end)
        eligible = active[owned] & ~queued[owned] & (current_edge[owned] < 0)
        local_positions = np.flatnonzero(eligible)
        if local_positions.size:
            agents = local_positions + start
            gates = assigned_exit[agents]
            agent_nodes = nodes[agents]
            at_gate = agent_nodes == gate_nodes[gates]
            local_records[local_positions[at_gate], 2] = 1

            route_positions = local_positions[~at_gate]
            if route_positions.size:
                route_gates = gates[~at_gate]
                route_nodes = agent_nodes[~at_gate]
                edges = next_edge[route_gates, route_nodes]
                has_route = edges >= 0
                positions_with_route = route_positions[has_route]
                if positions_with_route.size:
                    valid_edges = edges[has_route]
                    local_records[positions_with_route, 0] = valid_edges + 1
                    local_records[positions_with_route, 1] = (
                        next_node[route_gates[has_route], route_nodes[has_route]] + 1
                    )

        started = perf_counter()
        global_records = self._allgatherv_records(local_records, field_count=3)
        self.stats["communication_seconds"] += perf_counter() - started
        self.stats["collective_calls"] += 1
        self._record_payload(local_records.nbytes, global_records.nbytes)

        return (
            global_records[:, 0] - 1,
            global_records[:, 1] - 1,
            global_records[:, 2].astype(np.bool_),
        )

    def advance_pedestrians(
        self,
        active: np.ndarray,
        nodes: np.ndarray,
        assigned_exit: np.ndarray,
        current_edge: np.ndarray,
        target_node: np.ndarray,
        progress_steps: np.ndarray,
        exposure: np.ndarray,
        travel_steps: np.ndarray,
        edge_exposure: np.ndarray,
        gate_nodes: np.ndarray,
    ) -> np.ndarray:
        """Advance rank-owned travelers, then synchronize their state."""
        count = active.size
        start, end = self._bounds(count)
        owned = slice(start, end)
        local_nodes = nodes[owned].copy()
        local_edges = current_edge[owned].copy()
        local_targets = target_node[owned].copy()
        local_progress = progress_steps[owned].copy()
        local_exposure = exposure[owned].copy()
        local_arrivals = np.zeros(end - start, dtype=np.int32)

        moving = active[owned] & (local_edges >= 0)
        moving_positions = np.flatnonzero(moving)
        if moving_positions.size:
            moving_edges = local_edges[moving_positions]
            local_progress[moving_positions] += 1
            local_exposure[moving_positions] += edge_exposure[moving_edges]
            finished_mask = local_progress[moving_positions] >= travel_steps[moving_edges]
            finished_positions = moving_positions[finished_mask]
            if finished_positions.size:
                local_nodes[finished_positions] = local_targets[finished_positions]
                local_edges[finished_positions] = -1
                local_targets[finished_positions] = -1
                local_progress[finished_positions] = 0
                finished_agents = finished_positions + start
                finished_gates = assigned_exit[finished_agents]
                reached_gate = (
                    local_nodes[finished_positions] == gate_nodes[finished_gates]
                )
                local_arrivals[finished_positions[reached_gate]] = 1

        local_records = np.empty((end - start, 5), dtype=np.int32)
        local_records[:, 0] = local_nodes
        local_records[:, 1] = local_edges + 1
        local_records[:, 2] = local_targets + 1
        local_records[:, 3] = local_progress
        local_records[:, 4] = local_arrivals
        started = perf_counter()
        global_records = self._allgatherv_records(local_records, field_count=5)
        global_exposure = np.empty(count, dtype=np.float64)
        displacements = [sum(self._agent_counts[:rank]) for rank in range(self.size)]
        self.comm.Allgatherv(
            [local_exposure, MPI.DOUBLE],
            [global_exposure, self._agent_counts, displacements, MPI.DOUBLE],
        )
        self.stats["communication_seconds"] += perf_counter() - started
        self.stats["collective_calls"] += 2
        self._record_payload(
            local_records.nbytes + local_exposure.nbytes,
            global_records.nbytes + global_exposure.nbytes,
        )

        nodes[:] = global_records[:, 0]
        current_edge[:] = global_records[:, 1] - 1
        target_node[:] = global_records[:, 2] - 1
        progress_steps[:] = global_records[:, 3]
        exposure[:] = global_exposure
        return global_records[:, 4].astype(np.bool_)
