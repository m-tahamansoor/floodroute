"""MPI-distributed per-pedestrian calculations for FloodStride."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from mpi4py import MPI


class MPIBackend:
    """Split pedestrians into rank-owned chunks and combine each timestep.

    Every process keeps a synchronized copy of the small simulation state. Each
    rank computes proposals and movement for its own pedestrians; collective
    reductions combine those updates so every rank applies identical road and
    exit capacity decisions. This keeps conflict resolution deterministic while
    demonstrating real multi-process work and communication.
    """

    def __init__(self, comm: MPI.Comm) -> None:
        self.comm = comm
        self.rank = comm.Get_rank()
        self.size = comm.Get_size()
        self.stats = {
            "ranks": self.size,
            "rank_agent_counts": [],
            "collective_calls": 0,
            "logical_collective_bytes": 0,
            "communication_seconds": 0.0,
        }
        self._agent_count = 0

    def _bounds(self, agent_count: int) -> tuple[int, int]:
        self._agent_count = agent_count
        start = self.rank * agent_count // self.size
        end = (self.rank + 1) * agent_count // self.size
        return start, end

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
        self.stats["rank_agent_counts"] = [
            end_i - start_i
            for rank in range(self.size)
            for start_i, end_i in [(rank * count // self.size, (rank + 1) * count // self.size)]
        ]

        local_edge = np.zeros(count, dtype=np.int32)
        local_node = np.zeros(count, dtype=np.int32)
        local_gate = np.zeros(count, dtype=np.int32)
        for agent in range(start, end):
            if not active[agent] or queued[agent] or current_edge[agent] >= 0:
                continue
            gate = int(assigned_exit[agent])
            node = int(nodes[agent])
            if node == gate_nodes[gate]:
                local_gate[agent] = 1
            else:
                edge = int(next_edge[gate, node])
                if edge >= 0:
                    local_edge[agent] = edge + 1
                    local_node[agent] = int(next_node[gate, node]) + 1

        global_edge = np.zeros_like(local_edge)
        global_node = np.zeros_like(local_node)
        global_gate = np.zeros_like(local_gate)
        started = perf_counter()
        self.comm.Allreduce(local_edge, global_edge, op=MPI.SUM)
        self.comm.Allreduce(local_node, global_node, op=MPI.SUM)
        self.comm.Allreduce(local_gate, global_gate, op=MPI.SUM)
        self.stats["communication_seconds"] += perf_counter() - started
        self.stats["collective_calls"] += 3
        self.stats["logical_collective_bytes"] += (
            local_edge.nbytes + local_node.nbytes + local_gate.nbytes
        )

        return global_edge - 1, global_node - 1, global_gate.astype(np.bool_)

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
        local_nodes = np.zeros(count, dtype=np.int32)
        local_edge = np.zeros(count, dtype=np.int32)
        local_target = np.zeros(count, dtype=np.int32)
        local_progress = np.zeros(count, dtype=np.int32)
        local_exposure = np.zeros(count, dtype=np.float64)
        local_arrivals = np.zeros(count, dtype=np.int32)

        for agent in range(start, end):
            node = int(nodes[agent])
            edge = int(current_edge[agent])
            target = int(target_node[agent])
            progress = int(progress_steps[agent])
            risk = float(exposure[agent])
            if active[agent] and edge >= 0:
                progress += 1
                risk += float(edge_exposure[edge])
                if progress >= int(travel_steps[edge]):
                    node = target
                    edge = -1
                    target = -1
                    progress = 0
                    if node == gate_nodes[assigned_exit[agent]]:
                        local_arrivals[agent] = 1
            local_nodes[agent] = node
            local_edge[agent] = edge + 1
            local_target[agent] = target + 1
            local_progress[agent] = progress
            local_exposure[agent] = risk

        global_nodes = np.zeros_like(local_nodes)
        global_edge = np.zeros_like(local_edge)
        global_target = np.zeros_like(local_target)
        global_progress = np.zeros_like(local_progress)
        global_exposure = np.zeros_like(local_exposure)
        global_arrivals = np.zeros_like(local_arrivals)
        started = perf_counter()
        self.comm.Allreduce(local_nodes, global_nodes, op=MPI.SUM)
        self.comm.Allreduce(local_edge, global_edge, op=MPI.SUM)
        self.comm.Allreduce(local_target, global_target, op=MPI.SUM)
        self.comm.Allreduce(local_progress, global_progress, op=MPI.SUM)
        self.comm.Allreduce(local_exposure, global_exposure, op=MPI.SUM)
        self.comm.Allreduce(local_arrivals, global_arrivals, op=MPI.SUM)
        self.stats["communication_seconds"] += perf_counter() - started
        self.stats["collective_calls"] += 6
        self.stats["logical_collective_bytes"] += (
            local_nodes.nbytes
            + local_edge.nbytes
            + local_target.nbytes
            + local_progress.nbytes
            + local_exposure.nbytes
            + local_arrivals.nbytes
        )

        nodes[:] = global_nodes
        current_edge[:] = global_edge - 1
        target_node[:] = global_target - 1
        progress_steps[:] = global_progress
        exposure[:] = global_exposure
        return global_arrivals.astype(np.bool_)
