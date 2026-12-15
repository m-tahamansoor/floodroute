"""OpenMP-parallel per-pedestrian calculations for FloodStride."""

from __future__ import annotations

import os

# Make the threading backend explicit before Numba initializes its pool.
os.environ.setdefault("NUMBA_THREADING_LAYER", "omp")

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads, threading_layer


@njit(parallel=True, cache=True)
def compute_proposals(
    active: np.ndarray,
    queued: np.ndarray,
    current_edge: np.ndarray,
    nodes: np.ndarray,
    assigned_exit: np.ndarray,
    next_edge: np.ndarray,
    next_node: np.ndarray,
    gate_nodes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calculate each pedestrian's next-edge request independently."""
    count = active.size
    proposed_edge = np.full(count, -1, dtype=np.int32)
    proposed_node = np.full(count, -1, dtype=np.int32)
    wants_exit_queue = np.zeros(count, dtype=np.bool_)

    for agent in prange(count):
        if active[agent] and not queued[agent] and current_edge[agent] < 0:
            gate = assigned_exit[agent]
            node = nodes[agent]
            if node == gate_nodes[gate]:
                wants_exit_queue[agent] = True
            else:
                edge = next_edge[gate, node]
                if edge >= 0:
                    proposed_edge[agent] = edge
                    proposed_node[agent] = next_node[gate, node]

    return proposed_edge, proposed_node, wants_exit_queue


@njit(parallel=True, cache=True)
def advance_pedestrians(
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
    """Advance in-transit people; each thread writes only its own agent state."""
    arrivals = np.zeros(active.size, dtype=np.bool_)
    for agent in prange(active.size):
        edge = current_edge[agent]
        if active[agent] and edge >= 0:
            progress_steps[agent] += 1
            exposure[agent] += edge_exposure[edge]
            if progress_steps[agent] >= travel_steps[edge]:
                nodes[agent] = target_node[agent]
                current_edge[agent] = -1
                target_node[agent] = -1
                progress_steps[agent] = 0
                if nodes[agent] == gate_nodes[assigned_exit[agent]]:
                    arrivals[agent] = True
    return arrivals


def configure_threads(thread_count: int | None = None) -> int:
    """Select OpenMP workers and report the initialized threading layer."""
    if thread_count is not None:
        if thread_count < 1:
            raise ValueError("Thread count must be at least one.")
        set_num_threads(thread_count)
    return get_num_threads()


def warmup() -> None:
    """Compile both kernels before the measured simulation begins."""
    active = np.ones(1, dtype=np.bool_)
    queued = np.zeros(1, dtype=np.bool_)
    current_edge = np.full(1, -1, dtype=np.int32)
    nodes = np.zeros(1, dtype=np.int32)
    assigned_exit = np.zeros(1, dtype=np.int32)
    route = np.zeros((1, 1), dtype=np.int32)
    gate_nodes = np.zeros(1, dtype=np.int32)
    edge_values = np.zeros(1, dtype=np.int32)
    exposure = np.zeros(1, dtype=np.float64)
    compute_proposals(active, queued, current_edge, nodes, assigned_exit, route, route, gate_nodes)
    advance_pedestrians(
        active,
        nodes,
        assigned_exit,
        current_edge,
        edge_values,
        edge_values,
        exposure,
        edge_values,
        exposure,
        gate_nodes,
    )
    threading_layer()
