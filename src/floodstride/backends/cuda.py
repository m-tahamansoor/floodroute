"""CUDA kernels for independent per-pedestrian FloodStride work."""

from __future__ import annotations

from time import perf_counter

import numpy as np
from numba import cuda


@cuda.jit
def _proposal_kernel(
    active,
    queued,
    current_edge,
    nodes,
    assigned_exit,
    next_edge,
    next_node,
    gate_nodes,
    proposed_edge,
    proposed_node,
    wants_gate,
):
    agent = cuda.grid(1)
    if agent < active.size:
        proposed_edge[agent] = -1
        proposed_node[agent] = -1
        wants_gate[agent] = False
        if active[agent] and not queued[agent] and current_edge[agent] < 0:
            gate = assigned_exit[agent]
            node = nodes[agent]
            if node == gate_nodes[gate]:
                wants_gate[agent] = True
            else:
                edge = next_edge[gate, node]
                if edge >= 0:
                    proposed_edge[agent] = edge
                    proposed_node[agent] = next_node[gate, node]


@cuda.jit
def _advance_kernel(
    active,
    nodes,
    assigned_exit,
    current_edge,
    target_node,
    progress_steps,
    exposure,
    travel_steps,
    edge_exposure,
    gate_nodes,
    arrivals,
):
    agent = cuda.grid(1)
    if agent < active.size:
        arrivals[agent] = False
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


class CudaBackend:
    """Manage device arrays and report actual transfer/kernel work."""

    def __init__(
        self,
        next_edge: np.ndarray,
        next_node: np.ndarray,
        gate_nodes: np.ndarray,
        travel_steps: np.ndarray,
        edge_exposure: np.ndarray,
    ) -> None:
        if not cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but no compatible NVIDIA GPU/driver was found."
            )
        self.device_name = str(cuda.get_current_device().name)
        self.stats = {
            "device": self.device_name,
            "kernel_seconds": 0.0,
            "host_to_device_seconds": 0.0,
            "device_to_host_seconds": 0.0,
            "host_to_device_bytes": 0,
            "device_to_host_bytes": 0,
            "kernel_launches": 0,
        }
        started = perf_counter()
        self.d_next_edge = cuda.to_device(next_edge)
        self.d_next_node = cuda.to_device(next_node)
        self.d_gate_nodes = cuda.to_device(gate_nodes)
        self.d_travel_steps = cuda.to_device(travel_steps)
        self.d_edge_exposure = cuda.to_device(edge_exposure)
        cuda.synchronize()
        self.stats["host_to_device_seconds"] += perf_counter() - started
        self.stats["host_to_device_bytes"] += sum(
            array.nbytes
            for array in (next_edge, next_node, gate_nodes, travel_steps, edge_exposure)
        )
        self.threads_per_block = 256
        self._initial_h2d_seconds = self.stats["host_to_device_seconds"]
        self._initial_h2d_bytes = self.stats["host_to_device_bytes"]

    def warmup(self) -> None:
        """Compile both kernels once before collecting run timings."""
        active = np.ones(1, dtype=np.bool_)
        queued = np.zeros(1, dtype=np.bool_)
        current = np.full(1, -1, dtype=np.int32)
        nodes = self.d_gate_nodes.copy_to_host()[:1].astype(np.int32, copy=True)
        assignment = np.zeros(1, dtype=np.int32)
        target = np.full(1, -1, dtype=np.int32)
        progress = np.zeros(1, dtype=np.int32)
        exposure = np.zeros(1, dtype=np.float64)
        self.compute_proposals(
            active, queued, current, nodes, assignment,
            self.d_next_edge.copy_to_host(), self.d_next_node.copy_to_host(),
            self.d_gate_nodes.copy_to_host(),
        )
        self.advance_pedestrians(
            active, nodes, assignment, current, target, progress, exposure,
            self.d_travel_steps.copy_to_host(), self.d_edge_exposure.copy_to_host(),
            self.d_gate_nodes.copy_to_host(),
        )
        self.stats["kernel_seconds"] = 0.0
        self.stats["host_to_device_seconds"] = self._initial_h2d_seconds
        self.stats["device_to_host_seconds"] = 0.0
        self.stats["host_to_device_bytes"] = self._initial_h2d_bytes
        self.stats["device_to_host_bytes"] = 0
        self.stats["kernel_launches"] = 0

    def _copy_inputs(self, arrays: tuple[np.ndarray, ...]):
        started = perf_counter()
        device_arrays = tuple(cuda.to_device(array) for array in arrays)
        cuda.synchronize()
        self.stats["host_to_device_seconds"] += perf_counter() - started
        self.stats["host_to_device_bytes"] += sum(array.nbytes for array in arrays)
        return device_arrays

    def _copy_outputs(self, device_arrays: tuple):
        started = perf_counter()
        outputs = tuple(array.copy_to_host() for array in device_arrays)
        self.stats["device_to_host_seconds"] += perf_counter() - started
        self.stats["device_to_host_bytes"] += sum(array.nbytes for array in outputs)
        return outputs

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
        """Run one GPU thread per pedestrian to select its next road request."""
        d_active, d_queued, d_current, d_nodes, d_assignment = self._copy_inputs(
            (active, queued, current_edge, nodes, assigned_exit)
        )
        proposed_edge = cuda.device_array(active.size, dtype=np.int32)
        proposed_node = cuda.device_array(active.size, dtype=np.int32)
        wants_gate = cuda.device_array(active.size, dtype=np.bool_)
        blocks = (active.size + self.threads_per_block - 1) // self.threads_per_block
        started = perf_counter()
        _proposal_kernel[blocks, self.threads_per_block](
            d_active,
            d_queued,
            d_current,
            d_nodes,
            d_assignment,
            self.d_next_edge,
            self.d_next_node,
            self.d_gate_nodes,
            proposed_edge,
            proposed_node,
            wants_gate,
        )
        cuda.synchronize()
        self.stats["kernel_seconds"] += perf_counter() - started
        self.stats["kernel_launches"] += 1
        return self._copy_outputs((proposed_edge, proposed_node, wants_gate))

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
        """Advance road travelers and return a mask for newly reached exits."""
        (
            d_active,
            d_nodes,
            d_assignment,
            d_current,
            d_target,
            d_progress,
            d_exposure,
        ) = self._copy_inputs(
            (
                active,
                nodes,
                assigned_exit,
                current_edge,
                target_node,
                progress_steps,
                exposure,
            )
        )
        arrivals = cuda.device_array(active.size, dtype=np.bool_)
        blocks = (active.size + self.threads_per_block - 1) // self.threads_per_block
        started = perf_counter()
        _advance_kernel[blocks, self.threads_per_block](
            d_active,
            d_nodes,
            d_assignment,
            d_current,
            d_target,
            d_progress,
            d_exposure,
            self.d_travel_steps,
            self.d_edge_exposure,
            self.d_gate_nodes,
            arrivals,
        )
        cuda.synchronize()
        self.stats["kernel_seconds"] += perf_counter() - started
        self.stats["kernel_launches"] += 1
        (
            new_nodes,
            new_current,
            new_target,
            new_progress,
            new_exposure,
            new_arrivals,
        ) = self._copy_outputs(
            (d_nodes, d_current, d_target, d_progress, d_exposure, arrivals)
        )
        nodes[:] = new_nodes
        current_edge[:] = new_current
        target_node[:] = new_target
        progress_steps[:] = new_progress
        exposure[:] = new_exposure
        return new_arrivals
