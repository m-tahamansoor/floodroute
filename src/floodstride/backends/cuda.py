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
    gate_nodes,
    proposed_edge,
    wants_gate,
):
    agent = cuda.grid(1)
    if agent < active.size:
        proposed_edge[agent] = -1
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
    """Own route tables and reusable staging buffers for one simulation."""

    def __init__(
        self,
        next_edge: np.ndarray,
        next_node: np.ndarray,
        gate_nodes: np.ndarray,
        travel_steps: np.ndarray,
        edge_exposure: np.ndarray,
        population: int,
    ) -> None:
        if not cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but no compatible NVIDIA GPU/driver was found."
            )
        if population < 1:
            raise ValueError("CUDA buffer population must be at least one.")

        self.device_name = str(cuda.get_current_device().name)
        self.stats: dict[str, int | float | str] = {
            "device": self.device_name,
            "kernel_seconds": 0.0,
            "host_to_device_seconds": 0.0,
            "device_to_host_seconds": 0.0,
            "host_to_device_bytes": 0,
            "device_to_host_bytes": 0,
            "kernel_launches": 0,
            "persistent_device_buffer_allocations": 0,
            "persistent_device_buffer_bytes": 0,
            "persistent_host_output_allocations": 0,
            "persistent_host_output_bytes": 0,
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
        self._initial_h2d_seconds = float(self.stats["host_to_device_seconds"])
        self._initial_h2d_bytes = int(self.stats["host_to_device_bytes"])

        self._host_gate_nodes = gate_nodes
        self.threads_per_block = 256
        self._buffer_population = 0
        self._allocate_buffers(population)

    def _allocate_buffers(self, population: int) -> None:
        """Allocate reusable device staging and host output arrays once per size."""
        if population == self._buffer_population:
            return
        self._buffer_population = population

        self.d_active = cuda.device_array(population, dtype=np.bool_)
        self.d_queued = cuda.device_array(population, dtype=np.bool_)
        self.d_current_edge = cuda.device_array(population, dtype=np.int32)
        self.d_nodes = cuda.device_array(population, dtype=np.int32)
        self.d_assigned_exit = cuda.device_array(population, dtype=np.int32)
        self.d_target_node = cuda.device_array(population, dtype=np.int32)
        self.d_progress_steps = cuda.device_array(population, dtype=np.int32)
        self.d_exposure = cuda.device_array(population, dtype=np.float64)
        self.d_proposed_edge = cuda.device_array(population, dtype=np.int32)
        self.d_wants_gate = cuda.device_array(population, dtype=np.bool_)
        self.d_arrivals = cuda.device_array(population, dtype=np.bool_)

        self.h_proposed_edge = np.empty(population, dtype=np.int32)
        self.h_wants_gate = np.empty(population, dtype=np.bool_)
        self.h_arrivals = np.empty(population, dtype=np.bool_)

        device_buffers = (
            self.d_active,
            self.d_queued,
            self.d_current_edge,
            self.d_nodes,
            self.d_assigned_exit,
            self.d_target_node,
            self.d_progress_steps,
            self.d_exposure,
            self.d_proposed_edge,
            self.d_wants_gate,
            self.d_arrivals,
        )
        host_buffers = (self.h_proposed_edge, self.h_wants_gate, self.h_arrivals)
        self.stats["persistent_device_buffer_allocations"] += len(device_buffers)
        self.stats["persistent_device_buffer_bytes"] += sum(
            int(array.nbytes) for array in device_buffers
        )
        self.stats["persistent_host_output_allocations"] += len(host_buffers)
        self.stats["persistent_host_output_bytes"] += sum(
            int(array.nbytes) for array in host_buffers
        )

    def warmup(self) -> None:
        """Compile both kernels before measured execution and reset run counters."""
        active = cuda.to_device(np.ones(1, dtype=np.bool_))
        queued = cuda.to_device(np.zeros(1, dtype=np.bool_))
        current = cuda.to_device(np.full(1, -1, dtype=np.int32))
        nodes = cuda.to_device(
            np.asarray([int(self._host_gate_nodes[0])], dtype=np.int32)
        )
        assignment = cuda.to_device(np.zeros(1, dtype=np.int32))
        target = cuda.to_device(np.full(1, -1, dtype=np.int32))
        progress = cuda.to_device(np.zeros(1, dtype=np.int32))
        exposure = cuda.to_device(np.zeros(1, dtype=np.float64))
        proposed_edge = cuda.device_array(1, dtype=np.int32)
        wants_gate = cuda.device_array(1, dtype=np.bool_)
        arrivals = cuda.device_array(1, dtype=np.bool_)
        _proposal_kernel[1, self.threads_per_block](
            active,
            queued,
            current,
            nodes,
            assignment,
            self.d_next_edge,
            self.d_gate_nodes,
            proposed_edge,
            wants_gate,
        )
        _advance_kernel[1, self.threads_per_block](
            active,
            nodes,
            assignment,
            current,
            target,
            progress,
            exposure,
            self.d_travel_steps,
            self.d_edge_exposure,
            self.d_gate_nodes,
            arrivals,
        )
        cuda.synchronize()
        self.stats["kernel_seconds"] = 0.0
        self.stats["host_to_device_seconds"] = self._initial_h2d_seconds
        self.stats["device_to_host_seconds"] = 0.0
        self.stats["host_to_device_bytes"] = self._initial_h2d_bytes
        self.stats["device_to_host_bytes"] = 0
        self.stats["kernel_launches"] = 0

    def update_routes(self, next_edge: np.ndarray) -> None:
        """Copy the refreshed edge-choice table into its persistent device buffer."""
        if next_edge.shape != self.d_next_edge.shape:
            raise ValueError(
                "The refreshed CUDA edge table must keep its original shape."
            )
        started = perf_counter()
        self.d_next_edge.copy_to_device(next_edge)
        cuda.synchronize()
        self.stats["host_to_device_seconds"] += perf_counter() - started
        self.stats["host_to_device_bytes"] += next_edge.nbytes

    def _copy_inputs(
        self,
        host_arrays: tuple[np.ndarray, ...],
        device_arrays: tuple[Any, ...],
    ) -> None:
        """Copy current CPU-owned state into persistent device staging arrays."""
        if len(host_arrays) != len(device_arrays):
            raise ValueError("Host and device input buffer counts must match.")
        started = perf_counter()
        for host_array, device_array in zip(host_arrays, device_arrays):
            device_array.copy_to_device(host_array)
        cuda.synchronize()
        self.stats["host_to_device_seconds"] += perf_counter() - started
        self.stats["host_to_device_bytes"] += sum(
            int(array.nbytes) for array in host_arrays
        )

    def _copy_outputs(
        self,
        device_arrays: tuple[Any, ...],
        host_arrays: tuple[np.ndarray, ...],
    ) -> None:
        """Copy outputs into existing host state/output buffers without allocation."""
        if len(host_arrays) != len(device_arrays):
            raise ValueError("Host and device output buffer counts must match.")
        started = perf_counter()
        for device_array, host_array in zip(device_arrays, host_arrays):
            device_array.copy_to_host(host_array)
        cuda.synchronize()
        self.stats["device_to_host_seconds"] += perf_counter() - started
        self.stats["device_to_host_bytes"] += sum(
            int(array.nbytes) for array in host_arrays
        )

    def compute_proposals(
        self,
        active: np.ndarray,
        queued: np.ndarray,
        current_edge: np.ndarray,
        nodes: np.ndarray,
        assigned_exit: np.ndarray,
        _next_edge: np.ndarray,
        _next_node: np.ndarray,
        _gate_nodes: np.ndarray,
    ) -> tuple[np.ndarray, None, np.ndarray]:
        """Run one GPU thread per person; omit the unused target-node output."""
        self._allocate_buffers(active.size)
        self._copy_inputs(
            (active, queued, current_edge, nodes, assigned_exit),
            (
                self.d_active,
                self.d_queued,
                self.d_current_edge,
                self.d_nodes,
                self.d_assigned_exit,
            ),
        )
        blocks = (active.size + self.threads_per_block - 1) // self.threads_per_block
        started = perf_counter()
        _proposal_kernel[blocks, self.threads_per_block](
            self.d_active,
            self.d_queued,
            self.d_current_edge,
            self.d_nodes,
            self.d_assigned_exit,
            self.d_next_edge,
            self.d_gate_nodes,
            self.d_proposed_edge,
            self.d_wants_gate,
        )
        cuda.synchronize()
        self.stats["kernel_seconds"] += perf_counter() - started
        self.stats["kernel_launches"] += 1
        self._copy_outputs(
            (self.d_proposed_edge, self.d_wants_gate),
            (self.h_proposed_edge, self.h_wants_gate),
        )
        # The shared caller ignores the middle value. Keep the three-value
        # backend shape used by OpenMP while avoiding the old unused GPU output.
        return self.h_proposed_edge, None, self.h_wants_gate

    def advance_pedestrians(
        self,
        active: np.ndarray,
        nodes: np.ndarray,
        assigned_exit: np.ndarray,
        current_edge: np.ndarray,
        target_node: np.ndarray,
        progress_steps: np.ndarray,
        exposure: np.ndarray,
        _travel_steps: np.ndarray,
        _edge_exposure: np.ndarray,
        _gate_nodes: np.ndarray,
    ) -> np.ndarray:
        """Advance road travelers and copy state into the existing host arrays."""
        self._allocate_buffers(active.size)
        self._copy_inputs(
            (
                active,
                nodes,
                assigned_exit,
                current_edge,
                target_node,
                progress_steps,
                exposure,
            ),
            (
                self.d_active,
                self.d_nodes,
                self.d_assigned_exit,
                self.d_current_edge,
                self.d_target_node,
                self.d_progress_steps,
                self.d_exposure,
            ),
        )
        blocks = (active.size + self.threads_per_block - 1) // self.threads_per_block
        started = perf_counter()
        _advance_kernel[blocks, self.threads_per_block](
            self.d_active,
            self.d_nodes,
            self.d_assigned_exit,
            self.d_current_edge,
            self.d_target_node,
            self.d_progress_steps,
            self.d_exposure,
            self.d_travel_steps,
            self.d_edge_exposure,
            self.d_gate_nodes,
            self.d_arrivals,
        )
        cuda.synchronize()
        self.stats["kernel_seconds"] += perf_counter() - started
        self.stats["kernel_launches"] += 1
        self._copy_outputs(
            (
                self.d_nodes,
                self.d_current_edge,
                self.d_target_node,
                self.d_progress_steps,
                self.d_exposure,
                self.d_arrivals,
            ),
            (nodes, current_edge, target_node, progress_steps, exposure, self.h_arrivals),
        )
        return self.h_arrivals
