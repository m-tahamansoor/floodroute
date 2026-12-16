"""Profile CUDA host, transfer, launch, and allocation costs for FloodStride.

The script warms the runtime before each measured case. Python profiling and
allocation wrappers add overhead, so these reports are diagnostic; use
benchmark.py for uninstrumented timing and serial-history comparisons.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
from io import StringIO
from pathlib import Path
import pstats
import sys
from time import perf_counter
from typing import Any

from numba import cuda
from numba.cuda.cudadrv.devicearray import DeviceNDArray
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = ROOT / "scenarios" / "heavy_flood_crowded.json"
sys.path.insert(0, str(ROOT / "src"))

from floodstride.roadmap import RoadMap
from floodstride.simulation import EvacuationSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect diagnostic CUDA profiles. Use benchmark.py for "
            "un-instrumented performance measurements."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--populations", nargs="+", type=int, default=[400, 2000, 8000])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--top-functions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "cuda-profiles")
    return parser.parse_args()


def warm_up(scenario: Path, seed: int | None, max_steps: int) -> None:
    """Initialize the CUDA context and compile both kernels outside profiles."""
    simulation = EvacuationSimulation(
        road_map=RoadMap.load(scenario),
        population=1,
        seed=seed,
        max_steps=max_steps,
        mode="cuda",
    )
    simulation.run()


def install_allocation_counters() -> tuple[dict[str, int], tuple[Any, ...]]:
    """Count CUDA allocations made during run, restoring hooks after each case."""
    counts = {
        "device_array_allocations": 0,
        "device_array_bytes": 0,
        "host_output_array_calls": 0,
        "host_output_array_bytes": 0,
    }
    original_to_device = cuda.to_device
    original_device_array = cuda.device_array
    original_copy_to_host = DeviceNDArray.copy_to_host

    def counted_to_device(array: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        result = original_to_device(array, *args, **kwargs)
        counts["device_array_allocations"] += 1
        counts["device_array_bytes"] += int(result.nbytes)
        return result

    def counted_device_array(*args: Any, **kwargs: Any) -> Any:
        result = original_device_array(*args, **kwargs)
        counts["device_array_allocations"] += 1
        counts["device_array_bytes"] += int(result.nbytes)
        return result

    def counted_copy_to_host(
        device_array: DeviceNDArray, ary: np.ndarray | None = None, stream: Any = 0
    ) -> np.ndarray:
        if ary is None:
            counts["host_output_array_calls"] += 1
            counts["host_output_array_bytes"] += int(device_array.nbytes)
        return original_copy_to_host(device_array, ary=ary, stream=stream)

    cuda.to_device = counted_to_device
    cuda.device_array = counted_device_array
    DeviceNDArray.copy_to_host = counted_copy_to_host
    return counts, (original_to_device, original_device_array, original_copy_to_host)


def restore_allocation_counters(originals: tuple[Any, ...]) -> None:
    cuda.to_device, cuda.device_array, DeviceNDArray.copy_to_host = originals


def profile_case(
    scenario: Path,
    population: int,
    seed: int | None,
    max_steps: int,
    top_count: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Profile one warmed CUDA run and record backend and allocation counters."""
    setup_started = perf_counter()
    simulation = EvacuationSimulation(
        road_map=RoadMap.load(scenario),
        population=population,
        seed=seed,
        max_steps=max_steps,
        mode="cuda",
    )
    setup_elapsed = perf_counter() - setup_started

    counts, originals = install_allocation_counters()
    profiler = cProfile.Profile()
    run_started = perf_counter()
    profiler.enable()
    try:
        history = simulation.run()
    finally:
        profiler.disable()
        restore_allocation_counters(originals)
    run_elapsed = perf_counter() - run_started

    history_json = json.dumps(
        history, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    history_sha256 = hashlib.sha256(history_json).hexdigest()
    summary = simulation.summary(history, run_elapsed)
    stem = f"{scenario.stem}_{population}_cuda"
    profile_path = output_dir / f"{stem}.prof"
    text_path = output_dir / f"{stem}_profile.txt"
    profiler.dump_stats(profile_path)
    stats = pstats.Stats(profiler).strip_dirs().sort_stats(pstats.SortKey.CUMULATIVE)
    text_stream = StringIO()
    stats.stream = text_stream
    stats.print_stats(top_count)
    text_path.write_text(text_stream.getvalue(), encoding="utf-8")
    ordered = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
    top_rows = []
    for (filename, line, function), (_, calls, own, cumulative, _) in ordered[:top_count]:
        top_rows.append(
            {
                "function": function,
                "file": Path(filename).name,
                "line": line,
                "calls": calls,
                "self_seconds": round(own, 6),
                "cumulative_seconds": round(cumulative, 6),
            }
        )

    report = {
        "project": "FloodStride",
        "scenario_file": str(scenario),
        "population": population,
        "seed": simulation.seed,
        "mode": "cuda",
        "steps": summary["steps"],
        "evacuated": summary["evacuated"],
        "remaining": summary["remaining"],
        "complete": summary["complete"],
        "history_sha256": history_sha256,
        "setup_elapsed_seconds_diagnostic_only": round(setup_elapsed, 6),
        "run_elapsed_seconds_diagnostic_only": round(run_elapsed, 6),
        "cuda_stats": dict(summary["gpu"]),
        "run_allocation_counters_diagnostic_only": counts,
        "timing_note": (
            "The CUDA context and kernels are warmed before profiling. cProfile "
            "and allocation wrappers add overhead; use benchmark.py for timing claims."
        ),
        "profile_file": str(profile_path),
        "text_report": str(text_path),
        "top_functions_by_cumulative_time": top_rows,
    }
    json_path = output_dir / f"{stem}_profile.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{population} people: {summary['evacuated']}/{population} evacuated in "
        f"{summary['steps']} steps; kernel={report['cuda_stats']['kernel_seconds']:.4f}s, "
        f"run device allocations={counts['device_array_allocations']}; profile {text_path}"
    )
    return report


def main() -> int:
    args = parse_args()
    if not args.populations or any(value < 1 for value in args.populations):
        raise ValueError("Population values must be positive.")
    if args.max_steps < 1 or args.top_functions < 1:
        raise ValueError("Maximum steps and top-function count must be positive.")
    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")
    if not cuda.is_available():
        raise RuntimeError("CUDA profiling requires a visible compatible NVIDIA GPU.")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    warm_up(scenario, args.seed, args.max_steps)
    reports = [
        profile_case(
            scenario,
            population,
            args.seed,
            args.max_steps,
            args.top_functions,
            output_dir,
        )
        for population in dict.fromkeys(args.populations)
    ]
    summary_path = output_dir / "cuda_profile_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "project": "FloodStride",
                "scenario": str(scenario),
                "device": str(cuda.get_current_device().name),
                "warmup": "One-person CUDA run excluded from profiles.",
                "profiles": reports,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Combined CUDA profile summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
