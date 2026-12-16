"""Profile OpenMP stages and Python overhead for FloodStride workloads.

The script warms the serial runtime path before measurement, profiles the
OpenMP simulation, and wraps Numba dispatch calls to split kernel-call time
from surrounding Python proposal grouping and arrival handling. All reported
times are diagnostic and include instrumentation overhead; use benchmark.py
for performance claims.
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


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = ROOT / "scenarios" / "heavy_flood_crowded.json"
sys.path.insert(0, str(ROOT / "src"))

from floodstride.roadmap import RoadMap
from floodstride.simulation import EvacuationSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect diagnostic OpenMP stage profiles. Use benchmark.py for "
            "un-instrumented performance comparisons."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--populations", nargs="+", type=int, default=[400, 2000, 8000])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--top-functions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "openmp-profiles")
    return parser.parse_args()


def top_functions(profile: cProfile.Profile, count: int) -> list[dict[str, Any]]:
    """Return functions sorted by cumulative time as JSON-ready records."""
    stats = pstats.Stats(profile).strip_dirs()
    rows = []
    ordered = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
    for (filename, line, function), (_, calls, own, cumulative, _) in ordered[:count]:
        rows.append(
            {
                "function": function,
                "file": Path(filename).name,
                "line": line,
                "calls": calls,
                "self_seconds": round(own, 6),
                "cumulative_seconds": round(cumulative, 6),
            }
        )
    return rows


def warm_up(scenario: Path, seed: int | None, max_steps: int) -> None:
    """Initialize the Numba runtime and cached OpenMP kernels before profiling."""
    road_map = RoadMap.load(scenario)
    simulation = EvacuationSimulation(
        road_map=road_map,
        population=1,
        seed=seed,
        max_steps=max_steps,
        mode="openmp",
        threads=1,
    )
    simulation.run()


def profile_case(
    scenario: Path,
    population: int,
    threads: int,
    seed: int | None,
    max_steps: int,
    top_count: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Profile one warmed OpenMP run and measure its backend call boundaries."""
    setup_started = perf_counter()
    simulation = EvacuationSimulation(
        road_map=RoadMap.load(scenario),
        population=population,
        seed=seed,
        max_steps=max_steps,
        mode="openmp",
        threads=threads,
    )
    setup_elapsed = perf_counter() - setup_started

    backend = simulation._parallel_backend
    original_compute = backend.compute_proposals
    original_advance = backend.advance_pedestrians
    original_proposals = simulation._parallel_proposals
    original_advance_stage = simulation._advance_parallel
    stage_seconds = {
        "proposal_total": 0.0,
        "proposal_kernel_call": 0.0,
        "advance_total": 0.0,
        "advance_kernel_call": 0.0,
    }

    def timed_compute(*args: Any) -> Any:
        started = perf_counter()
        try:
            return original_compute(*args)
        finally:
            stage_seconds["proposal_kernel_call"] += perf_counter() - started

    def timed_advance_kernel(*args: Any) -> Any:
        started = perf_counter()
        try:
            return original_advance(*args)
        finally:
            stage_seconds["advance_kernel_call"] += perf_counter() - started

    def timed_proposals(order: Any) -> Any:
        started = perf_counter()
        try:
            return original_proposals(order)
        finally:
            stage_seconds["proposal_total"] += perf_counter() - started

    def timed_advance_stage() -> Any:
        started = perf_counter()
        try:
            return original_advance_stage()
        finally:
            stage_seconds["advance_total"] += perf_counter() - started

    backend.compute_proposals = timed_compute
    backend.advance_pedestrians = timed_advance_kernel
    simulation._parallel_proposals = timed_proposals
    simulation._advance_parallel = timed_advance_stage

    run_profile = cProfile.Profile()
    run_started = perf_counter()
    run_profile.enable()
    try:
        history = simulation.run()
    finally:
        run_profile.disable()
        backend.compute_proposals = original_compute
        backend.advance_pedestrians = original_advance
        simulation._parallel_proposals = original_proposals
        simulation._advance_parallel = original_advance_stage
    run_elapsed = perf_counter() - run_started

    history_json = json.dumps(
        history, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    history_sha256 = hashlib.sha256(history_json).hexdigest()
    summary = simulation.summary(history, run_elapsed)
    stem = f"{scenario.stem}_{population}_openmp_{threads}threads"
    profile_path = output_dir / f"{stem}.prof"
    text_path = output_dir / f"{stem}_profile.txt"
    run_profile.dump_stats(profile_path)
    stats = pstats.Stats(run_profile).strip_dirs().sort_stats(pstats.SortKey.CUMULATIVE)
    text_stream = StringIO()
    stats.stream = text_stream
    stats.print_stats(top_count)
    text_path.write_text(text_stream.getvalue(), encoding="utf-8")

    report = {
        "project": "FloodStride",
        "scenario_file": str(scenario),
        "population": population,
        "seed": simulation.seed,
        "mode": "openmp",
        "threads": simulation.thread_count,
        "steps": summary["steps"],
        "evacuated": summary["evacuated"],
        "remaining": summary["remaining"],
        "complete": summary["complete"],
        "history_sha256": history_sha256,
        "setup_elapsed_seconds_diagnostic_only": round(setup_elapsed, 6),
        "run_elapsed_seconds_diagnostic_only": round(run_elapsed, 6),
        "stage_seconds_diagnostic_only": {
            "proposal_total": round(stage_seconds["proposal_total"], 6),
            "proposal_kernel_call": round(stage_seconds["proposal_kernel_call"], 6),
            "proposal_python_remainder_estimate": round(
                max(0.0, stage_seconds["proposal_total"] - stage_seconds["proposal_kernel_call"]),
                6,
            ),
            "advance_total": round(stage_seconds["advance_total"], 6),
            "advance_kernel_call": round(stage_seconds["advance_kernel_call"], 6),
            "advance_python_remainder_estimate": round(
                max(0.0, stage_seconds["advance_total"] - stage_seconds["advance_kernel_call"]),
                6,
            ),
        },
        "timing_note": (
            "Warm runtime; cProfile and wrapper timers add overhead. All these "
            "times are diagnostic, not benchmark measurements."
        ),
        "profile_file": str(profile_path),
        "text_report": str(text_path),
        "top_functions_by_cumulative_time": top_functions(run_profile, top_count),
    }
    json_path = output_dir / f"{stem}_profile.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{population} people | {threads} thread(s): "
        f"{summary['evacuated']}/{population} evacuated in {summary['steps']} steps; "
        f"proposal Python remainder {report['stage_seconds_diagnostic_only']['proposal_python_remainder_estimate']:.4f}s; "
        f"profile {text_path}"
    )
    return report


def main() -> int:
    args = parse_args()
    if not args.populations or any(value < 1 for value in args.populations):
        raise ValueError("Population values must be positive.")
    if not args.threads or any(value < 1 for value in args.threads):
        raise ValueError("Thread counts must be positive.")
    if args.max_steps < 1 or args.top_functions < 1:
        raise ValueError("Maximum steps and top-function count must be positive.")
    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    warm_up(scenario, args.seed, args.max_steps)
    reports = [
        profile_case(
            scenario,
            population,
            threads,
            args.seed,
            args.max_steps,
            args.top_functions,
            output_dir,
        )
        for population in dict.fromkeys(args.populations)
        for threads in dict.fromkeys(args.threads)
    ]
    summary_path = output_dir / "openmp_profile_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "project": "FloodStride",
                "scenario": str(scenario),
                "warmup": "One-person OpenMP run excluded from profiles.",
                "profiles": reports,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Combined OpenMP profile summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
