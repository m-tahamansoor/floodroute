"""Collect diagnostic cProfile data for serial FloodStride runs.

The script warms up NumPy and the simulation path before it profiles each case.
Setup (scenario loading and simulation construction) and simulation execution
are profiled separately so one-time imports do not hide the model's hotspots.
Profiled wall times include cProfile overhead and are never benchmark results.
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
            "Profile serial setup and simulation work at several population sizes. "
            "Profile timings are diagnostic, not benchmark timings."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--populations", nargs="+", type=int, default=[400, 2000, 8000])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--top-functions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "serial-profiles")
    return parser.parse_args()


def warm_up(scenario: Path, seed: int | None, max_steps: int) -> None:
    """Load lazy numeric/runtime components before collecting any profile."""
    road_map = RoadMap.load(scenario)
    simulation = EvacuationSimulation(
        road_map=road_map,
        population=1,
        seed=seed,
        max_steps=max_steps,
        mode="serial",
    )
    simulation.run()


def save_profile(
    profiler: cProfile.Profile,
    output_stem: Path,
    top_functions: int,
) -> list[dict[str, Any]]:
    """Write native and readable profiles and return JSON-safe top functions."""
    profile_path = output_stem.with_suffix(".prof")
    text_path = output_stem.with_name(f"{output_stem.name}_profile.txt")
    profiler.dump_stats(profile_path)

    stats = pstats.Stats(profiler).strip_dirs().sort_stats(pstats.SortKey.CUMULATIVE)
    text_stream = StringIO()
    stats.stream = text_stream
    stats.print_stats(top_functions)
    text_path.write_text(text_stream.getvalue(), encoding="utf-8")

    ordered_stats = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
    rows = []
    for (filename, line, function), (_, calls, self_seconds, cumulative, _) in ordered_stats[
        :top_functions
    ]:
        rows.append(
            {
                "function": function,
                "file": Path(filename).name,
                "line": line,
                "calls": calls,
                "self_seconds": round(self_seconds, 6),
                "cumulative_seconds": round(cumulative, 6),
            }
        )
    return rows


def profile_one(
    scenario: Path,
    population: int,
    seed: int | None,
    max_steps: int,
    top_functions: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Profile setup and run independently, then save a compact case report."""
    stem = f"{scenario.stem}_{population}"

    setup_profiler = cProfile.Profile()
    setup_started = perf_counter()
    setup_profiler.enable()
    road_map = RoadMap.load(scenario)
    simulation = EvacuationSimulation(
        road_map=road_map,
        population=population,
        seed=seed,
        max_steps=max_steps,
        mode="serial",
    )
    setup_profiler.disable()
    setup_elapsed = perf_counter() - setup_started

    run_profiler = cProfile.Profile()
    run_started = perf_counter()
    run_profiler.enable()
    history = simulation.run()
    run_profiler.disable()
    run_elapsed = perf_counter() - run_started
    history_json = json.dumps(
        history, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    history_sha256 = hashlib.sha256(history_json).hexdigest()

    setup_top = save_profile(
        setup_profiler, output_dir / f"{stem}_setup", top_functions
    )
    run_top = save_profile(run_profiler, output_dir / f"{stem}_run", top_functions)
    summary = simulation.summary(history, run_elapsed)
    report = {
        "project": "FloodStride",
        "scenario_file": str(scenario),
        "population": population,
        "seed": simulation.seed,
        "mode": "serial",
        "steps": summary["steps"],
        "history_sha256": history_sha256,
        "evacuated": summary["evacuated"],
        "remaining": summary["remaining"],
        "complete": summary["complete"],
        "setup_elapsed_seconds_diagnostic_only": round(setup_elapsed, 6),
        "run_elapsed_seconds_diagnostic_only": round(run_elapsed, 6),
        "timing_note": (
            "The runtime was warmed before profiling. These times include cProfile "
            "overhead and are diagnostic only, not benchmark timings."
        ),
        "setup_profile": {
            "file": str(output_dir / f"{stem}_setup.prof"),
            "text_report": str(output_dir / f"{stem}_setup_profile.txt"),
            "top_functions_by_cumulative_time": setup_top,
        },
        "run_profile": {
            "file": str(output_dir / f"{stem}_run.prof"),
            "text_report": str(output_dir / f"{stem}_run_profile.txt"),
            "top_functions_by_cumulative_time": run_top,
        },
    }
    json_path = output_dir / f"{stem}_profile.json"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"{population} pedestrians: evacuated {summary['evacuated']}/"
        f"{population} in {summary['steps']} steps; setup and run profiles: "
        f"{output_dir / f'{stem}_setup_profile.txt'}, "
        f"{output_dir / f'{stem}_run_profile.txt'}"
    )
    return report


def main() -> int:
    args = parse_args()
    if not args.populations or any(population < 1 for population in args.populations):
        raise ValueError("Population values must be positive.")
    if args.max_steps < 1 or args.top_functions < 1:
        raise ValueError("Maximum steps and top-function count must be positive.")

    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    warm_up(scenario, args.seed, args.max_steps)
    reports = [
        profile_one(
            scenario,
            population,
            args.seed,
            args.max_steps,
            args.top_functions,
            output_dir,
        )
        for population in dict.fromkeys(args.populations)
    ]
    combined_path = output_dir / "profile_summary.json"
    combined_path.write_text(
        json.dumps(
            {
                "project": "FloodStride",
                "scenario": str(scenario),
                "warmup": "One-person serial run excluded from all profiles.",
                "profiles": reports,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Combined profile summary: {combined_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
