"""Collect diagnostic per-rank profiles and communication counters for FloodStride."""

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

from mpi4py import MPI


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENARIO = ROOT / "scenarios" / "heavy_flood_crowded.json"
sys.path.insert(0, str(ROOT / "src"))

from floodstride.roadmap import RoadMap
from floodstride.simulation import EvacuationSimulation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Profile each local MPI rank and record communication diagnostics. "
            "Use benchmark.py for uninstrumented performance measurements."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--top-functions", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "mpi-profiles")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.population is not None and args.population < 1:
        raise ValueError("Population must be positive.")
    if args.max_steps < 1 or args.top_functions < 1:
        raise ValueError("Maximum steps and top-function count must be positive.")
    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    setup_started = perf_counter()
    simulation = EvacuationSimulation(
        road_map=RoadMap.load(scenario),
        population=args.population,
        seed=args.seed,
        max_steps=args.max_steps,
        mode="mpi",
        mpi_comm=comm,
    )
    setup_seconds_local = perf_counter() - setup_started

    profiler = cProfile.Profile()
    run_started = perf_counter()
    profiler.enable()
    try:
        history = simulation.run()
    finally:
        profiler.disable()
    run_seconds_local = perf_counter() - run_started

    setup_seconds = comm.allreduce(setup_seconds_local, op=MPI.MAX)
    run_seconds = comm.allreduce(run_seconds_local, op=MPI.MAX)
    summary = simulation.summary(history, run_seconds)
    history_json = json.dumps(
        history, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    history_sha256 = hashlib.sha256(history_json).hexdigest()

    stem = f"{scenario.stem}_{simulation.population}_ranks{size}_rank{rank}"
    profile_path = output_dir / f"{stem}.prof"
    text_path = output_dir / f"{stem}_profile.txt"
    json_path = output_dir / f"{stem}_profile.json"
    profiler.dump_stats(profile_path)
    stats = pstats.Stats(profiler).strip_dirs().sort_stats(pstats.SortKey.CUMULATIVE)
    text_stream = StringIO()
    stats.stream = text_stream
    stats.print_stats(args.top_functions)
    text_path.write_text(text_stream.getvalue(), encoding="utf-8")
    ordered = sorted(stats.stats.items(), key=lambda item: item[1][3], reverse=True)
    top_rows = []
    for (filename, line, function), (_, calls, own, cumulative, _) in ordered[
        : args.top_functions
    ]:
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

    rank_stats = dict(summary["mpi"])
    report = {
        "project": "FloodStride",
        "scenario_file": str(scenario),
        "population": simulation.population,
        "seed": simulation.seed,
        "mode": "mpi",
        "rank": rank,
        "ranks": size,
        "steps": summary["steps"],
        "evacuated": summary["evacuated"],
        "remaining": summary["remaining"],
        "complete": summary["complete"],
        "history_sha256": history_sha256,
        "setup_seconds_diagnostic_only": round(setup_seconds, 6),
        "run_seconds_diagnostic_only": round(run_seconds, 6),
        "mpi_stats_for_this_rank": rank_stats,
        "timing_note": (
            "cProfile adds overhead. Per-rank elapsed and communication times "
            "are diagnostic; use benchmark.py for performance claims."
        ),
        "profile_file": str(profile_path),
        "text_report": str(text_path),
        "top_functions_by_cumulative_time": top_rows,
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    comm.Barrier()

    if rank == 0:
        rank_reports = [
            json.loads(
                (output_dir / f"{scenario.stem}_{simulation.population}_ranks{size}_rank{r}_profile.json").read_text(encoding="utf-8")
            )
            for r in range(size)
        ]
        summary_path = output_dir / f"{scenario.stem}_{simulation.population}_ranks{size}_mpi_profile_summary.json"
        summary_path.write_text(
            json.dumps(
                {
                    "project": "FloodStride",
                    "scenario": str(scenario),
                    "population": simulation.population,
                    "ranks": size,
                    "warmup": "No JIT warmup is required for the MPI backend.",
                    "per_rank_profiles": rank_reports,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"MPI profile: {simulation.population} people, {size} local ranks; "
            f"summary {summary_path}"
        )
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
