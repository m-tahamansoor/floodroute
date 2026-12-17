"""Run repeatable FloodStride backend comparisons and check correctness."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_project.py"
DEFAULT_SCENARIO = ROOT / "scenarios" / "heavy_flood_crowded.json"
MODES = ("serial", "openmp", "cuda", "mpi")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Repeat FloodStride runs and compare their output with serial."
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument(
        "--routing-policy", choices=("static", "congestion"), default="static"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(*MODES, "all"),
        default=["all"],
        help="Modes to compare; serial is always required as the reference.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "benchmark",
        help="Folder for per-run results and benchmark summaries.",
    )
    return parser.parse_args()


def mpi_launcher() -> str:
    """Find the environment's MPI launcher on Windows or Unix-like systems."""
    candidates = (
        ROOT / ".venv" / "Library" / "bin" / "mpiexec.exe",
        ROOT / ".venv" / "bin" / "mpiexec",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    launcher = shutil.which("mpiexec")
    if launcher:
        return launcher
    raise FileNotFoundError("MPI mode needs mpiexec on PATH or inside .venv.")


def command_for(
    mode: str,
    scenario: Path,
    output: Path,
    args: argparse.Namespace,
) -> list[str]:
    runner = [
        sys.executable,
        str(RUNNER),
        "--mode",
        mode,
        "--scenario",
        str(scenario),
        "--output",
        str(output),
        "--routing-policy",
        args.routing_policy,
    ]
    if args.population is not None:
        runner.extend(("--population", str(args.population)))
    if args.seed is not None:
        runner.extend(("--seed", str(args.seed)))
    if mode == "openmp":
        runner.extend(("--threads", str(args.threads)))
    if mode == "mpi":
        return [mpi_launcher(), "-n", str(args.ranks), *runner]
    return runner


def median_of(records: list[dict[str, Any]], key: str) -> float:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return round(statistics.median(values), 6) if values else 0.0


def main() -> int:
    args = parse_args()
    if args.repeats < 1 or args.threads < 1 or args.ranks < 1:
        raise ValueError("Repeats, thread count, and rank count must be positive.")
    modes = list(MODES) if "all" in args.modes else list(dict.fromkeys(args.modes))
    if "serial" not in modes:
        raise ValueError("Include serial so other modes have a correctness reference.")

    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    records_by_mode: dict[str, list[dict[str, Any]]] = {}
    serial_history_digest: str | None = None
    serial_median: float | None = None
    serial_end_to_end_median: float | None = None

    for mode in modes:
        mode_records: list[dict[str, Any]] = []
        for repetition in range(1, args.repeats + 1):
            run_dir = output_root / "samples" / f"{mode}_{repetition:02d}"
            command = command_for(mode, scenario, run_dir, args)
            print(f"[{mode} {repetition}/{args.repeats}] Starting", flush=True)
            started = perf_counter()
            subprocess.run(command, cwd=ROOT, env=os.environ.copy(), check=True)
            subprocess_seconds = perf_counter() - started

            summary_path = run_dir / f"{scenario.stem}_{mode}_summary.json"
            history_path = run_dir / f"{scenario.stem}_{mode}_history.csv"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            history_digest = hashlib.sha256(history_path.read_bytes()).hexdigest()
            if mode == "serial" and repetition == 1:
                serial_history_digest = history_digest
            matches_serial = history_digest == serial_history_digest
            if mode != "serial" and not matches_serial:
                raise RuntimeError(
                    f"{mode} repetition {repetition} step history differs from serial."
                )

            record = {
                "mode": mode,
                "routing_policy": summary["routing_policy"],
                "repetition": repetition,
                "seed": summary["seed"],
                "population": summary["population"],
                "steps": summary["steps"],
                "evacuated": summary["evacuated"],
                "mean_exposure": summary["mean_exposure"],
                "congestion_rerouted_entries": summary[
                    "congestion_rerouted_entries"
                ],
                "mean_congestion_pressure": summary["mean_congestion_pressure"],
                "max_congestion_pressure": summary["max_congestion_pressure"],
                "routing_update_seconds": summary["routing_update_seconds"],
                "routing_update_count": summary["routing_update_count"],
                "simulation_seconds": summary["wall_clock_seconds"],
                "end_to_end_seconds": summary["end_to_end_seconds"],
                "setup_seconds": summary["setup_seconds"],
                "launcher_wall_seconds": round(subprocess_seconds, 6),
                "history_sha256": history_digest,
                "matches_serial": matches_serial,
            }
            for section in ("gpu", "mpi"):
                for key, value in summary.get(section, {}).items():
                    if section == "mpi" and key == "rank_agent_counts":
                        record["mpi_rank_agent_counts"] = ",".join(
                            str(count) for count in value
                        )
                        continue
                    if isinstance(value, (int, float, str)):
                        record[f"{section}_{key}"] = value
            if mode == "openmp":
                record["threads"] = summary["threads"]
            if mode == "mpi":
                record["ranks"] = summary["mpi"]["ranks"]
            mode_records.append(record)
            print(
                f"[{mode} {repetition}/{args.repeats}] "
                f"{record['simulation_seconds']:.3f}s simulation, "
                f"{record['end_to_end_seconds']:.3f}s end-to-end, "
                f"serial match={matches_serial}",
                flush=True,
            )

        records_by_mode[mode] = mode_records
        if mode == "serial":
            serial_median = median_of(mode_records, "simulation_seconds")
            serial_end_to_end_median = median_of(mode_records, "end_to_end_seconds")

    all_runs = [record for mode in modes for record in records_by_mode[mode]]
    run_columns = sorted({key for record in all_runs for key in record})
    with (output_root / "benchmark_runs.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=run_columns)
        writer.writeheader()
        writer.writerows(all_runs)

    median_rows: list[dict[str, Any]] = []
    for mode, mode_records in records_by_mode.items():
        simulation_median = median_of(mode_records, "simulation_seconds")
        end_to_end_median = median_of(mode_records, "end_to_end_seconds")
        row = {
            "mode": mode,
            "routing_policy": args.routing_policy,
            "repeats": len(mode_records),
            "population": mode_records[0]["population"],
            "steps": mode_records[0]["steps"],
            "median_congestion_rerouted_entries": median_of(
                mode_records, "congestion_rerouted_entries"
            ),
            "median_mean_congestion_pressure": median_of(
                mode_records, "mean_congestion_pressure"
            ),
            "median_max_congestion_pressure": median_of(
                mode_records, "max_congestion_pressure"
            ),
            "median_routing_update_seconds": median_of(
                mode_records, "routing_update_seconds"
            ),
            "median_routing_update_count": median_of(
                mode_records, "routing_update_count"
            ),
            "median_simulation_seconds": simulation_median,
            "median_end_to_end_seconds": end_to_end_median,
            "median_setup_seconds": median_of(mode_records, "setup_seconds"),
            "speedup_vs_serial": (
                round(serial_median / simulation_median, 4)
                if serial_median and simulation_median
                else 1.0
            ),
            "end_to_end_speedup_vs_serial": (
                round(serial_end_to_end_median / end_to_end_median, 4)
                if serial_end_to_end_median and end_to_end_median
                else 1.0
            ),
            "all_histories_match_serial": all(
                record["matches_serial"] for record in mode_records
            ),
        }
        if mode == "openmp":
            row["workers"] = args.threads
        elif mode == "mpi":
            row["workers"] = args.ranks
            row["median_communication_seconds"] = median_of(
                mode_records, "mpi_communication_seconds"
            )
        elif mode == "cuda":
            row["gpu"] = mode_records[0].get("gpu_device", "unknown")
            row["median_kernel_seconds"] = median_of(
                mode_records, "gpu_kernel_seconds"
            )
            row["median_host_to_device_seconds"] = median_of(
                mode_records, "gpu_host_to_device_seconds"
            )
            row["median_device_to_host_seconds"] = median_of(
                mode_records, "gpu_device_to_host_seconds"
            )
            row["median_host_to_device_bytes"] = median_of(
                mode_records, "gpu_host_to_device_bytes"
            )
            row["median_device_to_host_bytes"] = median_of(
                mode_records, "gpu_device_to_host_bytes"
            )
        median_rows.append(row)

    median_columns = sorted({key for row in median_rows for key in row})
    with (output_root / "benchmark_medians.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=median_columns)
        writer.writeheader()
        writer.writerows(median_rows)

    report = {
        "project": "FloodStride",
        "scenario_file": str(scenario),
        "routing_policy": args.routing_policy,
        "seed": all_runs[0]["seed"],
        "population_override": args.population,
        "repeats": args.repeats,
        "modes": modes,
        "openmp_threads": args.threads,
        "mpi_ranks": args.ranks,
        "history_comparison": "SHA-256 of every mode's per-step CSV against serial",
        "medians": median_rows,
        "runs": all_runs,
    }
    report_path = output_root / "benchmark_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nMedian comparison: {output_root / 'benchmark_medians.csv'}")
    print(f"Detailed run data: {output_root / 'benchmark_runs.csv'}")
    print(f"Full report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
