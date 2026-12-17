"""Run a one-laptop scaling sweep over population, OpenMP threads, and MPI ranks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "scripts" / "benchmark.py"
DEFAULT_SCENARIO = ROOT / "scenarios" / "heavy_flood_crowded.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare backend scaling on one computer. Each configuration is "
            "checked against a serial run with the same inputs."
        )
    )
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--populations", nargs="+", type=int, default=[400, 2000, 8000])
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--ranks", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--routing-policy", choices=("static", "congestion"), default="static"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scaling-sweep")
    return parser.parse_args()


def run_configuration(
    mode: str,
    workers: int,
    population: int,
    scenario: Path,
    routing_policy: str,
    repeats: int,
    output: Path,
) -> dict:
    """Run serial beside one backend configuration and return its medians."""
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(BENCHMARK),
        "--scenario",
        str(scenario),
        "--population",
        str(population),
        "--repeats",
        str(repeats),
        "--threads",
        str(workers if mode == "openmp" else 4),
        "--ranks",
        str(workers if mode == "mpi" else 2),
        "--routing-policy",
        routing_policy,
        "--modes",
        "serial",
        mode,
        "--output",
        str(output),
    ]
    print(
        f"\n=== {population} people | {mode} | {workers} worker(s) | "
        f"routing {routing_policy} | {repeats} repeats ===",
        flush=True,
    )
    subprocess.run(command, cwd=ROOT, check=True)
    report_path = output / "benchmark_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summaries = {row["mode"]: row for row in report["medians"]}
    result = summaries[mode].copy()
    result.update(
        {
            "scenario": scenario.name,
            "population": population,
            "workers": workers,
            "repeats": repeats,
            "routing_policy": routing_policy,
            "seed": report["seed"],
            "serial_median_simulation_seconds": summaries["serial"][
                "median_simulation_seconds"
            ],
            "serial_median_end_to_end_seconds": summaries["serial"][
                "median_end_to_end_seconds"
            ],
            "details_folder": str(output),
        }
    )
    return result


def main() -> int:
    args = parse_args()
    if args.repeats < 1:
        raise ValueError("Repeat count must be positive.")
    if any(count < 1 for count in (*args.populations, *args.threads, *args.ranks)):
        raise ValueError("Population, thread, and rank counts must be positive.")

    scenario = args.scenario.resolve()
    if not scenario.is_file():
        raise FileNotFoundError(f"Scenario does not exist: {scenario}")
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    configurations: list[tuple[str, int]] = []
    configurations.extend(("openmp", workers) for workers in dict.fromkeys(args.threads))
    configurations.append(("cuda", 1))
    configurations.extend(("mpi", ranks) for ranks in dict.fromkeys(args.ranks))

    results: list[dict] = []
    for population in dict.fromkeys(args.populations):
        for mode, workers in configurations:
            label = f"pop_{population}_{args.routing_policy}_{mode}_{workers}"
            config_dir = output_root / label
            results.append(
                run_configuration(
                    mode,
                    workers,
                    population,
                    scenario,
                    args.routing_policy,
                    args.repeats,
                    config_dir,
                )
            )

    fields = [
        "scenario",
        "population",
        "seed",
        "mode",
        "workers",
        "repeats",
        "routing_policy",
        "steps",
        "median_simulation_seconds",
        "median_end_to_end_seconds",
        "median_setup_seconds",
        "speedup_vs_serial",
        "end_to_end_speedup_vs_serial",
        "all_histories_match_serial",
        "median_kernel_seconds",
        "median_host_to_device_seconds",
        "median_device_to_host_seconds",
        "median_communication_seconds",
        "median_host_to_device_bytes",
        "median_device_to_host_bytes",
        "gpu",
        "serial_median_simulation_seconds",
        "serial_median_end_to_end_seconds",
        "details_folder",
    ]
    csv_path = output_root / "scaling_medians.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    report_path = output_root / "scaling_summary.json"
    report_path.write_text(
        json.dumps(
            {
                "project": "FloodStride",
                "scenario": str(scenario),
                "populations": list(dict.fromkeys(args.populations)),
                "openmp_threads": list(dict.fromkeys(args.threads)),
                "mpi_ranks": list(dict.fromkeys(args.ranks)),
                "repeats": args.repeats,
                "seed": results[0]["seed"],
                "routing_policy": args.routing_policy,
                "machine_scope": "one laptop; MPI ranks share its local memory and processors",
                "results": results,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nScaling medians: {csv_path}")
    print(f"Full scaling report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
