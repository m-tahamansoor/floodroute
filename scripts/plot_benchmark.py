"""Create a runtime and speedup chart from a FloodStride benchmark report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "results" / "benchmark" / "benchmark_summary.json"
MODE_COLORS = {
    "serial": "#64748b",
    "openmp": "#16a34a",
    "cuda": "#2563eb",
    "mpi": "#ea580c",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot medians from scripts/benchmark.py output."
    )
    parser.add_argument("report", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_path = args.report.resolve()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    rows = report["medians"]
    if not rows or not any(row["mode"] == "serial" for row in rows):
        raise ValueError("The report must include serial and at least one mode.")

    output = (
        args.output.resolve()
        if args.output is not None
        else report_path.parent / "comparison_dashboard.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    mode_order = ("serial", "openmp", "cuda", "mpi")
    rows = sorted(rows, key=lambda row: mode_order.index(row["mode"]))
    labels = []
    for row in rows:
        mode = row["mode"]
        if mode == "openmp":
            workers = row.get("workers", report.get("openmp_threads"))
            labels.append(f"OpenMP\n{workers} threads")
        elif mode == "mpi":
            ranks = row.get("workers", report.get("mpi_ranks"))
            labels.append(f"MPI\n{ranks} local ranks")
        elif mode == "cuda":
            device = row.get("gpu", "GPU")
            if "RTX 3070 Ti" in device:
                device_label = "RTX 3070 Ti"
            else:
                device_label = "GPU"
            labels.append(f"CUDA\n{device_label}")
        else:
            labels.append("Serial\nreference")

    positions = np.arange(len(rows))
    width = 0.36
    colors = [MODE_COLORS[row["mode"]] for row in rows]
    fig, (runtime_ax, speedup_ax) = plt.subplots(1, 2, figsize=(13, 5.4))
    fig.suptitle("FloodStride — execution mode comparison", fontsize=16, weight="bold")

    simulation = [row["median_simulation_seconds"] for row in rows]
    end_to_end = [row["median_end_to_end_seconds"] for row in rows]
    bars_run = runtime_ax.bar(
        positions - width / 2, simulation, width, color=colors, alpha=0.92,
        label="Simulation only"
    )
    bars_total = runtime_ax.bar(
        positions + width / 2, end_to_end, width, color=colors, alpha=0.42,
        hatch="///", edgecolor=colors, label="Setup + simulation"
    )
    runtime_ax.set_title("Median runtime (seconds)")
    runtime_ax.set_ylabel("Seconds; lower is faster")
    runtime_ax.set_xticks(positions, labels)
    runtime_ax.tick_params(axis="x", labelsize=9)
    runtime_ax.grid(axis="y", alpha=0.25)
    runtime_ax.legend(frameon=False, fontsize=9)
    for bars in (bars_run, bars_total):
        runtime_ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)

    simulation_speedup = [row["speedup_vs_serial"] for row in rows]
    total_speedup = [row["end_to_end_speedup_vs_serial"] for row in rows]
    bars_sim_speed = speedup_ax.bar(
        positions - width / 2, simulation_speedup, width, color=colors,
        label="Simulation only"
    )
    bars_total_speed = speedup_ax.bar(
        positions + width / 2, total_speedup, width, color=colors, alpha=0.42,
        hatch="///", edgecolor=colors, label="Setup + simulation"
    )
    speedup_ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2)
    speedup_ax.set_title("Speedup relative to serial")
    speedup_ax.set_ylabel("Serial time ÷ mode time; above 1 is faster")
    speedup_ax.set_xticks(positions, labels)
    speedup_ax.tick_params(axis="x", labelsize=9)
    speedup_ax.set_ylim(bottom=0)
    speedup_ax.grid(axis="y", alpha=0.25)
    speedup_ax.legend(frameon=False, fontsize=9)
    for bars in (bars_sim_speed, bars_total_speed):
        speedup_ax.bar_label(bars, fmt="%.2f×", padding=2, fontsize=8)

    population = report.get("population_override") or rows[0]["population"]
    routing_policy = report.get("routing_policy", "static")
    gpu_names = sorted({row["gpu"] for row in rows if row.get("gpu")})
    gpu_note = f"GPU: {', '.join(gpu_names)}  •  " if gpu_names else ""
    detail = (
        f"{Path(report['scenario_file']).name}  •  {gpu_note}"
        f"{population:,} pedestrians  •  seed {report['seed']}  •  "
        f"routing {routing_policy}  •  "
        f"{report['repeats']} repeats  •  "
        f"OpenMP {report['openmp_threads']} threads  •  "
        f"MPI {report['mpi_ranks']} local ranks"
    )
    fig.text(0.5, 0.015, detail, ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"Dashboard: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
