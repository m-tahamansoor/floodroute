"""Validate and plot the Phase 7 single-laptop scaling sweep."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "results" / "phase7-static-sweep" / "scaling_summary.json"
DEFAULT_DASHBOARD = ROOT / "docs" / "assets" / "scaling_dashboard.png"
DEFAULT_COSTS = ROOT / "docs" / "assets" / "scaling_costs.png"
REQUIRED_POPULATIONS = [400, 2000, 8000]
REQUIRED_WORKERS = [1, 2, 4]
REQUIRED_REPEATS = 5


def read_and_validate(path: Path) -> dict:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("project") != "FloodStride":
        raise ValueError("Report is not a FloodStride scaling summary.")
    if report.get("routing_policy") != "static":
        raise ValueError("The Phase 7 scaling charts require static routing.")

    populations = report.get("populations", [])
    threads = report.get("openmp_threads", [])
    ranks = report.get("mpi_ranks", [])
    repeats = report.get("repeats")
    if populations != REQUIRED_POPULATIONS or threads != REQUIRED_WORKERS or ranks != REQUIRED_WORKERS:
        raise ValueError("Phase 7 requires populations 400/2,000/8,000 and worker counts 1/2/4.")
    if report.get("seed") != 7 or Path(report.get("scenario", "")).name != "heavy_flood_crowded.json":
        raise ValueError("Phase 7 charts require the recorded crowded scenario with seed 7.")
    if repeats != REQUIRED_REPEATS:
        raise ValueError(f"Phase 7 charts require exactly {REQUIRED_REPEATS} repeats.")
    if not populations or not threads or not ranks or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Report must declare populations, workers, and repeats.")

    rows = report.get("results", [])
    expected = {
        (population, mode, worker)
        for population in populations
        for mode, workers in (("openmp", threads), ("cuda", [1]), ("mpi", ranks))
        for worker in workers
    }
    actual = [(r.get("population"), r.get("mode"), r.get("workers")) for r in rows]
    if len(actual) != len(set(actual)):
        raise ValueError("Report contains duplicate backend/population/worker rows.")
    if set(actual) != expected:
        missing = sorted(expected - set(actual))
        extra = sorted(set(actual) - expected)
        raise ValueError(f"Incomplete scaling matrix; missing={missing}, extra={extra}")

    for row in rows:
        if row.get("routing_policy") != "static" or row.get("repeats") != repeats:
            raise ValueError("A row does not match the declared routing policy/repeats.")
        if not row.get("all_histories_match_serial"):
            raise ValueError("Refusing to plot a run that differs from serial history.")
        for key in (
            "median_simulation_seconds", "median_end_to_end_seconds",
            "serial_median_simulation_seconds", "serial_median_end_to_end_seconds",
        ):
            value = row.get(key)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Missing or invalid {key} in {row.get('mode')} row.")
        if row["mode"] == "cuda":
            for key in (
                "median_kernel_seconds", "median_host_to_device_seconds",
                "median_device_to_host_seconds", "median_host_to_device_bytes",
                "median_device_to_host_bytes",
            ):
                value = row.get(key)
                if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Missing or invalid CUDA cost metric {key}.")
        if row["mode"] == "mpi":
            value = row.get("median_communication_seconds")
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Missing or invalid MPI communication time.")
    return report


def label(row: dict) -> str:
    if row["mode"] == "cuda":
        return "CUDA"
    return f"{row['mode'].upper()} {row['workers']}"


def make_dashboard(report: dict, output: Path) -> None:
    populations = report["populations"]
    rows = report["results"]
    lookup = {(r["population"], r["mode"], r["workers"]): r for r in rows}
    series = [("serial", 1, "Serial")]
    series += [("openmp", w, f"OpenMP {w} threads") for w in report["openmp_threads"]]
    series += [("cuda", 1, "CUDA")]
    series += [("mpi", w, f"MPI {w} ranks") for w in report["mpi_ranks"]]
    colors = {"serial": "#555555", "openmp": "#2878b5", "cuda": "#e1812c", "mpi": "#3a923a"}
    markers = ["o", "s", "^", "D", "v", "P", "X", "<", ">"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    panels = [
        ("median_simulation_seconds", "Simulation time (seconds)", False),
        ("median_end_to_end_seconds", "End-to-end time (seconds)", False),
        ("speedup_vs_serial", "Simulation speedup vs paired serial", True),
        ("end_to_end_speedup_vs_serial", "End-to-end speedup vs paired serial", True),
    ]
    for ax, (metric, title, is_speedup) in zip(axes.flat, panels):
        for index, (mode, worker, series_name) in enumerate(series):
            values = []
            for population in populations:
                if mode == "serial":
                    matching = [r for r in rows if r["population"] == population]
                    field = "serial_median_simulation_seconds" if metric in ("median_simulation_seconds", "speedup_vs_serial") else "serial_median_end_to_end_seconds"
                    value = float(np.median([r[field] for r in matching]))
                    if is_speedup:
                        value = 1.0
                else:
                    row = lookup[(population, mode, worker)]
                    value = float(row[metric])
                values.append(value)
            ax.plot(populations, values, marker=markers[index % len(markers)],
                    color=colors[mode], linestyle="--" if mode == "serial" else "-",
                    linewidth=2 if mode == "serial" else 1.6, label=series_name)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_xlabel("Pedestrians")
        ax.set_xticks(populations, [f"{p:,}" for p in populations])
        ax.grid(True, alpha=0.25)
        if is_speedup:
            ax.axhline(1.0, color="#777777", linewidth=1, linestyle=":")
            ax.set_ylabel("× faster than serial")
            ax.set_ylim(bottom=0)
        else:
            ax.set_yscale("log")
            ax.set_ylabel("Seconds (log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    scenario = Path(report["scenario"]).name
    fig.suptitle(
        f"FloodStride scaling · static routing · {scenario} · seed {report['seed']} · {report['repeats']} repeats",
        fontsize=14, weight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_costs(report: dict, output: Path) -> None:
    populations = report["populations"]
    rows = report["results"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4), constrained_layout=True)
    mpi_rows = [r for r in rows if r["mode"] == "mpi"]
    for worker in report["mpi_ranks"]:
        values = [next(r["median_communication_seconds"] for r in mpi_rows if r["population"] == p and r["workers"] == worker) for p in populations]
        axes[0].plot(populations, values, marker="o", label=f"{worker} rank(s)")
    axes[0].set_title("MPI communication", weight="bold")
    axes[0].set_ylabel("Median communication seconds")
    axes[0].set_xlabel("Pedestrians")
    axes[0].set_xticks(populations, [f"{p:,}" for p in populations])
    axes[0].legend(frameon=False)
    axes[0].grid(True, alpha=0.25)

    cuda_rows = [next(r for r in rows if r["mode"] == "cuda" and r["population"] == p) for p in populations]
    x = np.arange(len(populations))
    width = 0.24
    costs = [
        ("median_kernel_seconds", "Kernel", "#2878b5"),
        ("median_host_to_device_seconds", "Host → GPU", "#e1812c"),
        ("median_device_to_host_seconds", "GPU → host", "#3a923a"),
    ]
    for i, (key, name, color) in enumerate(costs):
        axes[1].bar(x + (i - 1) * width, [r[key] for r in cuda_rows], width, label=name, color=color)
    axes[1].set_title("CUDA measured stage costs", weight="bold")
    axes[1].set_ylabel("Median seconds")
    axes[1].set_xticks(x, [f"{p:,}" for p in populations])
    axes[1].set_xlabel("Pedestrians")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar(x - width / 2, [r["median_host_to_device_bytes"] / 1_000_000 for r in cuda_rows], width, label="Host → GPU", color="#e1812c")
    axes[2].bar(x + width / 2, [r["median_device_to_host_bytes"] / 1_000_000 for r in cuda_rows], width, label="GPU → host", color="#3a923a")
    axes[2].set_title("CUDA transfer volume", weight="bold")
    axes[2].set_ylabel("Median megabytes")
    axes[2].set_xticks(x, [f"{p:,}" for p in populations])
    axes[2].set_xlabel("Pedestrians")
    axes[2].legend(frameon=False)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"Measured parallel overhead · {Path(report['scenario']).name} · seed {report['seed']} · {report['repeats']} repeats",
        fontsize=13, weight="bold",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dashboard", type=Path, default=DEFAULT_DASHBOARD)
    parser.add_argument("--costs", type=Path, default=DEFAULT_COSTS)
    args = parser.parse_args()
    report = read_and_validate(args.report.resolve())
    make_dashboard(report, args.dashboard.resolve())
    make_costs(report, args.costs.resolve())
    print(f"Scaling dashboard: {args.dashboard.resolve()}")
    print(f"Measured overhead chart: {args.costs.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
