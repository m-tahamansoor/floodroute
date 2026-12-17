"""Export sanitized platform results and compare the Windows/Ubuntu sweeps."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt

from plot_scaling import read_and_validate


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "docs" / "data"
REPORT_PATH = ROOT / "docs" / "PHASE8_CROSS_PLATFORM_REPORT.md"
CHART_PATH = ROOT / "docs" / "assets" / "platform_comparison.png"
CSV_PATH = DATA_DIR / "platform_timing_comparison.csv"
PROJECT_PLAN_PATH = ROOT / "docs" / "PROJECT_PLAN.md"
README_PATH = ROOT / "README.md"
WORKERS = {"openmp": (1, 2, 4), "cuda": (1,), "mpi": (1, 2, 4)}
COLORS = {"openmp": "#2878b5", "cuda": "#e1812c", "mpi": "#3a923a"}
MARKERS = {1: "s", 2: "o", 4: "^"}


def validate_environment(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = ("os", "python", "cpu", "gpus", "mpi_library", "packages")
    if any(key not in data for key in required):
        raise ValueError(f"Environment record is missing required metadata: {path}")
    if data["os"].get("system") not in {"Windows", "Linux"}:
        raise ValueError(f"Expected Windows or Linux metadata in {path}")
    if not data["gpus"] or any(not gpu.get("name") for gpu in data["gpus"]):
        raise ValueError(f"No NVIDIA GPU was recorded in {path}")
    if not data.get("mpi_library") or str(data["mpi_library"]).startswith("unavailable:"):
        raise ValueError(f"MPI library metadata is missing in {path}")
    data["mpi_library"] = str(data["mpi_library"]).replace("\x00", "").strip()
    return data


def sanitize_summary(report: dict) -> dict:
    clean = dict(report)
    clean["scenario"] = "scenarios/heavy_flood_crowded.json"
    clean["machine_scope"] = "one laptop; MPI ranks are local processes"
    clean["results"] = [dict(row, details_folder=None) for row in report["results"]]
    return clean


def export_data(platform_name: str, summary_path: Path, environment_path: Path) -> None:
    report = read_and_validate(summary_path.resolve())
    env = validate_environment(environment_path.resolve())
    expected_os = "Windows" if platform_name == "windows" else "Linux"
    if env["os"]["system"] != expected_os:
        raise ValueError(
            f"Asked to export {platform_name}, but metadata records {env['os']['system']}"
        )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / f"{platform_name}_scaling_summary.json").write_text(
        json.dumps(sanitize_summary(report), indent=2) + "\n", encoding="utf-8"
    )
    (DATA_DIR / f"{platform_name}_environment.json").write_text(
        json.dumps(env, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Exported sanitized {platform_name} summary and environment to {DATA_DIR}")


def load_platform(platform_name: str) -> tuple[dict, dict]:
    summary_path = DATA_DIR / f"{platform_name}_scaling_summary.json"
    environment_path = DATA_DIR / f"{platform_name}_environment.json"
    report = read_and_validate(summary_path)
    env = validate_environment(environment_path)
    return report, env


def row_map(report: dict) -> dict[tuple[int, str, int], dict]:
    return {
        (row["population"], row["mode"], row["workers"]): row
        for row in report["results"]
    }


def linux_runtime_label(environment: dict) -> str:
    os_data = environment["os"]
    distribution = os_data.get("distribution", {})
    name = distribution.get("pretty_name") or distribution.get("name") or "Linux"
    kernel = f"{os_data.get('release', '')} {os_data.get('platform', '')}".lower()
    if "microsoft-standard-wsl" in kernel or "wsl2" in kernel:
        return f"{name} under WSL2"
    return f"{name} native Linux"


def verify_pair(windows: dict, ubuntu: dict) -> list[tuple[dict, dict]]:
    for field in ("populations", "openmp_threads", "mpi_ranks", "repeats", "seed", "routing_policy"):
        if windows.get(field) != ubuntu.get(field):
            raise ValueError(f"Windows and Ubuntu reports disagree on {field}.")
    if Path(windows["scenario"]).name != Path(ubuntu["scenario"]).name:
        raise ValueError("Windows and Ubuntu reports use different scenarios.")
    wm, um = row_map(windows), row_map(ubuntu)
    if set(wm) != set(um) or len(wm) != 21:
        raise ValueError("Windows and Ubuntu reports do not contain the exact same 21-row matrix.")
    pairs = []
    for key in sorted(wm):
        wrow, urow = wm[key], um[key]
        if wrow["steps"] != urow["steps"]:
            raise ValueError(f"Evacuation step count differs across OS for {key}: {wrow['steps']} vs {urow['steps']}.")
        pairs.append((wrow, urow))
    return pairs


def make_chart(pairs: list[tuple[dict, dict]], report: dict, ubuntu_env: dict) -> None:
    populations = report["populations"]
    lookup = {
        (w["population"], w["mode"], w["workers"]): (w, u) for w, u in pairs
    }
    series = [(mode, worker, f"{mode.upper()} {worker}" if mode != "cuda" else "CUDA")
              for mode, counts in WORKERS.items() for worker in counts]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    for ax, metric, title in (
        (axes[0], "median_simulation_seconds", "Simulation-time ratio"),
        (axes[1], "median_end_to_end_seconds", "End-to-end-time ratio"),
    ):
        for mode, worker, label in series:
            ratios = []
            for population in populations:
                wrow, urow = lookup[(population, mode, worker)]
                ratios.append(urow[metric] / wrow[metric])
            ax.plot(populations, ratios, color=COLORS[mode], marker=MARKERS[worker],
                    label=label, linewidth=1.7)
        ax.axhline(1.0, color="#555555", linestyle="--", linewidth=1.2)
        ax.set_yscale("log")
        ax.set_xticks(populations, [f"{n:,}" for n in populations])
        ax.set_xlabel("Pedestrians")
        ax.set_ylabel("Ubuntu / Windows time (log scale)")
        ax.set_title(title, weight="bold")
        ax.grid(True, which="both", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(
        f"FloodStride Windows vs {linux_runtime_label(ubuntu_env)} · {Path(report['scenario']).name} · seed {report['seed']} · {report['repeats']} repeats",
        fontsize=13, weight="bold",
    )
    CHART_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(CHART_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)


def environment_table(windows: dict, ubuntu: dict) -> str:
    def value(env: dict, key: str) -> str:
        if key == "OS":
            distribution = env["os"].get("distribution", {})
            name = distribution.get("pretty_name") or distribution.get("name")
            if env["os"].get("system") == "Linux":
                return f"{name}; kernel {env['os']['release']}"
            return f"{name} {distribution.get('version', '')}; build {env['os']['version']}"
        if key == "Python":
            return f"{env['python']['implementation']} {env['python']['version']}"
        if key == "CPU":
            cpu = env["cpu"]
            return f"{cpu['model']}; {cpu['architecture']}; {cpu['logical_processors']} logical processors"
        if key == "GPU":
            return "; ".join(f"{x['name']} (driver {x['driver']}, {x['memory']})" for x in env["gpus"])
        if key == "MPI":
            return str(env["mpi_library"])
        return "; ".join(f"{k} {v or 'unavailable'}" for k, v in env["packages"].items())

    lines = ["| Item | Windows | Ubuntu |", "|---|---|---|"]
    for key in ("OS", "Python", "CPU", "GPU", "MPI", "Packages"):
        lines.append(f"| {key} | {value(windows, key)} | {value(ubuntu, key)} |")
    return "\n".join(lines)


def write_comparison(windows: dict, ubuntu: dict, windows_env: dict, ubuntu_env: dict,
                     pairs: list[tuple[dict, dict]]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "population", "mode", "workers", "steps",
        "windows_simulation_seconds", "ubuntu_simulation_seconds", "simulation_ubuntu_over_windows",
        "windows_end_to_end_seconds", "ubuntu_end_to_end_seconds", "end_to_end_ubuntu_over_windows",
        "windows_simulation_speedup", "ubuntu_simulation_speedup",
        "windows_end_to_end_speedup", "ubuntu_end_to_end_speedup",
        "windows_mpi_communication_seconds", "ubuntu_mpi_communication_seconds",
        "windows_cuda_kernel_seconds", "ubuntu_cuda_kernel_seconds",
        "windows_cuda_host_to_device_seconds", "ubuntu_cuda_host_to_device_seconds",
        "windows_cuda_device_to_host_seconds", "ubuntu_cuda_device_to_host_seconds",
    ]
    rows = []
    for w, u in pairs:
        row = {
            "population": w["population"], "mode": w["mode"], "workers": w["workers"], "steps": w["steps"],
            "windows_simulation_seconds": w["median_simulation_seconds"],
            "ubuntu_simulation_seconds": u["median_simulation_seconds"],
            "simulation_ubuntu_over_windows": u["median_simulation_seconds"] / w["median_simulation_seconds"],
            "windows_end_to_end_seconds": w["median_end_to_end_seconds"],
            "ubuntu_end_to_end_seconds": u["median_end_to_end_seconds"],
            "end_to_end_ubuntu_over_windows": u["median_end_to_end_seconds"] / w["median_end_to_end_seconds"],
            "windows_simulation_speedup": w["speedup_vs_serial"],
            "ubuntu_simulation_speedup": u["speedup_vs_serial"],
            "windows_end_to_end_speedup": w["end_to_end_speedup_vs_serial"],
            "ubuntu_end_to_end_speedup": u["end_to_end_speedup_vs_serial"],
            "windows_mpi_communication_seconds": w.get("median_communication_seconds"),
            "ubuntu_mpi_communication_seconds": u.get("median_communication_seconds"),
            "windows_cuda_kernel_seconds": w.get("median_kernel_seconds"),
            "ubuntu_cuda_kernel_seconds": u.get("median_kernel_seconds"),
            "windows_cuda_host_to_device_seconds": w.get("median_host_to_device_seconds"),
            "ubuntu_cuda_host_to_device_seconds": u.get("median_host_to_device_seconds"),
            "windows_cuda_device_to_host_seconds": w.get("median_device_to_host_seconds"),
            "ubuntu_cuda_device_to_host_seconds": u.get("median_device_to_host_seconds"),
        }
        rows.append(row)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    runtime_label = linux_runtime_label(ubuntu_env)
    wsl_note = (
        "The Linux run used WSL2. These timing ratios include the WSL2 virtualization layer and do not represent bare-metal Windows versus native-boot Ubuntu performance."
        if " under WSL2" in runtime_label
        else "The Linux run used a native Ubuntu boot on this laptop."
    )
    lines = [
        f"# Phase 8 — Windows and {runtime_label} comparison", "",
        "## Experiment and environment", "",
        f"Scenario: `scenarios/heavy_flood_crowded.json`; seed {windows['seed']}; static routing; five repeats.",
        f"Windows and {runtime_label} were measured on the same laptop. {wsl_note} MPI ranks are local processes.", "",
        environment_table(windows_env, ubuntu_env), "",
        "All three population sizes (400, 2,000, 8,000), OpenMP thread counts (1, 2, 4), CUDA, and MPI rank counts (1, 2, 4) were measured on each OS.",
        f"Each OS completed {len(pairs)} backend configurations. All parallel runs matched their same-OS serial histories. The paired OS rows have equal evacuation step counts.", "",
        "The time ratio is `Ubuntu median / Windows median`; values above 1 mean Ubuntu took longer. Each OS speedup uses its own same-workload serial reference. Simulation and setup-inclusive end-to-end times remain separate.", "",
        "## Relative timing", "",
        "![Ubuntu-to-Windows timing ratios by population and backend](assets/platform_comparison.png)", "",
        "| People | Backend | Workers | Windows simulation (s) | Ubuntu simulation (s) | Ubuntu/Windows | Windows end-to-end (s) | Ubuntu end-to-end (s) | Ubuntu/Windows | Steps |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for w, u in pairs:
        label = "CUDA" if w["mode"] == "cuda" else w["mode"].upper()
        sim_ratio = u["median_simulation_seconds"] / w["median_simulation_seconds"]
        e2e_ratio = u["median_end_to_end_seconds"] / w["median_end_to_end_seconds"]
        lines.append(
            f"| {w['population']:,} | {label} | {w['workers']} | {w['median_simulation_seconds']:.6f} | {u['median_simulation_seconds']:.6f} | {sim_ratio:.3f}× | {w['median_end_to_end_seconds']:.6f} | {u['median_end_to_end_seconds']:.6f} | {e2e_ratio:.3f}× | {w['steps']} |"
        )
    lines.extend([
        "", "## Same-OS speedups", "",
        "| People | Backend | Workers | Windows simulation | Ubuntu simulation | Windows end-to-end | Ubuntu end-to-end |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for w, u in pairs:
        label = "CUDA" if w["mode"] == "cuda" else w["mode"].upper()
        lines.append(
            f"| {w['population']:,} | {label} | {w['workers']} | {w['speedup_vs_serial']:.3f}× | {u['speedup_vs_serial']:.3f}× | {w['end_to_end_speedup_vs_serial']:.3f}× | {u['end_to_end_speedup_vs_serial']:.3f}× |"
        )
    lines.extend([
        "", "## Correctness and interpretation", "",
        f"All parallel-to-serial history checks passed within each environment, and the corresponding Windows/{runtime_label} entries have the same simulated evacuation step count. Timing differences reflect the full software environment, including OS, Python packages, MPI implementation, GPU driver, and system load. {wsl_note} These are measurements from one laptop, not a multi-computer scaling result or real evacuation guidance.",
        "", "The complete sanitized source summaries and environment snapshots are in `docs/data/`. The numeric comparison is in `docs/data/platform_timing_comparison.csv`.",
    ])
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Cross-platform report: {REPORT_PATH}")
    print(f"Timing data: {CSV_PATH}")


def mark_phase_complete(ubuntu_env: dict, plan_path: Path = PROJECT_PLAN_PATH,
                        readme_path: Path = README_PATH) -> None:
    runtime_label = linux_runtime_label(ubuntu_env)
    scope_note = (
        " The Ubuntu measurements ran in WSL2, so their time ratios include WSL2 virtualization and do not represent a native dual-boot OS comparison."
        if " under WSL2" in runtime_label
        else " The Ubuntu measurements came from a native Linux boot."
    )
    plan = plan_path.read_text(encoding="utf-8")
    start = plan.index("### Phase 8 — Final benchmark and cross-platform check")
    end = plan.index("### Phase 9 — Course report and release", start)
    completed_section = f"""### Phase 8 — Final benchmark and cross-platform check

Repeat the chosen matrix on Windows and Ubuntu on the same laptop. Record OS/Python version, GPU, thread/rank counts, population, seed, repeats, and medians. Explain timing differences between operating systems and between run-only and end-to-end timing.

**Status:** complete for Windows versus {runtime_label}. Both environments completed the same 21-configuration, five-repeat matrix on this laptop. Every parallel run matched its same-environment serial reference, all populations evacuated, and corresponding rows had equal evacuation step counts. The [cross-platform report](PHASE8_CROSS_PLATFORM_REPORT.md) records environment details, medians, time ratios, costs, and limitations; source summaries are in `docs/data/`.{scope_note}

**Exit gate:** documented commands recreate matching histories and a benchmark summary in Windows and the recorded Ubuntu environment. Met.

"""
    plan_path.write_text(plan[:start] + completed_section + plan[end:], encoding="utf-8")

    readme = readme_path.read_text(encoding="utf-8")
    heading = "## Final cross-platform check\n"
    start = readme.index(heading)
    end = readme.find("\n## ", start + len(heading))
    if end < 0:
        end = len(readme)
    completed = f"""## Final cross-platform check

Phase 8 is complete for Windows versus {runtime_label}. The matrices ran on
this laptop with matching evacuation step counts.{scope_note} See the
[cross-platform report](docs/PHASE8_CROSS_PLATFORM_REPORT.md) and [run
guide](docs/PHASE8_CROSS_PLATFORM_GUIDE.md) for measurements, commands, and
limits.

Phase 9 release materials: [report source](docs/FINAL_PROJECT_REPORT.md),
[DOCX](docs/FINAL_PROJECT_REPORT.docx), [report PDF](docs/FINAL_PROJECT_REPORT.pdf),
[presentation](docs/FINAL_PRESENTATION.pptx), [slide PDF](docs/FINAL_PRESENTATION.pdf),
and [five-minute demo guide](docs/PHASE9_DEMO_GUIDE.md)."""
    readme_path.write_text(readme[:start] + completed + readme[end:], encoding="utf-8")


def compare() -> int:
    windows, windows_env = load_platform("windows")
    ubuntu, ubuntu_env = load_platform("ubuntu")
    if windows_env["os"]["system"] != "Windows" or ubuntu_env["os"]["system"] != "Linux":
        raise ValueError("Expected one Windows export and one Linux/Ubuntu export.")
    pairs = verify_pair(windows, ubuntu)
    make_chart(pairs, windows, ubuntu_env)
    write_comparison(windows, ubuntu, windows_env, ubuntu_env, pairs)
    mark_phase_complete(ubuntu_env)
    print(f"Compared {len(pairs)} matched configurations; every row passed history and step-count checks.")
    print(f"Cross-platform chart: {CHART_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    export_parser = subparsers.add_parser("export", help="validate and copy sanitized platform data")
    export_parser.add_argument("--platform", choices=("windows", "ubuntu"), required=True)
    export_parser.add_argument("--summary", type=Path, required=True)
    export_parser.add_argument("--environment", type=Path, required=True)
    subparsers.add_parser("compare", help="compare exported Windows and Ubuntu data")
    args = parser.parse_args()
    if args.command == "export":
        export_data(args.platform, args.summary, args.environment)
        return 0
    return compare()


if __name__ == "__main__":
    raise SystemExit(main())
