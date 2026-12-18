"""Capture non-identifying platform metadata for a FloodStride benchmark."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "phase8-cross-platform" / "environment.json"
PACKAGES = ("numpy", "numba", "numba-cuda", "mpi4py", "matplotlib")


def package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def gpu_devices() -> list[dict[str, str]]:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    devices = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) == 3:
            devices.append(
                {"name": row[0].strip(), "driver": row[1].strip(), "memory": row[2].strip()}
            )
    return devices


def mpi_library() -> str | None:
    try:
        from mpi4py import MPI

        return MPI.Get_library_version().splitlines()[0].replace("\x00", "").strip()
    except Exception as exc:  # Keep environment capture useful if MPI is unavailable.
        return f"unavailable: {type(exc).__name__}: {exc}"


def collect() -> dict:
    uname = platform.uname()
    distribution = {"name": platform.system(), "version": platform.release()}
    if hasattr(platform, "freedesktop_os_release") and platform.system() == "Linux":
        try:
            release = platform.freedesktop_os_release()
            distribution = {
                "name": release.get("NAME", "Linux"),
                "id": release.get("ID", ""),
                "version": release.get("VERSION_ID", ""),
                "pretty_name": release.get("PRETTY_NAME", "Linux"),
            }
        except OSError:
            pass
    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "distribution": distribution,
        },
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
        "cpu": {
            "architecture": platform.machine(),
            "model": platform.processor() or uname.processor or "not reported",
            "logical_processors": os.cpu_count(),
        },
        "gpus": gpu_devices(),
        "mpi_library": mpi_library(),
        "packages": package_versions(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    data = collect()
    output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Environment metadata: {output}")
    print(json.dumps(data, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
