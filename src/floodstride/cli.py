"""Command-line interface for FloodStride."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

from .roadmap import RoadMap
from .simulation import EvacuationSimulation


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCENARIO_DIR = PROJECT_ROOT / "scenarios"
RESULT_DIR = PROJECT_ROOT / "results"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate an urban evacuation over a flood-affected road network."
    )
    parser.add_argument(
        "--scenario",
        type=Path,
        default=SCENARIO_DIR / "heavy_flood.json",
        help="Scenario JSON path; defaults to the heavy-flood map.",
    )
    parser.add_argument("--population", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument(
        "--mode",
        choices=("serial", "openmp", "cuda", "mpi"),
        default="serial",
    )
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument(
        "--routing-policy",
        choices=("static", "congestion"),
        default="static",
        help="Keep static routes or refresh routes from recent road demand.",
    )
    parser.add_argument("--output", type=Path, default=RESULT_DIR)
    parser.add_argument(
        "--animate",
        action="store_true",
        help="Save a GIF and display the road-network animation.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    comm = None
    mpi = None
    rank = 0
    if args.mode == "mpi":
        from mpi4py import MPI

        mpi = MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

    setup_started = perf_counter()
    road_map = RoadMap.load(args.scenario.resolve())
    simulation = EvacuationSimulation(
        road_map=road_map,
        population=args.population,
        seed=args.seed,
        max_steps=args.max_steps,
        mode=args.mode,
        threads=args.threads,
        mpi_comm=comm,
        routing_policy=args.routing_policy,
    )
    setup_seconds = perf_counter() - setup_started
    if comm is not None:
        setup_seconds = comm.allreduce(setup_seconds, op=mpi.MAX)

    started = perf_counter()
    history = simulation.run(capture_frames=args.animate)
    elapsed = perf_counter() - started
    if comm is not None:
        elapsed = comm.allreduce(elapsed, op=mpi.MAX)

    summary = simulation.summary(history, elapsed)
    summary["setup_seconds"] = round(setup_seconds, 6)
    summary["end_to_end_seconds"] = round(setup_seconds + elapsed, 6)
    if args.mode == "openmp":
        summary["threads"] = simulation.thread_count

    # MPI ranks share simulation state, but rank zero is the sole output writer.
    if rank == 0:
        output_dir = args.output.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.scenario.stem
        mode_stem = f"{stem}_{args.mode}"

        history_path = output_dir / f"{mode_stem}_history.csv"
        if history:
            with history_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0].keys()))
                writer.writeheader()
                writer.writerows(history)
        else:
            history_path.write_text("", encoding="utf-8")

        summary_path = output_dir / f"{mode_stem}_summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        print(f"Project: {summary['project']}")
        print(f"Scenario: {summary['scenario']}")
        print(f"Mode: {summary['mode']}")
        print(f"Routing policy: {summary['routing_policy']}")
        if args.routing_policy == "congestion":
            print(
                "Congestion-rerouted entries: "
                f"{summary['congestion_rerouted_entries']}"
            )
            print(
                "Run-mean / peak road pressure: "
                f"{summary['mean_congestion_pressure']} / "
                f"{summary['max_congestion_pressure']}"
            )
            print(
                "Route updates / time: "
                f"{summary['routing_update_count']} / "
                f"{summary['routing_update_seconds']} seconds"
            )
        if args.mode == "openmp":
            print(f"OpenMP threads: {simulation.thread_count}")
        elif args.mode == "cuda":
            gpu = summary["gpu"]
            print(f"CUDA device: {gpu['device']}")
            print(f"GPU kernel time: {gpu['kernel_seconds']:.6f} seconds")
            print(
                f"GPU transfers: {gpu['host_to_device_bytes']} bytes to GPU, "
                f"{gpu['device_to_host_bytes']} bytes back"
            )
        elif args.mode == "mpi":
            mpi_stats = summary["mpi"]
            print(f"MPI ranks: {mpi_stats['ranks']}")
            print(f"MPI collectives: {mpi_stats['collective_calls']}")
            print(
                "Rank 0 logical send payload: "
                f"{mpi_stats['logical_collective_bytes']} bytes"
            )
            print(
                "Aggregate logical payload across ranks: "
                f"{mpi_stats['aggregate_collective_bytes']} bytes"
            )
            print(f"MPI rank agent counts: {mpi_stats['rank_agent_counts']}")
            print(
                f"MPI communication time: "
                f"{mpi_stats['communication_seconds']:.6f} seconds"
            )
            if mpi_stats["ranks"] == 1:
                print("For multiple processes, launch with the environment's mpiexec.")
        print(f"Population: {summary['population']}")
        print(f"Evacuated: {summary['evacuated']} ({summary['evacuation_percent']}%)")
        print(f"Remaining: {summary['remaining']}")
        print(
            f"Steps / simulated time: {summary['steps']} / "
            f"{summary['simulated_seconds']} seconds"
        )
        print(f"Maximum exit queue: {summary['max_exit_queue']}")
        print(f"Shortcut entries: {summary['shortcut_entries']}")
        for name, count in summary["shortcut_usage"].items():
            print(f"  {name}: {count}")
        print(f"Mean flood exposure: {summary['mean_exposure']}")
        print(f"Simulation run time: {summary['wall_clock_seconds']} seconds")
        print(f"Setup plus run time: {summary['end_to_end_seconds']} seconds")
        print(f"History: {history_path}")
        print(f"Summary: {summary_path}")

        if args.animate:
            from .visualization import save_animation

            animation_path = output_dir / f"{mode_stem}.gif"
            save_animation(simulation, history, animation_path, show=True)
            print(f"Animation: {animation_path}")

    if comm is not None:
        comm.Barrier()
    return 0 if summary["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
