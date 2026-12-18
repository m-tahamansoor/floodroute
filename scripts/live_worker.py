"""Run one FloodStride mode and stream per-step state to the desktop demo UI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter, sleep


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodstride.roadmap import RoadMap
from floodstride.simulation import EvacuationSimulation


def _write_event(stream, payload: dict) -> None:
    stream.write(json.dumps(payload, separators=(",", ":")) + "\n")
    stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", type=Path, required=True)
    parser.add_argument("--population", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mode", choices=("serial", "openmp", "cuda", "mpi"), required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--step-delay", type=float, default=0.04)
    parser.add_argument("--stream", type=Path, required=True)
    args = parser.parse_args()

    comm = None
    mpi = None
    rank = 0
    if args.mode == "mpi":
        from mpi4py import MPI

        mpi = MPI
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()

    output = args.stream.open("w", encoding="utf-8", buffering=1) if rank == 0 else None
    try:
        setup_started = perf_counter()
        road_map = RoadMap.load(args.scenario.resolve())
        simulation = EvacuationSimulation(
            road_map=road_map,
            population=args.population,
            seed=args.seed,
            mode=args.mode,
            threads=args.threads,
            mpi_comm=comm,
        )
        setup_seconds = perf_counter() - setup_started
        if comm is not None:
            setup_seconds = comm.allreduce(setup_seconds, op=mpi.MAX)

        if output is not None:
            positions, active, queued = simulation._positions()
            moving = active & (simulation.current_edge >= 0)
            _write_event(
                output,
                {
                    "type": "frame",
                    "step": 0,
                    "row": None,
                    "positions": positions.round(1).tolist(),
                    "active": active.tolist(),
                    "queued": queued.tolist(),
                    "moving": moving.tolist(),
                },
            )

        started = perf_counter()

        def publish_step(row: dict) -> None:
            if output is not None:
                positions, active, queued = simulation._positions()
                moving = active & (simulation.current_edge >= 0)
                display_row = dict(row)
                display_row["peak_exit_queue"] = simulation.max_exit_queue
                _write_event(
                    output,
                    {
                        "type": "frame",
                        "step": int(row["step"]),
                        "row": display_row,
                        "positions": positions.round(1).tolist(),
                        "active": active.tolist(),
                        "queued": queued.tolist(),
                        "moving": moving.tolist(),
                    },
                )
            # Slow only the presentation path so the audience can see movement.
            # This delay is removed from the displayed backend run-time metric.
            if args.step_delay > 0:
                sleep(args.step_delay)

        history = simulation.run(progress_callback=publish_step)
        elapsed = perf_counter() - started
        if comm is not None:
            elapsed = comm.allreduce(elapsed, op=mpi.MAX)
        visual_delay = args.step_delay * len(history)
        measured_seconds = max(0.0, elapsed - visual_delay)
        summary = simulation.summary(history, measured_seconds)
        summary["setup_seconds"] = round(setup_seconds, 6)
        summary["end_to_end_seconds"] = round(setup_seconds + measured_seconds, 6)
        summary["visualization_delay_seconds"] = round(visual_delay, 3)
        summary["display_wall_seconds"] = round(elapsed, 6)

        if output is not None:
            _write_event(output, {"type": "done", "summary": summary})
        if comm is not None:
            comm.Barrier()
        return 0 if summary["complete"] else 2
    except Exception as exc:
        if output is not None:
            _write_event(output, {"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        if comm is not None:
            comm.Abort(1)
        raise
    finally:
        if output is not None:
            output.close()


if __name__ == "__main__":
    raise SystemExit(main())
