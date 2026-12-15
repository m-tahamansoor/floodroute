"""Animated street map for FloodStride."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from .roadmap import RoadMap
from .simulation import EvacuationSimulation


def save_animation(
    simulation: EvacuationSimulation,
    history: list[dict],
    output_path: Path,
    show: bool = True,
) -> Path:
    """Save and optionally display an animation of a road-network run."""
    if not simulation.frames:
        raise ValueError("Run the simulation with capture_frames=True first.")

    road_map: RoadMap = simulation.road_map
    fig, ax = plt.subplots(figsize=(13.5, 7))
    # Keep the legend outside the district so it never hides gates or people.
    fig.subplots_adjust(right=0.80)
    ax.set_facecolor("#f1f5f9")

    # Flood polygons are shown beneath roads so blocked links remain visible.
    for zone in road_map.flood_zones:
        x0 = float(zone["x_min"])
        y0 = float(zone["y_min"])
        width = float(zone["x_max"]) - x0
        height = float(zone["y_max"]) - y0
        ax.add_patch(
            Rectangle(
                (x0, y0),
                width,
                height,
                facecolor="#168aad",
                edgecolor="#075985",
                alpha=0.26,
                hatch="///",
                linewidth=1.5,
                zorder=0,
            )
        )

    for road in road_map.roads:
        start = road_map.coordinates[road.start]
        end = road_map.coordinates[road.end]
        if road.closed:
            color, linewidth, linestyle, zorder = "#dc2626", 5.0, "-", 2
        elif road.shortcut:
            color, linewidth, linestyle, zorder = "#c2410c", 2.4, "--", 2
        elif road.arterial:
            color, linewidth, linestyle, zorder = "#334155", 4.0, "-", 1
        else:
            color, linewidth, linestyle, zorder = "#64748b", 2.0, "-", 1
        ax.plot(
            [start[0], end[0]],
            [start[1], end[1]],
            color=color,
            linewidth=linewidth,
            linestyle=linestyle,
            solid_capstyle="round",
            zorder=zorder,
        )
        if road.closed:
            midpoint = (start + end) / 2.0
            ax.scatter(
                [midpoint[0]],
                [midpoint[1]],
                marker="x",
                color="#991b1b",
                s=80,
                linewidths=2.0,
                zorder=4,
            )

    # City blocks sit between the street intersections.
    for y in range(road_map.rows - 1):
        for x in range(road_map.columns - 1):
            block_x = x * road_map.spacing_m + 0.22 * road_map.spacing_m
            block_y = y * road_map.spacing_m + 0.22 * road_map.spacing_m
            side = 0.56 * road_map.spacing_m
            ax.add_patch(
                Rectangle(
                    (block_x, block_y),
                    side,
                    side,
                    facecolor="#dbe4ea",
                    edgecolor="#c3ced6",
                    linewidth=0.7,
                    alpha=0.7,
                    zorder=0,
                )
            )

    gate_xy = np.asarray([road_map.coordinates[gate.node] for gate in road_map.exits])
    ax.scatter(
        gate_xy[:, 0],
        gate_xy[:, 1],
        marker="s",
        s=72,
        color="#16a34a",
        edgecolors="white",
        linewidths=1.2,
        label="Small exit gates",
        zorder=5,
    )
    for gate, (x, y) in zip(road_map.exits, gate_xy):
        ax.annotate(
            gate.name.replace("_", " "),
            (x, y),
            xytext=(4, 5),
            textcoords="offset points",
            fontsize=6.5,
            color="#166534",
            zorder=6,
        )

    walkers = ax.scatter(
        [],
        [],
        s=25,
        color="#f59e0b",
        edgecolors="#78350f",
        linewidths=0.3,
        label="Pedestrians",
        zorder=7,
    )
    gate_queue = ax.scatter(
        [],
        [],
        s=36,
        color="#a855f7",
        edgecolors="white",
        linewidths=0.4,
        label="Waiting at exit",
        zorder=8,
    )
    status = ax.text(
        0.012,
        0.985,
        "",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#94a3b8"},
        zorder=9,
    )

    extent_x = (road_map.columns - 1) * road_map.spacing_m
    extent_y = (road_map.rows - 1) * road_map.spacing_m
    pad = road_map.spacing_m * 0.6
    ax.set_xlim(-pad, extent_x + pad)
    ax.set_ylim(-pad, extent_y + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("District east-west distance (m)")
    ax.set_ylabel("District north-south distance (m)")
    ax.set_title(f"FloodStride — {road_map.name}")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), framealpha=0.95)

    def update(frame_index: int):
        positions, active, queued = simulation.frames[frame_index]
        moving_mask = active & ~queued
        walkers.set_offsets(positions[moving_mask])
        gate_queue.set_offsets(positions[queued])
        if frame_index == 0:
            step = 0
            evacuated = 0
            queue_count = 0
            shortcut_count = 0
        else:
            row = history[frame_index - 1]
            step = int(row["step"])
            evacuated = int(row["total_evacuated"])
            queue_count = int(row["in_exit_queues"])
            shortcut_count = int(row["shortcut_entries"])
        status.set_text(
            f"Step {step}   Evacuated {evacuated}/{simulation.population}   "
            f"Exit queue {queue_count}   Shortcut entries {shortcut_count}"
        )
        return walkers, gate_queue, status

    animation = FuncAnimation(
        fig,
        update,
        frames=len(simulation.frames),
        interval=140,
        blit=True,
        repeat=False,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(output_path, writer=PillowWriter(fps=7))
    if show:
        plt.show()
    plt.close(fig)
    return output_path
