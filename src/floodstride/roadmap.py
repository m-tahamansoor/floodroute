"""Load and validate a small road-network evacuation scenario."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Road:
    """One directed-use, two-way connection between intersection nodes."""

    index: int
    name: str
    start: int
    end: int
    length_m: float
    capacity_per_step: int
    travel_steps: int
    exposure_per_step: float
    shortcut: bool
    flood_resilient: bool
    arterial: bool
    closed: bool


@dataclass(frozen=True)
class ExitGate:
    """A small evacuation gate attached to an intersection."""

    name: str
    node: int
    service_capacity: int


@dataclass
class RoadMap:
    """Static network and scenario attributes shared by all execution modes."""

    name: str
    columns: int
    rows: int
    spacing_m: float
    step_seconds: float
    population: int
    seed: int
    coordinates: np.ndarray
    roads: list[Road]
    adjacency: list[list[int]]
    exits: list[ExitGate]
    flood_zones: list[dict[str, Any]]
    west_columns: int
    west_start_fraction: float
    map_path: Path

    @property
    def node_count(self) -> int:
        return self.columns * self.rows

    def node_id(self, x: int, y: int) -> int:
        if not (0 <= x < self.columns and 0 <= y < self.rows):
            raise ValueError(f"Intersection {(x, y)} is outside the map.")
        return y * self.columns + x

    def xy(self, node: int) -> tuple[int, int]:
        return node % self.columns, node // self.columns

    @classmethod
    def load(cls, path: Path) -> "RoadMap":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        grid = data["grid"]
        columns = int(grid["columns"])
        rows = int(grid["rows"])
        spacing = float(grid.get("spacing_m", 100.0))
        step_seconds = float(data.get("step_seconds", 20.0))
        walk_speed = float(data.get("walk_speed_mps", 1.25))
        if columns < 3 or rows < 3 or spacing <= 0:
            raise ValueError("The road map needs at least 3 columns and rows.")
        if step_seconds <= 0 or walk_speed <= 0:
            raise ValueError("Step duration and walking speed must be positive.")

        coordinates = np.asarray(
            [(x * spacing, y * spacing) for y in range(rows) for x in range(columns)],
            dtype=np.float64,
        )
        closed_names = set(data.get("closed_edges", []))
        zones = list(data.get("flood_zones", []))
        main_row = int(data.get("main_road_row", rows // 2))
        road_capacity = data.get("road_capacity", {})
        roads: list[Road] = []

        def risk_at(x: float, y: float) -> tuple[float, float]:
            """Return slowdown multiplier and exposure weight at a location."""
            slowdown = 1.0
            exposure = 0.0
            for zone in zones:
                if (
                    float(zone["x_min"]) <= x <= float(zone["x_max"])
                    and float(zone["y_min"]) <= y <= float(zone["y_max"])
                ):
                    slowdown = max(slowdown, float(zone.get("slowdown", 1.0)))
                    exposure = max(exposure, float(zone.get("exposure", 0.0)))
            return slowdown, exposure

        def add_road(
            name: str,
            start_xy: tuple[int, int],
            end_xy: tuple[int, int],
            capacity: int,
            shortcut: bool = False,
            arterial: bool = False,
            flood_resilient: bool = False,
        ) -> None:
            start = start_xy[1] * columns + start_xy[0]
            end = end_xy[1] * columns + end_xy[0]
            if any((road.start == start and road.end == end) or
                   (road.start == end and road.end == start) for road in roads):
                raise ValueError(f"Duplicate road connection: {name}")
            start_m = coordinates[start]
            end_m = coordinates[end]
            dx = float(end_m[0] - start_m[0])
            dy = float(end_m[1] - start_m[1])
            length = math.hypot(dx, dy)
            slowdown, exposure = risk_at(
                (float(start_m[0]) + float(end_m[0])) / 2.0,
                (float(start_m[1]) + float(end_m[1])) / 2.0,
            )
            if flood_resilient:
                slowdown, exposure = 1.0, 0.0
            travel_steps = max(
                1, int(math.ceil(length / (walk_speed * step_seconds) * slowdown))
            )
            roads.append(
                Road(
                    index=len(roads),
                    name=name,
                    start=start,
                    end=end,
                    length_m=length,
                    capacity_per_step=max(1, int(capacity)),
                    travel_steps=travel_steps,
                    exposure_per_step=exposure,
                    shortcut=shortcut,
                    flood_resilient=flood_resilient,
                    arterial=arterial,
                    closed=name in closed_names,
                )
            )

        # Build ordinary streets between neighboring intersections.
        for y in range(rows):
            for x in range(columns - 1):
                arterial = y == main_row
                capacity = int(
                    road_capacity.get("arterial_per_step" if arterial else "street_per_step", 24 if arterial else 12)
                )
                add_road(f"h_{x}_{y}", (x, y), (x + 1, y), capacity, arterial=arterial)
        for y in range(rows - 1):
            for x in range(columns):
                capacity = int(road_capacity.get("street_per_step", 12))
                add_road(f"v_{x}_{y}", (x, y), (x, y + 1), capacity)

        # Add narrow pedestrian passages that bypass one or more city blocks.
        for item in data.get("shortcuts", []):
            add_road(
                str(item["name"]),
                tuple(map(int, item["start"])),
                tuple(map(int, item["end"])),
                int(item.get("capacity_per_step", road_capacity.get("shortcut_per_step", 5))),
                shortcut=True,
                flood_resilient=bool(item.get("flood_resilient", False)),
            )

        unknown_closures = closed_names - {road.name for road in roads}
        if unknown_closures:
            raise ValueError(f"Closed road IDs do not exist: {sorted(unknown_closures)}")

        adjacency: list[list[int]] = [[] for _ in range(columns * rows)]
        for road in roads:
            if not road.closed:
                adjacency[road.start].append(road.index)
                adjacency[road.end].append(road.index)

        exits: list[ExitGate] = []
        for item in data["exits"]:
            x, y = map(int, item["node"])
            exits.append(
                ExitGate(
                    name=str(item["name"]),
                    node=y * columns + x,
                    service_capacity=max(1, int(item.get("service_capacity", 2))),
                )
            )
        if len(exits) < 4:
            raise ValueError("Use several small exits distributed around the district.")
        if len({gate.node for gate in exits}) != len(exits):
            raise ValueError("Each exit must use a different map intersection.")
        for gate in exits:
            if not (0 <= gate.node < columns * rows):
                raise ValueError(f"Exit {gate.name} is outside the map.")

        return cls(
            name=str(data["name"]),
            columns=columns,
            rows=rows,
            spacing_m=spacing,
            step_seconds=step_seconds,
            population=int(data.get("population", 1200)),
            seed=int(data.get("seed", 7)),
            coordinates=coordinates,
            roads=roads,
            adjacency=adjacency,
            exits=exits,
            flood_zones=zones,
            west_columns=int(data.get("start_distribution", {}).get("west_columns", 4)),
            west_start_fraction=float(
                data.get("start_distribution", {}).get("west_fraction", 0.65)
            ),
            map_path=path,
        )

