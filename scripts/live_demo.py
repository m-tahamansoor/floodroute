"""FloodStride's live, local desktop visualization for course demonstrations."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tkinter as tk
from tkinter import messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from floodstride.roadmap import RoadMap


MODE_LABELS = {
    "serial": "Serial reference",
    "openmp": "OpenMP CPU threads",
    "cuda": "CUDA GPU threads",
    "mpi": "MPI local processes",
}
COMPARE_ORDER = ("serial", "openmp", "cuda", "mpi")


class FloodStrideLiveDemo:
    """Run a backend in a worker process while Tk renders each streamed step."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("FloodStride | Live Evacuation Demo")
        self.root.geometry("1540x960")
        self.root.minsize(1180, 760)
        self.root.configure(bg="#0b1220")
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self._configure_styles()

        self.scenarios = sorted((ROOT / "scenarios").glob("*.json"))
        if not self.scenarios:
            raise FileNotFoundError("No scenario JSON files were found.")
        self.scenario_var = tk.StringVar(value="heavy_flood.json")
        self.mode_var = tk.StringVar(value="serial")
        self.population_var = tk.IntVar(value=2000)
        self.seed_var = tk.IntVar(value=7)
        self.threads_var = tk.IntVar(value=4)
        self.ranks_var = tk.IntVar(value=2)
        self.delay_var = tk.IntVar(value=45)
        self.status_var = tk.StringVar(value="Ready — choose a backend and start the evacuation.")
        self.mode_detail_var = tk.StringVar(value="Waiting for a run.")
        self.comparison_var = tk.StringVar(
            value="Run all four modes to compare their calculation times with Serial.\n\nSame scenario, people and seed. Faster/slower refers to computer run time, not walking speed."
        )
        self.values = {
            key: tk.StringVar(value="—")
            for key in (
                "step", "evacuated", "remaining", "moving", "waiting", "queue",
                "max_queue", "shortcuts", "exposure", "elapsed",
            )
        }

        self.temp_dir = tempfile.TemporaryDirectory(prefix="floodstride-live-")
        self.worker: subprocess.Popen | None = None
        self.log_handle = None
        self.stream_path: Path | None = None
        self.log_path: Path | None = None
        self.stream_offset = 0
        self.mode_queue: list[str] = []
        self.comparing = False
        self.current_mode: str | None = None
        self.summaries: dict[str, dict] = {}
        self.run_settings: dict[str, int] = {}
        self.numeric_controls: list[ttk.Widget] = []
        self.scenario_data: RoadMap | None = None
        self.max_steps = 1000

        self._build_layout()
        self._load_scenario()
        self.root.protocol("WM_DELETE_WINDOW", self.close)

    def _configure_styles(self) -> None:
        self.style.configure("TFrame", background="#111b2e")
        self.style.configure("Panel.TFrame", background="#111b2e")
        self.style.configure("TLabel", background="#111b2e", foreground="#e5edf7", font=("Segoe UI", 10))
        self.style.configure("Title.TLabel", font=("Segoe UI Semibold", 22), foreground="#f8fafc")
        self.style.configure("Sub.TLabel", foreground="#cbd5e1", font=("Segoe UI", 9))
        self.style.configure("Section.TLabel", foreground="#5eead4", font=("Segoe UI Semibold", 10))
        self.style.configure("Value.TLabel", foreground="#f8fafc", font=("Segoe UI Semibold", 15))
        self.style.configure("TButton", padding=(10, 7), background="#24334a", foreground="#e5edf7")
        self.style.map("TButton", background=[("active", "#344863"), ("disabled", "#1b2638")])
        self.style.configure("Start.TButton", padding=(10, 9), background="#0c8b80", foreground="white", font=("Segoe UI Semibold", 10))
        self.style.map("Start.TButton", background=[("active", "#10a494"), ("disabled", "#28444a")])
        self.style.configure("TCombobox", fieldbackground="#0b1220", background="#24334a", foreground="#f8fafc", arrowcolor="#e5edf7")
        self.style.map(
            "TCombobox",
            fieldbackground=[("disabled", "#26364a"), ("readonly", "#0b1220")],
            foreground=[("disabled", "#f8fafc"), ("readonly", "#f8fafc")],
            background=[("disabled", "#26364a"), ("readonly", "#24334a")],
            arrowcolor=[("disabled", "#f8fafc"), ("readonly", "#e5edf7")],
            selectbackground=[("disabled", "#26364a"), ("readonly", "#0b1220")],
            selectforeground=[("disabled", "#f8fafc"), ("readonly", "#f8fafc")],
        )
        self.style.configure("TSpinbox", fieldbackground="#0b1220", foreground="#f8fafc", arrowcolor="#e5edf7")
        self.style.configure("Treeview", background="#0b1220", fieldbackground="#0b1220", foreground="#e5edf7", rowheight=25)
        self.style.configure("Treeview.Heading", background="#1d2b41", foreground="#e2e8f0", font=("Segoe UI Semibold", 9))
        self.style.configure("Horizontal.TProgressbar", troughcolor="#202d40", background="#12b8a6")

    def _build_layout(self) -> None:
        # Keep the full dashboard reachable on shorter displays. The canvas
        # hosts the complete page; its scrollbar and mouse wheel move together.
        scroll_container = ttk.Frame(self.root, style="Panel.TFrame")
        scroll_container.pack(fill="both", expand=True)
        self.scroll_canvas = tk.Canvas(
            scroll_container,
            background="#111b2e",
            borderwidth=0,
            highlightthickness=0,
            yscrollincrement=36,
        )
        self.vertical_scrollbar = ttk.Scrollbar(
            scroll_container, orient="vertical", command=self.scroll_canvas.yview
        )
        self.scroll_canvas.configure(yscrollcommand=self.vertical_scrollbar.set)
        self.vertical_scrollbar.pack(side="right", fill="y")
        self.scroll_canvas.pack(side="left", fill="both", expand=True)

        self.scroll_content = ttk.Frame(self.scroll_canvas, style="Panel.TFrame")
        self.scroll_window = self.scroll_canvas.create_window(
            (0, 0), window=self.scroll_content, anchor="nw"
        )
        self.scroll_content.bind("<Configure>", self._on_scroll_content_configure)
        self.scroll_canvas.bind("<Configure>", self._on_scroll_canvas_configure)
        self.root.bind_all("<MouseWheel>", self._on_mousewheel)

        header = ttk.Frame(self.scroll_content, padding=(18, 14, 18, 8))
        header.pack(fill="x")
        ttk.Label(header, text="FLOODSTRIDE", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="LIVE EVACUATION SIMULATOR  /  ONE-LAPTOP PDC DEMO", style="Sub.TLabel").pack(side="left", padx=(18, 0), pady=(6, 0))

        self.status_banner = tk.Label(
            self.scroll_content, textvariable=self.status_var, bg="#123a43", fg="#d5fbf4",
            anchor="w", padx=16, pady=9, font=("Segoe UI", 10),
        )
        self.status_banner.pack(fill="x", padx=18, pady=(0, 12))

        body = ttk.Frame(self.scroll_content, padding=(18, 0, 18, 8))
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        self._build_controls(body)
        self._build_map(body)
        self._build_metrics(body)

        comparison = ttk.Frame(self.scroll_content, padding=(18, 6, 18, 14))
        comparison.pack(fill="x")
        ttk.Label(comparison, text="ONE-RUN COMPARISON  ·  calculation time and setup time are separate", style="Section.TLabel").pack(anchor="w", pady=(0, 5))
        columns = ("mode", "workers", "time", "speedup", "end_to_end", "end_to_end_speedup", "evacuated")
        self.table = ttk.Treeview(comparison, columns=columns, show="headings", height=4)
        for key, label, width in (
            ("mode", "Backend", 175), ("workers", "Workers / device", 245),
            ("time", "Compute time", 130), ("speedup", "vs Serial", 140),
            ("end_to_end", "With setup", 130), ("end_to_end_speedup", "With setup vs Serial", 190),
            ("evacuated", "Evacuated", 145),
        ):
            self.table.heading(key, text=label)
            self.table.column(key, width=width, anchor="w" if key in ("mode", "workers") else "center")
        self.table.pack(fill="x")

    def _on_scroll_content_configure(self, _event: tk.Event) -> None:
        self.scroll_canvas.configure(scrollregion=self.scroll_canvas.bbox("all"))

    def _on_scroll_canvas_configure(self, event: tk.Event) -> None:
        self.scroll_canvas.itemconfigure(self.scroll_window, width=event.width)

    def _on_mousewheel(self, event: tk.Event) -> str:
        delta = int(getattr(event, "delta", 0))
        if delta:
            units = int(-delta / 120)
            self.scroll_canvas.yview_scroll(units or (-1 if delta > 0 else 1), "units")
        return "break"

    def _panel(self, parent, column: int, title: str, width: int) -> ttk.Frame:
        panel = ttk.Frame(parent, padding=12, width=width, style="Panel.TFrame")
        panel.grid(row=0, column=column, sticky="nsew", padx=(0 if column == 0 else 10, 0))
        panel.grid_propagate(False)
        ttk.Label(panel, text=title, style="Section.TLabel").pack(anchor="w", pady=(0, 10))
        return panel

    def _build_controls(self, parent: ttk.Frame) -> None:
        panel = self._panel(parent, 0, "SCENARIO & RUN", 260)
        panel.configure(width=260)
        self.run_button = ttk.Button(panel, text="Start selected run", style="Start.TButton", command=self.start_selected)
        self.run_button.pack(fill="x", pady=(0, 6))
        self.compare_button = ttk.Button(panel, text="Compare all 4 modes", command=self.start_comparison)
        self.compare_button.pack(fill="x", pady=(0, 13))

        self._label(panel, "Scenario")
        self.scenario_combo = ttk.Combobox(panel, textvariable=self.scenario_var, values=[p.name for p in self.scenarios], state="readonly")
        self.scenario_combo.pack(fill="x", pady=(3, 9))
        self.scenario_combo.bind("<<ComboboxSelected>>", lambda _event: self._load_scenario())

        self._label(panel, "Parallel backend")
        self.mode_combo = ttk.Combobox(panel, textvariable=self.mode_var, values=list(MODE_LABELS), state="readonly")
        self.mode_combo.pack(fill="x", pady=(3, 9))
        self.mode_combo.bind("<<ComboboxSelected>>", lambda _event: self._set_mode_detail())

        grid = ttk.Frame(panel)
        grid.pack(fill="x", pady=(0, 6))
        for column in range(2):
            grid.columnconfigure(column, weight=1)
        self._label(grid, "People", row=0, column=0)
        self._label(grid, "Seed", row=0, column=1)
        population_spinbox = ttk.Spinbox(grid, from_=100, to=20000, increment=100, textvariable=self.population_var, width=10)
        population_spinbox.grid(row=1, column=0, sticky="ew", padx=(0, 5), pady=(2, 8))
        seed_spinbox = ttk.Spinbox(grid, from_=0, to=999999, textvariable=self.seed_var, width=9)
        seed_spinbox.grid(row=1, column=1, sticky="ew", padx=(5, 0), pady=(2, 8))
        self._label(grid, "OpenMP threads", row=2, column=0)
        self._label(grid, "MPI ranks", row=2, column=1)
        threads_spinbox = ttk.Spinbox(grid, from_=1, to=64, textvariable=self.threads_var, width=10)
        threads_spinbox.grid(row=3, column=0, sticky="ew", padx=(0, 5), pady=(2, 8))
        ranks_spinbox = ttk.Spinbox(grid, from_=1, to=16, textvariable=self.ranks_var, width=9)
        ranks_spinbox.grid(row=3, column=1, sticky="ew", padx=(5, 0), pady=(2, 8))
        self.numeric_controls.extend((population_spinbox, seed_spinbox, threads_spinbox, ranks_spinbox))

        self._label(panel, "People per visible simulation step")
        self.delay_scale = ttk.Scale(panel, from_=20, to=180, variable=self.delay_var, orient="horizontal")
        self.delay_scale.pack(fill="x", pady=(4, 2))
        self.numeric_controls.append(self.delay_scale)
        self.delay_label = ttk.Label(panel, text="45 ms · slower playback keeps the movement visible", style="Sub.TLabel")
        self.delay_label.pack(anchor="w", pady=(0, 12))
        self.delay_var.trace_add("write", lambda *_: self.delay_label.configure(text=f"{self.delay_var.get()} ms · slower playback keeps the movement visible"))

        ttk.Separator(panel).pack(fill="x", pady=7)
        ttk.Label(panel, text="WHAT THE PARALLELISM MEANS", style="Section.TLabel").pack(anchor="w", pady=(5, 6))
        ttk.Label(panel, text="OpenMP  ·  CPU threads share pedestrian work\nCUDA  ·  GPU threads process people\nMPI  ·  local processes split people\n\nMPI uses this laptop only. Playback pacing is excluded from the run-time number.", style="Sub.TLabel", justify="left", wraplength=226).pack(anchor="w")

    @staticmethod
    def _label(parent, text: str, row: int | None = None, column: int | None = None) -> None:
        label = ttk.Label(parent, text=text, style="Sub.TLabel")
        if row is None:
            label.pack(anchor="w")
        else:
            label.grid(row=row, column=column, sticky="w", pady=(1, 0))

    def _build_map(self, parent: ttk.Frame) -> None:
        panel = self._panel(parent, 1, "DISTRICT MAP  ·  live pedestrian positions", 0)
        panel.grid_propagate(True)
        panel.columnconfigure(0, weight=1)
        panel.rowconfigure(1, weight=1)
        self.map_title = ttk.Label(panel, text="Heavy flood · waiting for first frame", style="Sub.TLabel")
        self.map_title.pack(anchor="w", pady=(0, 4))
        self.figure = Figure(figsize=(8.2, 6.3), dpi=100, facecolor="#111b2e")
        self.axes = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=panel)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.map_panel = panel

    def _build_metrics(self, parent: ttk.Frame) -> None:
        panel = self._panel(parent, 2, "LIVE EVACUATION", 285)
        panel.configure(width=285)
        self.progress = ttk.Progressbar(panel, mode="determinate", maximum=100, style="Horizontal.TProgressbar")
        self.progress.pack(fill="x", pady=(0, 10))
        stats = ttk.Frame(panel)
        stats.pack(fill="x")
        stats.columnconfigure(0, weight=1)
        stats.columnconfigure(1, weight=1)
        self._metric(stats, "SIMULATION STEP", "step", 0, 0, 2)
        self._metric(stats, "EVACUATED", "evacuated", 1, 0)
        self._metric(stats, "REMAINING", "remaining", 1, 1)
        self._metric(stats, "MOVING", "moving", 2, 0)
        self._metric(stats, "WAITING", "waiting", 2, 1)
        self._metric(stats, "EXIT QUEUE NOW / PEAK", "queue", 3, 0, 2)
        self._metric(stats, "SHORTCUT ENTRIES", "shortcuts", 4, 0)
        self._metric(stats, "MEAN FLOOD EXPOSURE", "exposure", 4, 1)
        self._metric(stats, "SIMULATION RUN TIME", "elapsed", 5, 0, 2)
        ttk.Separator(panel).pack(fill="x", pady=5)
        ttk.Label(panel, text="HOW THIS BACKEND WORKED", style="Section.TLabel").pack(anchor="w", pady=(2, 3))
        ttk.Label(panel, textvariable=self.mode_detail_var, style="Sub.TLabel", justify="left", wraplength=250).pack(fill="x", pady=(0, 5))
        ttk.Separator(panel).pack(fill="x", pady=5)
        ttk.Label(panel, text="CALCULATION TIME VS SERIAL", style="Section.TLabel").pack(anchor="w", pady=(2, 3))
        ttk.Label(panel, text="This live run · same scene and people · setup shown separately", style="Sub.TLabel", justify="left", wraplength=250).pack(fill="x", pady=(0, 4))
        self.comparison_label = tk.Label(
            panel, textvariable=self.comparison_var, bg="#17243a", fg="#f8fafc",
            anchor="nw", justify="left", wraplength=245, padx=8, pady=7,
            font=("Segoe UI", 9),
        )
        self.comparison_label.pack(fill="x", pady=(0, 4))

    def _metric(self, parent, title: str, key: str, row: int, column: int, span: int = 1) -> None:
        block = ttk.Frame(parent, padding=(3, 2))
        block.grid(row=row, column=column, columnspan=span, sticky="ew")
        ttk.Label(block, text=title, style="Sub.TLabel").pack(anchor="w")
        ttk.Label(block, textvariable=self.values[key], style="Value.TLabel").pack(anchor="w")

    def _load_scenario(self) -> None:
        scenario_path = ROOT / "scenarios" / self.scenario_var.get()
        try:
            self.scenario_data = RoadMap.load(scenario_path)
            raw = json.loads(scenario_path.read_text(encoding="utf-8-sig"))
            self.max_steps = int(raw.get("max_steps", 1000))
            self.population_var.set(int(raw.get("population", 2000)))
            self.map_title.configure(text=f"{self.scenario_data.name} · {self.scenario_data.columns} × {self.scenario_data.rows} intersections · {len(self.scenario_data.exits)} distributed exits")
            self._draw_base_map()
            self._reset_metrics(self.population_var.get())
        except Exception as exc:
            messagebox.showerror("Scenario error", str(exc), parent=self.root)

    def _draw_base_map(self) -> None:
        road_map = self.scenario_data
        if road_map is None:
            return
        ax = self.axes
        ax.clear()
        ax.set_facecolor("#eaf0f6")
        for zone in road_map.flood_zones:
            ax.add_patch(Rectangle(
                (float(zone["x_min"]), float(zone["y_min"])),
                float(zone["x_max"]) - float(zone["x_min"]),
                float(zone["y_max"]) - float(zone["y_min"]),
                facecolor="#12a7cf", edgecolor="#087a9e", alpha=0.27,
                hatch="///", linewidth=1.3, zorder=0,
            ))
        for y in range(road_map.rows - 1):
            for x in range(road_map.columns - 1):
                side = 0.56 * road_map.spacing_m
                ax.add_patch(Rectangle(
                    (x * road_map.spacing_m + 0.22 * road_map.spacing_m,
                     y * road_map.spacing_m + 0.22 * road_map.spacing_m),
                    side, side, facecolor="#d5dee8", edgecolor="#c0ccd8",
                    linewidth=0.5, alpha=0.68, zorder=0,
                ))
        for road in road_map.roads:
            start, end = road_map.coordinates[road.start], road_map.coordinates[road.end]
            color = "#d93448" if road.closed else "#bd5a13" if road.shortcut else "#334155" if road.arterial else "#66798d"
            ax.plot(
                (start[0], end[0]), (start[1], end[1]), color=color,
                linewidth=4.0 if road.arterial or road.closed else 2.5 if road.shortcut else 1.7,
                linestyle="--" if road.shortcut else "-", solid_capstyle="round", zorder=2,
            )
            if road.closed:
                mid = (start + end) / 2
                ax.scatter([mid[0]], [mid[1]], marker="x", color="#8d1425", s=52, linewidths=1.8, zorder=4)
        gate_xy = np.asarray([road_map.coordinates[gate.node] for gate in road_map.exits])
        ax.scatter(gate_xy[:, 0], gate_xy[:, 1], marker="s", s=68, color="#20a567", edgecolors="white", linewidths=1.2, label="Small evacuation exits", zorder=5)
        self.moving_scatter = ax.scatter([], [], s=18, color="#f2a900", edgecolors="#693c00", linewidths=0.25, label="People moving", zorder=7)
        self.waiting_scatter = ax.scatter([], [], s=16, color="#fde68a", edgecolors="#a16207", linewidths=0.25, label="People waiting", zorder=6)
        self.queue_scatter = ax.scatter([], [], s=30, color="#9b59d0", edgecolors="white", linewidths=0.35, label="At exit queue", zorder=8)
        pad = road_map.spacing_m * 0.6
        ax.set_xlim(-pad, (road_map.columns - 1) * road_map.spacing_m + pad)
        ax.set_ylim(-pad, (road_map.rows - 1) * road_map.spacing_m + pad)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("District east–west distance (m)", color="#46566b")
        ax.set_ylabel("District north–south distance (m)", color="#46566b")
        ax.tick_params(colors="#64748b", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
        legend = ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3,
            frameon=True, fancybox=True, framealpha=0.96, fontsize=8,
            labelcolor="#f8fafc",
        )
        legend.get_frame().set_facecolor("#17243a")
        legend.get_frame().set_edgecolor("#64748b")
        ax.grid(color="white", alpha=0.35, linewidth=0.5)
        self.figure.tight_layout(pad=1.6)
        self.canvas.draw_idle()

    def _reset_metrics(self, population: int) -> None:
        self.progress.configure(value=0)
        for key, value in {
            "step": "0", "evacuated": f"0 / {population}", "remaining": str(population),
            "moving": "0", "waiting": "0", "queue": "0 / 0", "max_queue": "0",
            "shortcuts": "0", "exposure": "0.000", "elapsed": "—",
        }.items():
            if key in self.values:
                self.values[key].set(value)
        self.moving_scatter.set_offsets(np.empty((0, 2)))
        self.waiting_scatter.set_offsets(np.empty((0, 2)))
        self.queue_scatter.set_offsets(np.empty((0, 2)))
        self.canvas.draw_idle()

    def _set_mode_detail(self) -> None:
        mode = self.mode_var.get()
        threads = self._read_int_or_default(self.threads_var, 4)
        ranks = self._read_int_or_default(self.ranks_var, 2)
        workers = {
            "serial": "One sequential reference run.",
            "openmp": f"OpenMP CPU threads · {threads} workers.",
            "cuda": "CUDA GPU backend · reports device, kernel and transfer costs after the run.",
            "mpi": f"MPI · {ranks} local processes on this laptop.",
        }
        self.mode_detail_var.set(workers.get(mode, "Waiting for a run."))

    @staticmethod
    def _read_int_or_default(variable: tk.IntVar, default: int) -> int:
        try:
            return int(variable.get())
        except (tk.TclError, TypeError, ValueError):
            return default

    def _capture_run_settings(self) -> bool:
        fields = (
            ("people", self.population_var, 100, 20000),
            ("seed", self.seed_var, 0, 999999),
            ("OpenMP threads", self.threads_var, 1, 64),
            ("MPI ranks", self.ranks_var, 1, 16),
            ("step playback delay", self.delay_var, 20, 180),
        )
        captured: dict[str, int] = {}
        for label, variable, minimum, maximum in fields:
            try:
                value = int(variable.get())
            except (tk.TclError, TypeError, ValueError):
                messagebox.showerror("Check the run settings", f"Enter a whole number for {label}.", parent=self.root)
                return False
            if not minimum <= value <= maximum:
                messagebox.showerror(
                    "Check the run settings",
                    f"{label.capitalize()} must be between {minimum:,} and {maximum:,}.",
                    parent=self.root,
                )
                return False
            captured[label] = value
        self.run_settings = {
            "population": captured["people"],
            "seed": captured["seed"],
            "threads": captured["OpenMP threads"],
            "ranks": captured["MPI ranks"],
            "delay_ms": captured["step playback delay"],
        }
        return True

    def start_selected(self) -> None:
        if not self._capture_run_settings():
            return
        self.summaries.clear()
        self.comparison_var.set("Run all four modes to compare their calculation times with Serial.")
        for item in self.table.get_children():
            self.table.delete(item)
        self.comparing = False
        self.mode_queue = [self.mode_var.get()]
        self._start_next_mode()

    def start_comparison(self) -> None:
        if not self._capture_run_settings():
            return
        self.summaries.clear()
        self.comparison_var.set("Starting the Serial baseline. The other modes will be compared as they finish.")
        for item in self.table.get_children():
            self.table.delete(item)
        self.comparing = True
        self.mode_queue = list(COMPARE_ORDER)
        self._start_next_mode()

    def _start_next_mode(self) -> None:
        if not self.mode_queue:
            self._enable_controls()
            if self.comparing:
                self.status_var.set("Four-mode comparison finished. Select a row to discuss measured worker costs.")
            return
        mode = self.mode_queue.pop(0)
        self.current_mode = mode
        self.mode_var.set(mode)
        self._set_mode_detail()
        self._reset_metrics(self.run_settings["population"])
        self.map_title.configure(text=f"{self.scenario_data.name} · {MODE_LABELS[mode]} · starting")
        self.status_var.set(f"Running {MODE_LABELS[mode]} — watching each simulation step.")
        self._disable_controls()
        self.stream_path = Path(self.temp_dir.name) / f"{mode}.jsonl"
        self.log_path = Path(self.temp_dir.name) / f"{mode}.log"
        self.latest_summary = {}
        self.stream_path.write_text("", encoding="utf-8")
        self.stream_offset = 0
        self.log_handle = self.log_path.open("w", encoding="utf-8")

        scenario = ROOT / "scenarios" / self.scenario_var.get()
        worker = ROOT / "scripts" / "live_worker.py"
        command = [
            sys.executable, str(worker), "--scenario", str(scenario),
            "--population", str(self.run_settings["population"]),
            "--seed", str(self.run_settings["seed"]), "--mode", mode,
            "--threads", str(self.run_settings["threads"]),
            "--step-delay", f"{self.run_settings['delay_ms'] / 1000.0:.3f}",
            "--stream", str(self.stream_path),
        ]
        if mode == "mpi":
            launcher = self._find_mpi_launcher()
            if launcher is None:
                self._finish_failed("MPI launcher (mpiexec) was not found in this Python environment.")
                return
            command = [launcher, "-n", str(self.run_settings["ranks"]), *command]
        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            self.worker = subprocess.Popen(
                command, cwd=ROOT, stdout=self.log_handle,
                stderr=subprocess.STDOUT, creationflags=creation_flags,
            )
            self.root.after(30, self._poll_worker)
        except Exception as exc:
            self._finish_failed(f"Could not start {mode}: {exc}")

    @staticmethod
    def _find_mpi_launcher() -> str | None:
        candidates = (
            ROOT / ".venv" / "Library" / "bin" / "mpiexec.exe",
            ROOT / ".venv" / "bin" / "mpiexec",
        )
        for candidate in candidates:
            if candidate.is_file():
                return str(candidate)
        return shutil.which("mpiexec")

    def _poll_worker(self) -> None:
        self._read_stream()
        if self.worker is None:
            return
        code = self.worker.poll()
        if code is None:
            self.root.after(30, self._poll_worker)
            return
        self._read_stream()
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        if not hasattr(self, "latest_summary") or self.latest_summary.get("mode") != self.current_mode:
            log_text = self.log_path.read_text(encoding="utf-8", errors="replace")[-1200:] if self.log_path and self.log_path.exists() else ""
            self._finish_failed(log_text.strip() or f"Worker exited with code {code} before sending a summary.")
            return
        self.worker = None
        self._render_summary(self.latest_summary)
        self.summaries[self.current_mode] = self.latest_summary
        self._refresh_comparison_table()
        self._refresh_backend_comparison()
        self.status_var.set(f"{MODE_LABELS[self.current_mode]} finished · {self.latest_summary['evacuated']:,} people evacuated.")
        if self.comparing and self.mode_queue:
            self.root.after(280, self._start_next_mode)
        else:
            self._enable_controls()

    def _read_stream(self) -> None:
        if self.stream_path is None or not self.stream_path.exists():
            return
        with self.stream_path.open("r", encoding="utf-8") as stream:
            stream.seek(self.stream_offset)
            lines = stream.readlines()
            self.stream_offset = stream.tell()
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "frame":
                self._render_frame(event)
            elif event.get("type") == "done":
                self.latest_summary = event["summary"]
            elif event.get("type") == "error":
                self._finish_failed(event.get("message", "Unknown worker error."))
                return

    def _render_frame(self, event: dict) -> None:
        positions = np.asarray(event["positions"], dtype=np.float64)
        active = np.asarray(event["active"], dtype=np.bool_)
        queued = np.asarray(event["queued"], dtype=np.bool_)
        moving = np.asarray(event["moving"], dtype=np.bool_)
        self.moving_scatter.set_offsets(positions[active & moving])
        self.waiting_scatter.set_offsets(positions[active & ~moving & ~queued])
        self.queue_scatter.set_offsets(positions[queued])
        step = int(event["step"])
        row = event.get("row") or {}
        evacuated = int(row.get("total_evacuated", 0))
        population = self.run_settings.get("population", 2000)
        self.values["step"].set(f"{step}  ·  {step * self.scenario_data.step_seconds:,} simulated sec")
        self.values["evacuated"].set(f"{evacuated:,} / {population:,}")
        self.values["remaining"].set(f"{population - evacuated:,}")
        self.values["moving"].set(f"{int(row.get('on_roads', 0)):,}")
        self.values["waiting"].set(f"{int(row.get('waiting_at_intersections', 0)):,}")
        self.values["queue"].set(f"{int(row.get('in_exit_queues', 0)):,} / {int(row.get('peak_exit_queue', 0)):,}")
        self.values["shortcuts"].set(f"{int(row.get('shortcut_entries', 0)):,}")
        self.values["exposure"].set(f"{float(row.get('mean_exposure', 0)):.3f}")
        self.progress.configure(value=(100.0 * evacuated / population) if population else 0)
        self.map_title.configure(text=f"{self.scenario_data.name} · {MODE_LABELS[self.current_mode]} · step {step}")
        self.canvas.draw_idle()

    def _render_summary(self, summary: dict) -> None:
        self.latest_summary = summary
        population = int(summary["population"])
        self.values["evacuated"].set(f"{summary['evacuated']:,} / {population:,}")
        self.values["remaining"].set(f"{summary['remaining']:,}")
        self.values["elapsed"].set(f"{summary['wall_clock_seconds']:.4f} sec")
        self.progress.configure(value=float(summary["evacuation_percent"]))
        mode = summary["mode"]
        if mode == "openmp":
            detail = f"OpenMP CPU threads: {summary.get('threads', self.run_settings.get('threads', 4))}\nMeasured simulator time: {summary['wall_clock_seconds']:.4f} sec"
        elif mode == "cuda":
            gpu = summary.get("gpu", {})
            detail = (
                f"CUDA device: {gpu.get('device', 'NVIDIA GPU')}\n"
                f"Kernel time: {float(gpu.get('kernel_seconds', 0)):.4f} sec\n"
                f"Transfers: {int(gpu.get('host_to_device_bytes', 0)):,} B to GPU · "
                f"{int(gpu.get('device_to_host_bytes', 0)):,} B back"
            )
        elif mode == "mpi":
            mpi = summary.get("mpi", {})
            detail = (
                f"MPI local ranks: {mpi.get('ranks', self.run_settings.get('ranks', 2))}\n"
                f"Collectives: {mpi.get('collective_calls', 0):,} · "
                f"communication: {float(mpi.get('communication_seconds', 0)):.4f} sec\n"
                f"Agents per rank: {mpi.get('rank_agent_counts', [])}"
            )
        else:
            detail = f"Serial reference\nMeasured simulator time: {summary['wall_clock_seconds']:.4f} sec"
        self.mode_detail_var.set(detail)
        self.status_banner.configure(bg="#123a43")

    def _refresh_comparison_table(self) -> None:
        serial = self.summaries.get("serial", {})
        serial_compute = float(serial.get("wall_clock_seconds", 0.0))
        serial_total = float(serial.get("end_to_end_seconds", 0.0))
        for mode, summary in self.summaries.items():
            runtime = float(summary["wall_clock_seconds"])
            end_to_end = float(summary.get("end_to_end_seconds", runtime))
            compute_relation = "SERIAL BASELINE" if mode == "serial" else self._relative_phrase(serial_compute, runtime)
            total_relation = "SERIAL BASELINE" if mode == "serial" else self._relative_phrase(serial_total, end_to_end)
            if mode == "serial":
                workers = "1 process · 1 thread"
            elif mode == "openmp":
                workers = f"{summary.get('threads', self.run_settings.get('threads', 4))} CPU threads"
            elif mode == "cuda":
                workers = str(summary.get("gpu", {}).get("device", "CUDA GPU"))
            else:
                workers = f"{summary.get('mpi', {}).get('ranks', self.run_settings.get('ranks', 2))} MPI ranks"
            values = (
                MODE_LABELS[mode], workers, f"{runtime:.4f} sec", compute_relation,
                f"{end_to_end:.4f} sec", total_relation,
                f"{summary['evacuated']:,} / {summary['population']:,}",
            )
            iid = f"mode-{mode}"
            if self.table.exists(iid):
                self.table.item(iid, values=values)
            else:
                self.table.insert("", "end", iid=iid, values=values)

    @staticmethod
    def _relative_phrase(serial_seconds: float, mode_seconds: float) -> str:
        """Describe a measured time relative to the serial baseline in plain words."""
        if serial_seconds <= 0 or mode_seconds <= 0:
            return "waiting for Serial"
        ratio = serial_seconds / mode_seconds
        if ratio >= 1.05:
            return f"{ratio:.2f}× faster"
        if ratio <= 0.95:
            return f"{1.0 / ratio:.2f}× slower"
        return "about the same"

    def _refresh_backend_comparison(self) -> None:
        serial = self.summaries.get("serial")
        if not serial:
            self.comparison_var.set("Serial is the baseline. Its result will appear first; other methods are compared against it.")
            return
        lines = [
            f"Serial baseline: {serial['wall_clock_seconds']:.4f}s calculation",
            f"Including setup: {serial.get('end_to_end_seconds', serial['wall_clock_seconds']):.4f}s",
        ]
        worker_names = {
            "openmp": f"OpenMP · {self.summaries.get('openmp', {}).get('threads', self.run_settings.get('threads', 4))} CPU threads",
            "cuda": "CUDA · NVIDIA GPU",
            "mpi": f"MPI · {self.summaries.get('mpi', {}).get('mpi', {}).get('ranks', self.run_settings.get('ranks', 2))} local ranks",
        }
        for mode in ("openmp", "cuda", "mpi"):
            summary = self.summaries.get(mode)
            label = worker_names[mode]
            if not summary:
                if self.comparing:
                    lines.append(f"{label}: waiting for run")
                continue
            compute = float(summary["wall_clock_seconds"])
            total = float(summary.get("end_to_end_seconds", compute))
            lines.append(f"{label}: {compute:.4f}s · {self._relative_phrase(float(serial['wall_clock_seconds']), compute)}")
            lines.append(f"  Including setup: {total:.4f}s · {self._relative_phrase(float(serial.get('end_to_end_seconds', serial['wall_clock_seconds'])), total)}")
        lines.extend(("", "Same evacuation work and same result. This compares computer time, not pedestrian speed."))
        self.comparison_var.set("\n".join(lines))

    def _finish_failed(self, message: str) -> None:
        if self.worker is not None and self.worker.poll() is None:
            self.worker.terminate()
        self.worker = None
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None
        mode = self.current_mode or "run"
        self.status_var.set(f"{MODE_LABELS.get(mode, mode)} could not finish. See the message below.")
        if self.comparing and self.mode_queue:
            messagebox.showwarning("Backend could not run", f"{MODE_LABELS.get(mode, mode)} failed:\n\n{message[:1800]}\n\nThe UI will continue with the next selected backend.", parent=self.root)
            self.root.after(200, self._start_next_mode)
        else:
            self._enable_controls()
            messagebox.showerror("Backend could not run", f"{MODE_LABELS.get(mode, mode)} failed:\n\n{message[:2200]}", parent=self.root)

    def _disable_controls(self) -> None:
        self.run_button.configure(state="disabled")
        self.compare_button.configure(state="disabled")
        self.scenario_combo.configure(state="disabled")
        self.mode_combo.configure(state="disabled")
        for control in self.numeric_controls:
            control.configure(state="disabled")

    def _enable_controls(self) -> None:
        self.run_button.configure(state="normal")
        self.compare_button.configure(state="normal")
        self.scenario_combo.configure(state="readonly")
        self.mode_combo.configure(state="readonly")
        for control in self.numeric_controls:
            if isinstance(control, ttk.Scale):
                control.configure(state="normal")
            else:
                control.configure(state="normal")

    def close(self) -> None:
        if self.worker is not None and self.worker.poll() is None:
            if not messagebox.askyesno("Stop the current run?", "A simulation is running. Stop it and close the demo?", parent=self.root):
                return
            self.worker.terminate()
        try:
            self.temp_dir.cleanup()
        except OSError:
            pass
        self.root.destroy()


def main() -> int:
    root = tk.Tk()
    FloodStrideLiveDemo(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
