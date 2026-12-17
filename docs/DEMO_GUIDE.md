# FloodStride five-minute demonstration

This guide shows the fictional flood district, one evacuation, and the
measured performance differences between the serial, OpenMP, CUDA, and local
MPI implementations. Run commands from the repository root.

## 1. Explain the map

Open the animated map at [the project animation](assets/floodstride_heavy_flood.gif).
Blue areas represent flood water, red road sections are closed, orange lines
are pedestrian shortcuts, green markers are small exit gates, yellow markers
are pedestrians, and purple markers show people queued at exits. These are
objects in the simulation; the animation does not depict laptop CPU cores or
GPU activity.

## 2. Run a short evacuation

On Windows:

```bat
.\.venv\Scripts\python.exe run_project.py --mode serial --scenario scenarios\heavy_flood_crowded.json --population 400 --routing-policy static --animate
```

On Ubuntu:

```bash
python run_project.py --mode serial --scenario scenarios/heavy_flood_crowded.json --population 400 --routing-policy static --animate
```

The program reports how many people leave, how many steps the simulation
takes, exit queues, shortcut use, flood exposure, and elapsed time. FloodStride
is an educational synthetic model, not real evacuation advice.

## 3. Compare the parallel backends

The [scaling dashboard](assets/scaling_dashboard.png) summarizes five-repeat
measurements for 400, 2,000, and 8,000 pedestrians. It separates simulation
time from setup-inclusive end-to-end time. Speedup is computed against the
paired serial run using the same population, seed, scenario, and routing
policy. Runtime panels use a logarithmic time axis so small and large cases
remain visible. The horizontal 1× line means equal time to serial.

OpenMP labels are CPU thread counts. MPI labels are local processes on this
same laptop, not computers connected over a network. CUDA uses the laptop's
NVIDIA GPU. The plotted timing results are specific to this machine and run
environment; small workloads can be dominated by setup, JIT, launch, and data
transfer costs.

## 4. Explain measured communication and transfer costs

The [parallel overhead chart](assets/scaling_costs.png) separates MPI
communication time and CUDA kernel, host-to-device, and device-to-host times.
It also shows bytes transferred in each CUDA direction. The GPU and MPI
panels help explain why a parallel backend may have a slower end-to-end time
even when its core calculation is fast. CUDA kernel and transfer times are
measured components; they are not a complete breakdown of all setup costs.

The underlying source data is the ignored local file
`results/phase7-static-sweep/scaling_summary.json`. Recreate it with the
five-repeat command below, then regenerate both images. This full sweep takes
longer than the live presentation, so use the saved charts during a short
class demo.

On Windows:

```bat
.\.venv\Scripts\python.exe scripts\sweep_benchmarks.py --scenario scenarios\heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5 --routing-policy static --output results\phase7-static-sweep
.\.venv\Scripts\python.exe scripts\plot_scaling.py
```

On Ubuntu:

```bash
python scripts/sweep_benchmarks.py --scenario scenarios/heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5 --routing-policy static --output results/phase7-static-sweep
python scripts/plot_scaling.py
```

The chart builder checks that the complete worker/population matrix exists,
all histories match serial, and required CUDA/MPI measurements are present
before drawing. Keep benchmark runs sequential on this one laptop so
simultaneous CPU/GPU work does not distort the timings.
