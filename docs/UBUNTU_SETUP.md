# Ubuntu setup and run guide

The Windows version was the initial development environment. The repository has now been cloned and checked on Ubuntu, including the serial, OpenMP, CUDA, and two-rank MPI modes. Five-repeat 8,000-person results are in [UBUNTU_BENCHMARK_RESULTS.md](UBUNTU_BENCHMARK_RESULTS.md).

## 1. Install system tools

In a terminal:

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip openmpi-bin libopenmpi-dev
```

For CUDA mode, install a Linux NVIDIA driver that supports the laptop GPU, then check that Ubuntu can see it:

```bash
nvidia-smi
```

The CUDA Python package is installed from the requirements file. If the installed driver is too old for the CUDA package selected there, install a compatible driver or adjust the CUDA package version before running that mode.

## 2. Create the Python environment

From the repository folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-ubuntu.txt
```

The Windows-only Intel MPI runtime is kept out of the Ubuntu requirements file. Ubuntu uses the Open MPI packages from `apt` with `mpi4py` from Python requirements.

## 3. Check the serial reference and OpenMP

```bash
python run_project.py --mode serial --scenario scenarios/heavy_flood.json
python run_project.py --mode openmp --threads 4 --scenario scenarios/heavy_flood.json
```

## 4. Check CUDA and MPI

```bash
python run_project.py --mode cuda --scenario scenarios/heavy_flood.json
mpiexec -n 2 python run_project.py --mode mpi --scenario scenarios/heavy_flood.json
```

Open MPI may refuse to run as root; use a normal user account. If a laptop has fewer than two available CPU cores, select a smaller rank/thread count.

## 5. Reproduce a comparison and animation

```bash
python scripts/benchmark.py --scenario scenarios/heavy_flood_crowded.json --repeats 5 --threads 4 --ranks 2
python run_project.py --mode serial --scenario scenarios/heavy_flood.json --animate
```

Benchmark results and run outputs are written under `results/`. The benchmark checks per-step output against serial before it reports medians.

## 6. Run the final Windows/Ubuntu comparison

The Phase 8 Windows baseline and exact Ubuntu commands are documented in the
[cross-platform run guide](PHASE8_CROSS_PLATFORM_GUIDE.md). Run that complete
matrix after pulling the latest repository so both operating systems use the
same scenario, seed, populations, worker counts, and repeat count.
