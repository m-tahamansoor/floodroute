# FloodStride five-minute course demonstration

## Before class

Open a terminal at the repository root and use the project virtual environment. Open the saved animated map and scaling dashboard so the long benchmark matrix does not need to run during the talk.

Have these files ready:

- [Flood map animation](assets/floodstride_heavy_flood.gif)
- [Scaling dashboard](assets/scaling_dashboard.png)
- [Communication and transfer chart](assets/scaling_costs.png)
- [Detailed measurements](PHASE7_VISUALIZATION_REPORT.md)

## Run order

### 1. Introduce the model

Explain that the map is a fictional district on a 12 by 8 intersection grid. The west side has heavier flooding and several sections of the main road are closed. Shortcuts lead around some closures. Ten small gate exits create queues.

Say that the animation shows simulated streets and people. It does not show real CPU cores or GPU activity.

### 2. Show the serial reference

Windows CMD:

    .\.venv\Scripts\python.exe run_project.py --mode serial --scenario scenarios\heavy_flood_crowded.json --population 400 --output results\phase9-demo-serial

Ubuntu shell:

    python run_project.py --mode serial --scenario scenarios/heavy_flood_crowded.json --population 400 --output results/phase9-demo-serial

Point out the evacuated count, step count, queue size, shortcut use, simulation time, and end-to-end time. The command writes a summary JSON and a step-history CSV under results.

### 3. Show one parallel run

Windows OpenMP:

    .\.venv\Scripts\python.exe run_project.py --mode openmp --threads 4 --scenario scenarios\heavy_flood_crowded.json --population 400 --output results\phase9-demo-openmp

Ubuntu OpenMP:

    python run_project.py --mode openmp --threads 4 --scenario scenarios/heavy_flood_crowded.json --population 400 --output results/phase9-demo-openmp

Open the serial and OpenMP histories or run the benchmark command to verify the match:

    .\.venv\Scripts\python.exe scripts\benchmark.py --scenario scenarios\heavy_flood.json --population 400 --repeats 1 --threads 4 --ranks 2 --output results\phase9-demo-check

The command checks backend histories against serial and prints whether they match.

### 4. Explain the measured result

Open the static-routing scaling dashboard and the communication-cost chart. Focus on 8,000 people. OpenMP with four threads reduced both measured time boundaries. CUDA took longer because transfer and setup costs outweighed the kernel savings. MPI worked across local processes but more ranks did not improve this one-laptop workload.

State that results come from five repeats, and the charts report medians. The full sweep is not part of the live demonstration.

### 5. Close with scope

State that MPI ranks share one laptop. The Ubuntu benchmark ran under WSL2, so its timing includes virtualization overhead. FloodStride is an educational synthetic model, not an evacuation-planning tool.

## Expected demonstration evidence

- Serial and OpenMP both complete the 400-person sample.
- Benchmark output reports that parallel histories match serial.
- Each run writes its summary JSON and history CSV under results.
- The saved charts separate simulation time from setup-inclusive time and show CUDA transfer or MPI communication costs.

