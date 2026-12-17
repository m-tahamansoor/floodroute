# Phase 8 — Ubuntu run instructions

The Windows matrix and its sanitized summary are in the repository's
`docs/data/` folder. Run the commands below in the Ubuntu environment on this
laptop. The environment capture identifies native Ubuntu versus WSL2. If it
reports WSL2, the Linux runs still validate the backends, but their timing
ratios include WSL2 virtualization and do not represent native-boot Ubuntu
performance.

## 1. Update the Ubuntu clone

```bash
cd ~/floodroute
git pull
source .venv/bin/activate
```

Use the already-created Ubuntu virtual environment from the earlier project
setup. The required Ubuntu dependencies include Python packages, Open MPI, and
CUDA support for the installed NVIDIA driver.

## 2. Capture Ubuntu environment metadata

```bash
python scripts/collect_environment.py --output results/phase8-cross-platform/ubuntu-environment.json
```

This records the OS and Python versions, CPU model/architecture and logical
processor count, NVIDIA GPU/driver/memory, MPI library, and relevant package
versions. It does not record the computer name or account name.

## 3. Run the same five-repeat matrix

Run sequentially; the full matrix takes several minutes and should not overlap
with other benchmarks:

```bash
python scripts/sweep_benchmarks.py --scenario scenarios/heavy_flood_crowded.json --populations 400 2000 8000 --threads 1 2 4 --ranks 1 2 4 --repeats 5 --routing-policy static --output results/phase8-cross-platform/ubuntu
```

The runner checks each parallel history against its same-OS serial reference.
Raw samples remain in the ignored `results/` directory.

## 4. Export and compare

```bash
python scripts/compare_platforms.py export --platform ubuntu --summary results/phase8-cross-platform/ubuntu/scaling_summary.json --environment results/phase8-cross-platform/ubuntu-environment.json
python scripts/compare_platforms.py compare
```

The comparison rejects different scenario, seed, policy, repeats, worker
matrix, missing history matches, or different evacuation step counts. It
writes the cross-platform report and chart under `docs/` and a detailed CSV in
`docs/data/`.

## 5. Save the validated comparison

After the compare command passes, commit and push the generated Ubuntu summary,
environment record, CSV, report, and chart so the final project contains both
OS results:

```bash
git add README.md docs/PROJECT_PLAN.md docs/data/ubuntu_environment.json docs/data/ubuntu_scaling_summary.json docs/data/platform_timing_comparison.csv docs/PHASE8_CROSS_PLATFORM_REPORT.md docs/assets/platform_comparison.png
git commit -m "Record Phase 8 Ubuntu benchmark comparison"
git push
```

If the final comparison reports a mismatch, keep the raw outputs and paste the
complete error plus environment summary before changing benchmark settings.
