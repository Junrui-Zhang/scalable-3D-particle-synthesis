# DEM Validation — 3D Granular Column Collapse

GPU-accelerated **Discrete Element Method (DEM)** validation verifying that virtual aggregates synthesized by `scalable-3D-particle-synthesis` exhibit mechanical behavior equivalent to real scanned aggregates. Following Wei et al. (2018, *Computers and Geotechnics*), we compare three 1,000-particle assemblies (`Sphere`, `Real`, and `Virtual`) under identical gravity deposition and instantaneous wall-removal collapse.

> For a detailed Chinese walkthrough and glossary of DEM terminology, see [DEM_Validation_Report.md](DEM_Validation_Report.md).

## Requirements

- NVIDIA CUDA GPU + `DEME` (`pip install DEME`; on Ubuntu with system CUDA headers, prefix runs with `CUDA_HOME=/usr`)
- Python packages: `numpy`, `scipy`, `pandas`, `trimesh`, `open3d`, `matplotlib`, `pyvista`
- Inputs from the main pipeline: `./data/generation/*.obj` (100 real scans) and `./results/generation/re_coor_fibonacci_sampling/re_coor.npy` (1,000 virtual particles)

## Usage

Run all commands from the **repository root**.

### 1. Build Multi-Sphere Clump Templates (Bubble Packing)

```bash
# 100 real scanned aggregates (Taghavi phi=135 deg, rho=0.25)
python DEM-validation/scripts/build_clumps.py \
  --source real \
  --input_path ./data/generation \
  --output_dir ./DEM-validation/clumps/real_100 \
  --phi_deg 135 --rho_min 0.25 --max_spheres 150

# 1,000 unique virtual aggregates (12 parallel workers)
OMP_NUM_THREADS=1 python DEM-validation/scripts/build_clumps.py \
  --source virtual \
  --input_path ./results/generation/re_coor_fibonacci_sampling \
  --output_dir ./DEM-validation/clumps/virtual_1000 \
  --phi_deg 135 --rho_min 0.25 --max_spheres 150 --workers 12
```

### 2. Run GPU Deposition & Wall-Removal Collapse

Uses a custom PFC3D-equivalent linear spring-dashpot + Coulomb friction CUDA kernel ([`scripts/linear_contact_model.cu`](scripts/linear_contact_model.cu)) with identical parameters across all three groups (`15 mm × 15 mm` base, `D_eq ∈ [1.2, 3.6] mm`, `ρ = 2600 kg/m³`, `kn = ks = 2×10⁵ N/m`, wall `2×10⁷ N/m`, `μ = 0.5`, zero rolling resistance, `dt = 7.5×10⁻⁷ s`):

```bash
# Real (100 real clumps reused 10x with random orientations = 1,000 particles)
CUDA_HOME=/usr python DEM-validation/scripts/run_dem_collapse.py \
  --group real --clump_npz ./DEM-validation/clumps/real_100/clumps_real.npz \
  --output_dir ./DEM-validation/results/real \
  --kn 2.0e5 --kn_wall 2.0e7 --mu 0.5 --mu_side 0.0 --damp_ratio 0.3 \
  --bg_damp_fall 5.0 --bg_damp 30.0 --t_damp_switch 0.45 \
  --dt 7.5e-7 --t_deposit 0.75 --t_collapse 0.75

# Virtual (1,000 unique virtual clumps)
CUDA_HOME=/usr python DEM-validation/scripts/run_dem_collapse.py \
  --group virtual --clump_npz ./DEM-validation/clumps/virtual_1000/clumps_virtual.npz \
  --output_dir ./DEM-validation/results/virtual \
  --kn 2.0e5 --kn_wall 2.0e7 --mu 0.5 --mu_side 0.0 --damp_ratio 0.3 \
  --bg_damp_fall 5.0 --bg_damp 30.0 --t_damp_switch 0.45 \
  --dt 7.5e-7 --t_deposit 0.75 --t_collapse 0.75

# Sphere (1,000 ideal spheres baseline)
CUDA_HOME=/usr python DEM-validation/scripts/run_dem_collapse.py \
  --group sphere --output_dir ./DEM-validation/results/sphere \
  --kn 2.0e5 --kn_wall 2.0e7 --mu 0.5 --mu_side 0.0 --damp_ratio 0.3 \
  --bg_damp_fall 5.0 --bg_damp 30.0 --t_damp_switch 0.45 \
  --dt 7.5e-7 --t_deposit 0.75 --t_collapse 0.75
```

### 3. Extract Metrics & Generate Comparison Figures

```bash
for g in real virtual sphere; do
  python DEM-validation/scripts/analyze_phase1_real.py --result_dir ./DEM-validation/results/$g --mu 0.5
done

python DEM-validation/scripts/phase3_compare_and_plot.py
```

Outputs summary tables (`table4_dem_summary.csv`/`.md`) and 300 DPI `.png`/`.pdf` figures to [`results/comparison/`](results/comparison).

## Validation Results

All three groups share identical particle count (`N = 1,000`), solid volume (`9.017 cm³`), and contact parameters. `Virtual` closely matches `Real` across every macro- and micro-mechanical metric while showing substantially stronger geometric interlocking than `Sphere`:

| Metric | Sphere | Real | Virtual | `\|Virtual − Real\|` |
|---|---:|---:|---:|---:|
| Avg. sub-spheres / clump | 1.00 | 79.23 | 71.99 | 7.24 |
| Clump volume coverage (%) | 100.00 | 89.77 | 89.85 | 0.08% |
| Core initial porosity $n_0$ | 0.4495 | **0.3834** | **0.3827** | **0.0007 (0.19%)** |
| Final crest height $H_\infty$ (mm) | 24.42 | **30.75** | **30.96** | **0.21 (0.70%)** |
| Runout distance $L_{98}$ (mm) | 65.85 | **45.10** | **46.75** | 1.65 (3.65%) |
| **Stable repose angle $\theta_r$ (°)** | **17.17°** | **32.80°** | **31.85°** | **0.95°** |
| Coordination number $Z$ | 2.69 | **4.05** | **3.93** | 0.12 (2.96%) |
| **High mobilization $P(I_m \ge 0.8)$ (%)** | **45.16%** | **58.43%** | **57.23%** | **1.20 pp** |
| **3D fabric anisotropy $a_c^{\text{3D}}$** | **0.980** | **1.614** | **1.802** | ~1.7–1.8× Sphere |

<p align="center">
  <img src="results/comparison/fig13_collapse_3d_slopes.png" alt="3D collapsed slopes and displacement fields" width="880"/><br/>
  <sub><em>Final collapsed 3D slopes and displacement fields: (a) Sphere, (b) Real, and (c) Virtual.</em></sub>
</p>

<p align="center">
  <img src="results/comparison/fig14_combined_im_and_fabric.png" alt="Friction mobilization Im and 3D contact normal fabric" width="880"/><br/>
  <sub><em>(a) Inter-particle friction mobilization index I<sub>m</sub> distribution; (b–d) Equal-solid-angle 3D contact normal polar distributions.</em></sub>
</p>

## Directory Layout

- [`scripts/`](scripts) — Clump generator (`build_clumps.py`), linear contact CUDA kernel (`linear_contact_model.cu`), GPU DEM runner (`run_dem_collapse.py`), and analysis/plotting scripts.
- [`clumps/`](clumps) — Pre-built normalized clump templates (`real_100/`, `virtual_1000/`).
- [`results/`](results) — Per-group DEM states (`sphere/`, `real/`, `virtual/`) and publication-ready comparison tables/figures (`comparison/`).
- [`DEM_Validation_Report.md`](DEM_Validation_Report.md) — Detailed Chinese technical report and terminology guide.
