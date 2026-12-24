# DEM Granular Column Collapse Validation (`Sphere` vs. `Real` vs. `Virtual`)

This folder provides a fully reproducible, GPU-accelerated **3D Granular Column Collapse DEM benchmark** (following Wei et al., 2018, *Computers and Geotechnics*) verifying that virtual 3D aggregates synthesized by our parallel SHT–PCA framework reproduce both the macroscopic and microscopic mechanical responses of 3D laser-scanned real aggregates.

> **Audited Revision (`v2`)**: All methodological items identified in the independent audit (`DEM颗粒柱坍塌算例复核报告_e4fd723.md`) have been resolved:
> 1. **Zero-penetration paired initial placement**: Shared initial coordinates & orientations across all three groups per seed ($z_{0,\mathrm{mw}} = 341.78\text{ mm}$ for Seed 42), verified per sub-sphere against the floor and all four walls (`min_wall_clearance >= 0.44 mm`, `min_pair_clearance >= 0.30 mm`), with initial snapshots saved (`initial_state.npz`, `initial_clumps.csv`).
> 2. **Strict multi-checkpoint convergence & time-series logging**: Both deposition and collapse record `deposition_history.csv` / `collapse_history.csv` and explicitly distinguish true convergence (`3` consecutive checkpoints with $v_{\max} < 15\text{ mm/s}$, $E_k < 5\times 10^{-7}\text{ J}$, $|\Delta z_{\max}| < 0.05\text{ mm}$) from hitting the time cap. Full 6-DOF velocities (`v_x..v_z`, `w_x..w_z`) are exported.
> 3. **Exact elastic-normal friction mobilization**: The CUDA contact kernel (`linear_contact_model.cu`) directly exports `fn_e_out`, `fn_d_out`, `ft_mag_out`, `is_sliding_out`, and `overlap_out` as per-contact wildcards, computing exact elastic $I_m = f_t^e / (\mu f_n^e) \in [0, 1]$ with **`0.000%`** raw $>1$ artifacts.
> 4. **Upgraded geometric & statistical definitions**: Dual-definition core porosity (nominal volume vs. exact z-clipped sub-sphere union), true rotated sub-sphere top-surface repose angle averaged across 7 bin widths (`2.0–5.0 mm`), unrounded difference calculations, and quasi-static contact overlap verification ($\delta_{\max}/D_{\mathrm{eq}} \le 0.007\% \ll 1\%$).

---

## Directory Layout

- **Plan A (Primary Audited Single-Seed Results — Seed 42)**:
  - `results/{sphere,real,virtual}/`: Initial, deposited, and collapsed states, contact wildcards, time-series histories, and `dem_metrics.json`.
  - `results/comparison/`: Publication-grade 300 DPI figures, `table4_dem_summary.{csv,md}`, `repose_angle_sensitivity.csv`, and `fig_convergence_history.{pdf,png}`.
- **Plan B (Supplementary 3-Seed Paired Trials — Seeds 42, 43, 44)**:
  - `results/multiseed/{seed43,seed44}/{sphere,real,virtual}/`: Independent paired random-seed runs.
  - `results/multiseed/comparison/`: 3-seed `Mean ± SD` summary tables, paired difference intervals, figures, and `PlanB_MultiSeed_Report.md` (kept cleanly separated from Plan A).

---

## Quick Start

Requires the `jaxfem` conda environment with `DEME` (Chrono::DEM-Engine), `trimesh`, `open3d`, `pyvista`, and `CUDA_HOME=/usr`.

```bash
# 1. Build multi-sphere clumps (Real 100 + Virtual 1,000, ~2.5 min)
/home/zjr/anaconda3/envs/jaxfem/bin/python DEM-validation/scripts/build_clumps.py --mode real --workers 16
/home/zjr/anaconda3/envs/jaxfem/bin/python DEM-validation/scripts/build_clumps.py --mode virtual --workers 16

# 2. Run Plan A (Seed 42) GPU DEM Collapse for all 3 groups
export CUDA_HOME=/usr
PY=/home/zjr/anaconda3/envs/jaxfem/bin/python
$PY DEM-validation/scripts/run_dem_collapse.py --group sphere  --output_dir DEM-validation/results/sphere  --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 2.40
$PY DEM-validation/scripts/run_dem_collapse.py --group real    --clump_npz DEM-validation/clumps/real_100/clumps_real.npz        --output_dir DEM-validation/results/real    --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 2.40
$PY DEM-validation/scripts/run_dem_collapse.py --group virtual --clump_npz DEM-validation/clumps/virtual_1000/clumps_virtual.npz --output_dir DEM-validation/results/virtual --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 2.40

# 3. Generate Plan A summary tables & 300 DPI figures
$PY DEM-validation/scripts/phase3_compare_and_plot.py
```

---

## Key Simulation Parameters & Disclosure

| Parameter | Value | Notes |
|---|---|---|
| Particles per group | `1,000` | Paired $D_{\mathrm{eq}} \sim \mathcal{U}(1.2, 3.6)\text{ mm}$, $\rho = 2600\text{ kg/m}^3$, shared $z_{0,\mathrm{mw}} = 341.78\text{ mm}$ |
| Clump representation | Real: `79.23` sph/clump (`89.77%` vol)<br>Virtual: `71.99` sph/clump (`89.85%` vol) | Signed-distance multi-sphere greedy packing (`r_min/D_eq = 0.08`, max `80` sph/clump) |
| Contact law (`linear_contact_model.cu`) | PFC3D-equivalent linear elastic + Coulomb cutoff | $k_n = k_s = 2\times 10^5\text{ N/m}$ (particle, effective series $10^5\text{ N/m}$), $k_{\mathrm{wall}} = 2\times 10^7\text{ N/m}$, $\mu = 0.5$ (particles & floor), $\mu_{\mathrm{side}} = 0.0$, $\zeta_n = 0.3$, zero rolling resistance |
| Velocity damping & time step | $c_{\mathrm{bg}} = 5 \to 30\text{ s}^{-1}$ at $t=0.60\text{ s}$, $\Delta t = 7.5\times 10^{-7}\text{ s}$ | Velocity-proportional quasi-static damping (distinct from PFC force-proportional local damping); verified rigid-contact overlap $\delta_{\max}/D_{\mathrm{eq}} \le 0.007\% \ll 1\%$ |
| Source dataset traceability | `data/generation/1.obj .. 100.obj` | Note: `22.obj` and `23.obj` in the raw scan dataset share identical mesh geometry (`15,132,328` bytes); retained unmodified for reproducibility with the parent dataset |

---

## Plan A Validation Results (Seed 42, Audited)

### Quantitative Comparison (`table4_dem_summary.md`)

All differences are computed from unrounded floats before formatting. `Real` and `Virtual` both strictly converged (`3/3` consecutive quiet checkpoints) at $t_{\mathrm{col}} = 1.650\text{ s}$ ($v_{\max} = 4.83$ and $7.80\text{ mm/s}$, $E_k = 4.36\times 10^{-10}$ and $2.57\times 10^{-10}\text{ J}$). `Sphere` reached quasi-static pile equilibrium ($E_k = 6.63\times 10^{-8}\text{ J}$, $v_{99} = 6.56\text{ mm/s}$, median $0.18\text{ mm/s}$, $z_{\max}$ frozen for $0.55\text{ s}$) while 4 isolated zero-rolling-resistance toe spheres remained gently rolling at $t_{\mathrm{col}} = 2.400\text{ s}$.

| Metric | Sphere | Real | Virtual | `\|Virtual - Real\|` | Rel. Diff (%) |
|---|---:|---:|---:|---:|---:|
| Avg. sub-spheres / clump | 1.00 | 79.23 | 71.99 | 7.24 | 9.14% |
| Clump volume coverage (%) | 100.00 | 89.77 | 89.85 | 0.07 pp | 0.08% |
| Settled column height $H_0$ (mm) | 69.27 | 63.57 | 63.62 | 0.05 | 0.08% |
| Core porosity (clipped sub-sphere union) $n_0^{\mathrm{union}}$ | 0.4202 | 0.4356 | 0.4368 | 0.0012 | 0.27% |
| Core porosity (nominal mesh vol.) $n_0^{\mathrm{nom}}$ | 0.4225 | 0.3729 | 0.3716 | 0.0013 | 0.35% |
| Final crest height $H_{99}$ (true top, mm) | 22.70 | 30.86 | 29.86 | 1.00 | 3.25% |
| Runout distance $L_{98}$ (true front, mm) | 76.66 | 46.45 | 47.32 | 0.87 | 1.86% |
| Maximum runout $L_{\max}$ (true front, mm) | 85.55 | 53.87 | 54.35 | 0.48 | 0.88% |
| **Stable repose angle $\theta_r$ (7-bin mean, °)** | **15.33** | **32.36** | **32.15** | **0.20** | **0.63%** |
| Mean particle displacement (mm) | 36.99 | 23.59 | 24.16 | 0.56 | 2.39% |
| Coordination number $Z$ | 3.394 | 4.166 | 4.122 | 0.044 | 1.06% |
| Mean elastic mobilization $\bar{I}_m$ | 0.6013 | 0.7919 | 0.7649 | 0.0270 | 3.40% |
| **High elastic mobilization $P(I_m \ge 0.8)$ (%)** | **35.89** | **60.89%** | **56.11%** | **4.79 pp** | **7.86%** |
| Active sliding contact fraction $P_{\mathrm{sliding}}$ (%) | 27.58% | 38.54% | 32.34% | 6.19 pp | 16.07% |
| Max contact overlap ratio $\delta_{\max}/D_{\mathrm{eq}}$ (%) | 0.005% | 0.006% | 0.007% | 0.001 pp | — |
| 3D fabric anisotropy $a_c^{\mathrm{3D}}$ | 0.663 | 1.545 | 1.472 | 0.074 | 4.76% |
| 2D X–Z fabric anisotropy $a_c^{\mathrm{2D}}$ | 0.180 | 0.537 | 0.514 | 0.022 | 4.14% |

*(3D contact fabric principal direction angle difference between Real and Virtual: **3.88°**.)*

### Macroscopic 3D Collapsed Slopes
![3D Collapsed Slopes](results/comparison/fig13_collapse_3d_slopes.png)

### Microscopic Contact Mechanics (Exact Elastic $I_m$ & 3D Contact Fabric)
![Elastic Mobilization and 3D Contact Fabric](results/comparison/fig14_combined_im_and_fabric.png)

### Convergence Verification ($v_{\max}(t)$ and Total $E_k(t)$)
![Convergence History](results/comparison/fig_convergence_history.png)

For detailed physical explanations, audit traceability, and sensitivity analysis, see [`DEM_Validation_Report.md`](DEM_Validation_Report.md). For 3-seed paired statistical equivalence results (Plan B), see [`results/multiseed/comparison/PlanB_MultiSeed_Report.md`](results/multiseed/comparison/PlanB_MultiSeed_Report.md).
