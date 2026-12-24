# DEM Granular Column Collapse Validation (`Sphere` vs. `Real` vs. `Virtual`)

This folder provides a reproducible, GPU-accelerated **3D Granular Column Collapse DEM benchmark** (following Wei et al., 2018, *Computers and Geotechnics*) comparing the macroscopic and microscopic mechanical responses of ideal spheres (`Sphere`), 3D laser-scanned real aggregates (`Real`), and virtual 3D aggregates synthesized by our parallel SHT–PCA framework (`Virtual`).

> **Audited Revision (`v3`, Plan A — Seed 42)**: All technical and documentation items identified in the independent audits (`e4fd723` and `787c16d`) have been resolved for Plan A:
> 1. **Exact unified-frame rigid-body velocity convergence (`v + R(ω_local × r_local)`)**: Bypasses DEME 3.2.0's built-in `clump_max_absv` coordinate bug by querying `DEME.Tracker` directly at every `0.025 s` checkpoint, logging `(vmax_mps, vmax_clump_id, vmax_subsphere_id, n_subspheres_over_tol, ke_J)`, and saving **all 3 consecutive quiet checkpoint CSV snapshots** (`dep_conv_check_{1,2,3}.csv` and `col_conv_check_{1,2,3}.csv`) for independent audit. All three groups (`Sphere`, `Real`, `Virtual`) strictly converged (`3/3` consecutive checkpoints with $v_{\max} < 15\text{ mm/s}$, $E_k < 5\times 10^{-7}\text{ J}$, and $|\Delta z_{\max}| < 0.05\text{ mm}$ during collapse).
> 2. **Fixed CSV rotational kinetic energy**: Uses exported local principal-frame angular velocities directly ($\frac{1}{2}\sum I_i \omega_i^2$), matching solver total kinetic energy to $<10^{-6}$ relative difference.
> 3. **Zero-penetration paired initial placement**: Shared particle sizes, masses, positions, and orientations across all three groups ($z_{0,\mathrm{mw}} = 341.78\text{ mm}$ for Seed 42; minimum wall clearance $\ge 0.440\text{ mm}$; minimum pairwise bounding-sphere clearance $\ge 0.300\text{ mm}$), with initial snapshots saved (`initial_state.npz`, `initial_clumps.csv`).
> 4. **Exact elastic-normal friction mobilization & dual-definition geometry**: CUDA contact wildcards export `fn_e_out`, `fn_d_out`, `ft_mag_out`, `is_sliding_out`, and `overlap_out` (with `0.000%` contacts exceeding $I_m > 1 + 10^{-4}$ tolerance); reports both nominal-volume and z-clipped sub-sphere-union core porosity, and 7-bin-width (`2.0–5.0 mm`) rotated sub-sphere top-surface repose angles with unrounded difference calculations.

---

## Directory Layout

- **Plan A (Primary Audited Single-Seed Results — Seed 42, `v3`)**:
  - `results/{sphere,real,virtual}/`: Initial, deposited, collapsed, and 3-consecutive-checkpoint convergence CSVs, contact wildcards, time-series histories, and `dem_metrics.json`.
  - `results/comparison/`: Publication-grade 300 DPI figures (`deposition-3d-columns`, `collapse-3d-slopes`, `mobilization-Im`, `3d-contact-fabric`, `combined-im-and-fabric`, `collapse-kinetic-energy`, `convergence-history`, `dem-collapse-schematic` in `.pdf`/`.png`), `table4_dem_summary.{csv,md}`, and `repose_angle_sensitivity.csv`.
- **Plan B (Supplementary 3-Seed Paired Trials — Seeds 42, 43, 44)**:
  - `results/multiseed/{seed43,seed44}/{sphere,real,virtual}/` and `results/multiseed/comparison/` (kept cleanly separated from Plan A; note that Seed 43/44 runs are currently from the `v2` pass).

---

## Quick Start & Reproducibility

Requires Python 3.11+ with `DEME` (Chrono::DEM-Engine 3.2.0), `numpy`, `pandas`, `scipy`, `trimesh`, `open3d`, `pyvista`, and `CUDA_HOME=/usr` (or your system CUDA include root).

```bash
# Optional: Rebuild multi-sphere clump templates into a separate directory (existing audited templates
# are already provided in DEM-validation/clumps/; note that build_clumps.py Voronoi surface sampling
# does not fix a per-mesh seed, so use the committed NPZ files for exact bit-level reproduction).
python DEM-validation/scripts/build_clumps.py --source real \
  --input_path data/generation --output_dir review-rebuild/real_100 \
  --phi_deg 135 --rho_min 0.25 --max_spheres 150

python DEM-validation/scripts/build_clumps.py --source virtual \
  --input_path results/generation/re_coor_fibonacci_sampling \
  --output_dir review-rebuild/virtual_1000 \
  --phi_deg 135 --rho_min 0.25 --max_spheres 150 --workers 12

# 1. Run Plan A (Seed 42) GPU DEM Collapse using the committed clump templates
export CUDA_HOME=/usr
python DEM-validation/scripts/run_dem_collapse.py --group sphere  --output_dir DEM-validation/results/sphere  --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 4.50
python DEM-validation/scripts/run_dem_collapse.py --group real    --clump_npz DEM-validation/clumps/real_100/clumps_real.npz        --output_dir DEM-validation/results/real    --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 2.60
python DEM-validation/scripts/run_dem_collapse.py --group virtual --clump_npz DEM-validation/clumps/virtual_1000/clumps_virtual.npz --output_dir DEM-validation/results/virtual --seed 42 --t_damp_switch 0.60 --t_deposit 1.30 --t_collapse 2.60

# 2. Recompute all quantitative tables & 2D figures (does NOT require upstream re_coor.npy)
python DEM-validation/scripts/phase3_compare_and_plot.py --skip_3d_render
#    (Optional fast single-figure re-renders: --only_ke, --only_schematic, --only_fig13, --only_deposition, --only_fig14)

# 3. Full figure generation including 3D stone renderings (requires upstream
#    results/generation/re_coor_fibonacci_sampling/re_coor.npy generated by the main SHT pipeline)
python DEM-validation/scripts/phase3_compare_and_plot.py
```

---

## Key Simulation Parameters & Disclosure

| Parameter | Value | Notes |
|---|---|---|
| Particles per group | `1,000` | Paired $D_{\mathrm{eq}} \sim \mathcal{U}(1.2, 3.6)\text{ mm}$, $\rho = 2600\text{ kg/m}^3$, shared $z_{0,\mathrm{mw}} = 341.78\text{ mm}$ |
| Clump representation | Real: `79.23` sph/clump (range `34–150`, `89.77%` vol)<br>Virtual: `71.99` sph/clump (range `27–150`, `89.85%` vol) | Voronoi medial-axis bubble packing (`phi_deg = 135°`, `rho_min = r_min/r_max = 0.25`, `max_spheres = 150`) |
| Contact law (`linear_contact_model.cu`) | PFC3D-equivalent linear elastic + Coulomb cutoff | $k_n = k_s = 2\times 10^5\text{ N/m}$ (particle; effective series $10^5\text{ N/m}$), $k_{\mathrm{wall}} = 2\times 10^7\text{ N/m}$, $\mu = 0.5$ (particles & floor), $\mu_{\mathrm{side}} = 0.0$, $\zeta_n = 0.3$, zero rolling resistance |
| Velocity damping & time step | $c_{\mathrm{bg}} = 5 \to 30\text{ s}^{-1}$ at $t=0.60\text{ s}$, $\Delta t = 7.5\times 10^{-7}\text{ s}$ | Velocity-proportional damping (distinct from PFC force-proportional local damping). End-of-collapse max overlap ratio $\delta_{\max}/\min(D_{\mathrm{eq},A},D_{\mathrm{eq},B}) \le 0.011\%$ (stiffness/damping sensitivity study not yet run) |
| Source dataset traceability | `data/generation/1.obj .. 100.obj` | Note: `22.obj` and `23.obj` in the raw scan dataset share identical mesh geometry (`15,132,328` bytes); retained unmodified for traceability with the parent dataset |

---

## Plan A Validation Results (Seed 42, `v3` Audited)

### Quantitative Comparison (`table4_dem_summary.md`)

All differences are computed from unrounded floats before formatting. **All three groups strictly passed 3 consecutive quiet checkpoints** under exact unified-frame rigid-body velocity $v + \mathbf{R}(\boldsymbol{\omega}_{\mathrm{local}} \times \mathbf{r}_{\mathrm{local}}) < 15\text{ mm/s}$ and total kinetic energy $< 5\times 10^{-7}\text{ J}$: `Sphere` at $t_{\mathrm{col}}=3.325\text{ s}$ ($v_{\max}=7.13\text{ mm/s}$, $E_k=2.07\times 10^{-8}\text{ J}$), `Real` at $t_{\mathrm{col}}=1.125\text{ s}$ ($v_{\max}=11.09\text{ mm/s}$, $E_k=7.49\times 10^{-10}\text{ J}$), and `Virtual` at $t_{\mathrm{col}}=0.925\text{ s}$ ($v_{\max}=12.43\text{ mm/s}$, $E_k=7.59\times 10^{-10}\text{ J}$).

| Metric | Sphere | Real | Virtual | `\|Virtual - Real\|` | Rel. Diff (%) |
|---|---:|---:|---:|---:|---:|
| Avg. sub-spheres / clump | 1.00 | 79.23 | 71.99 | 7.24 | 9.14% |
| Clump volume coverage (%) | 100.00 | 89.77 | 89.85 | 0.07 pp | 0.08% |
| Settled column height $H_0$ (mm) | 69.40 | 63.65 | 63.53 | 0.12 | 0.20% |
| Core porosity (clipped sub-sphere union) $n_0^{\mathrm{union}}$ | 0.4255 | 0.4375 | 0.4358 | 0.0017 | 0.39% |
| Core porosity (nominal mesh vol.) $n_0^{\mathrm{nom}}$ | 0.4267 | 0.3781 | 0.3716 | 0.0065 | 1.72% |
| Final crest height $H_{99}$ (true top, mm) | 22.11 | 30.36 | 30.14 | 0.22 | 0.73% |
| Runout distance $L_{98}$ (true front, mm) | 77.82 | 48.23 | 48.91 | 0.68 | 1.41% |
| Maximum runout $L_{\max}$ (true front, mm) | 86.77 | 53.91 | 54.29 | 0.37 | 0.69% |
| **Stable repose angle $\theta_r$ (7-bin mean, °)** | **14.21** | **32.00** | **31.64** | **0.35** | **1.10%** |
| Mean particle displacement (mm) | 38.09 | 24.24 | 24.29 | 0.05 | 0.19% |
| Coordination number $Z$ | 3.292 | 4.022 | 4.154 | 0.132 | 3.28% |
| Mean elastic mobilization $\bar{I}_m$ | 0.6517 | 0.7870 | 0.7735 | 0.0134 | 1.71% |
| **High elastic mobilization $P(I_m \ge 0.8)$ (%)** | **41.37** | **60.34** | **57.40** | **2.94 pp** | **4.87%** |
| Active sliding contact fraction $P_{\mathrm{sliding}}$ (%) | 33.48 | 38.56 | 32.20 | 6.36 pp | 16.50% |
| End-of-collapse max overlap $\delta_{\max}/D_{\mathrm{eq},\min}$ (%) | 0.003 | 0.011 | 0.006 | 0.005 pp | — |
| 3D fabric anisotropy $a_c^{\mathrm{3D}}$ | 0.653 | 1.708 | 1.508 | 0.199 | 11.68% |
| 2D X–Z fabric anisotropy $a_c^{\mathrm{2D}}$ | 0.197 | 0.606 | 0.543 | 0.063 | 10.42% |

*(3D contact fabric principal direction angle difference between Real and Virtual: **3.17°**; elastic $I_m > 1 + 10^{-4}$ exceedance rate: **0.000%**.)*

### Macroscopic 3D Collapsed Slopes
![3D Collapsed Slopes](results/comparison/collapse-3d-slopes.png)

### Microscopic Contact Mechanics (Exact Elastic $I_m$ & 3D Contact Fabric)
![Elastic Mobilization and 3D Contact Fabric](results/comparison/combined-im-and-fabric.png)

### Convergence Verification (Exact Unified-Frame $v_{\max}(t)$ and Total $E_k(t)$)
![Convergence History](results/comparison/convergence-history.png)

*(Standalone figures for manuscript layout are also provided in `results/comparison/`: `deposition-3d-columns.png`, `dem-collapse-schematic.png`, `mobilization-Im.png`, `3d-contact-fabric.png`, and `collapse-kinetic-energy.png`.)*

For full methodology notes and audit traceability, see [`DEM_Validation_Report.md`](DEM_Validation_Report.md).
