# Table 4 (Plan A — Audited Seed 42): DEM Granular Column Collapse Comparison

- **Convergence**: Sphere (`dep=True`, `col=False` @ `2.400s`), Real (`dep=True`, `col=True` @ `1.650s`), Virtual (`dep=True`, `col=True` @ `1.650s`)
- **Shared Initial Potential Energy**: $z_{0,\mathrm{mw}} = 341.78$ mm (zero floor/wall penetration verified across all sub-spheres)
- **Real vs. Virtual 3D Fabric Principal Direction Angle**: `3.88°`

| Metric | Sphere | Real | Virtual | `|Virtual - Real|` | Rel. Diff (%) |
|---|---:|---:|---:|---:|---:|
| Avg. sub-spheres / clump | 1.00 | 79.23 | 71.99 | 7.24 | 9.14% |
| Clump volume coverage (%) | 100.00 | 89.77 | 89.85 | 0.07 pp | 0.08% |
| Settled column height $H_0$ (mm) | 69.27 | 63.57 | 63.62 | 0.05 | 0.08% |
| Core porosity (clipped sub-sphere union) $n_0^{\mathrm{union}}$ | 0.4202 | 0.4356 | 0.4368 | 0.0012 | 0.27% |
| Core porosity (nominal mesh vol.) $n_0^{\mathrm{nom}}$ | 0.4225 | 0.3729 | 0.3716 | 0.0013 | 0.35% |
| Final crest height $H_{99}$ (true top, mm) | 22.70 | 30.86 | 29.86 | 1.00 | 3.25% |
| Runout distance $L_{98}$ (true front, mm) | 76.66 | 46.45 | 47.32 | 0.87 | 1.86% |
| Maximum runout $L_{\max}$ (true front, mm) | 85.55 | 53.87 | 54.35 | 0.48 | 0.88% |
| **Stable repose angle $\theta_r$ (7-bin mean, °)** | 15.33 | 32.36 | 32.15 | 0.20 | 0.63% |
| Mean particle displacement (mm) | 36.99 | 23.59 | 24.16 | 0.56 | 2.39% |
| Coordination number $Z$ | 3.394 | 4.166 | 4.122 | 0.044 | 1.06% |
| Mean elastic mobilization $\bar{I}_m$ | 0.6013 | 0.7919 | 0.7649 | 0.0270 | 3.40% |
| **High elastic mobilization $P(I_m \ge 0.8)$ (%)** | 35.89 | 60.89 | 56.11 | 4.79 pp | 7.86% |
| Active sliding contact fraction $P_{\mathrm{sliding}}$ (%) | 27.58 | 38.54 | 32.34 | 6.19 pp | 16.07% |
| Max contact overlap ratio $\delta_{\max}/D_{\mathrm{eq}}$ (%) | 0.005 | 0.006 | 0.007 | 0.001 pp | 16.05% |
| 3D fabric anisotropy $a_c^{\mathrm{3D}}$ | 0.663 | 1.545 | 1.472 | 0.074 | 4.76% |
| 2D X–Z fabric anisotropy $a_c^{\mathrm{2D}}$ | 0.180 | 0.537 | 0.514 | 0.022 | 4.14% |
