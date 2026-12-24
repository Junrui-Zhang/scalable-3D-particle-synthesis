# Table 4 (Plan A — Audited Seed 42): DEM Granular Column Collapse Comparison

- **Convergence**: Sphere (`dep=True`, `col=True` @ `3.325s`), Real (`dep=True`, `col=True` @ `1.125s`), Virtual (`dep=True`, `col=True` @ `0.925s`)
- **Shared Initial Potential Energy**: $z_{0,\mathrm{mw}} = 341.78$ mm (zero floor/wall penetration verified across all sub-spheres)
- **Real vs. Virtual 3D Fabric Principal Direction Angle**: `3.17°`

| Metric | Sphere | Real | Virtual | `|Virtual - Real|` | Rel. Diff (%) |
|---|---:|---:|---:|---:|---:|
| Avg. sub-spheres / clump | 1.00 | 79.23 | 71.99 | 7.24 | 9.14% |
| Clump volume coverage (%) | 100.00 | 89.77 | 89.85 | 0.07 pp | 0.08% |
| Settled column height $H_0$ (mm) | 69.40 | 63.65 | 63.53 | 0.12 | 0.20% |
| Core porosity (clipped sub-sphere union) $n_0^{\mathrm{union}}$ | 0.4255 | 0.4375 | 0.4358 | 0.0017 | 0.39% |
| Core porosity (nominal mesh vol.) $n_0^{\mathrm{nom}}$ | 0.4267 | 0.3781 | 0.3716 | 0.0065 | 1.72% |
| Final crest height $H_{99}$ (true top, mm) | 22.11 | 30.36 | 30.14 | 0.22 | 0.73% |
| Runout distance $L_{98}$ (true front, mm) | 77.82 | 48.23 | 48.91 | 0.68 | 1.41% |
| Maximum runout $L_{\max}$ (true front, mm) | 86.77 | 53.91 | 54.29 | 0.37 | 0.69% |
| **Stable repose angle $\theta_r$ (7-bin mean, °)** | 14.21 | 32.00 | 31.64 | 0.35 | 1.10% |
| Mean particle displacement (mm) | 38.09 | 24.24 | 24.29 | 0.05 | 0.19% |
| Coordination number $Z$ | 3.292 | 4.022 | 4.154 | 0.132 | 3.28% |
| Mean elastic mobilization $\bar{I}_m$ | 0.6517 | 0.7870 | 0.7735 | 0.0134 | 1.71% |
| **High elastic mobilization $P(I_m \ge 0.8)$ (%)** | 41.37 | 60.34 | 57.40 | 2.94 pp | 4.87% |
| Active sliding contact fraction $P_{\mathrm{sliding}}$ (%) | 33.48 | 38.56 | 32.20 | 6.36 pp | 16.50% |
| Max contact overlap ratio $\delta_{\max}/D_{\mathrm{eq}}$ (%) | 0.003 | 0.011 | 0.006 | 0.005 pp | 48.01% |
| 3D fabric anisotropy $a_c^{\mathrm{3D}}$ | 0.653 | 1.708 | 1.508 | 0.199 | 11.68% |
| 2D X–Z fabric anisotropy $a_c^{\mathrm{2D}}$ | 0.197 | 0.606 | 0.543 | 0.063 | 10.42% |
