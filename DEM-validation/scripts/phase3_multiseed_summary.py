"""Plan B: 3-Seed Paired Multi-Seed Aggregation, Statistical Equivalence Analysis & Figures.

Reads:
  - Seed 42 (Plan A): DEM-validation/results/{sphere,real,virtual}
  - Seed 43 (Plan B): DEM-validation/results/multiseed/seed43/{sphere,real,virtual}
  - Seed 44 (Plan B): DEM-validation/results/multiseed/seed44/{sphere,real,virtual}

Writes cleanly separated Plan B outputs ONLY under:
  - DEM-validation/results/multiseed/comparison/
      * per_seed_metrics.csv
      * table4_multiseed_summary.csv
      * table4_multiseed_summary.md
      * fig_multiseed_macro_micro.{pdf,png}
      * fig_multiseed_Im_band.{pdf,png}
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from analyze_phase1_real import analyze_result_dir, compute_contact_metrics


def main():
    out_dir = "DEM-validation/results/multiseed/comparison"
    os.makedirs(out_dir, exist_ok=True)

    seed_roots = {
        42: "DEM-validation/results",
        43: "DEM-validation/results/multiseed/seed43",
        44: "DEM-validation/results/multiseed/seed44",
    }
    groups = ["sphere", "real", "virtual"]

    rows = []
    im_hists = {g: [] for g in groups}
    fabric_angles = []
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])

    for seed, root in seed_roots.items():
        e1_seed = {}
        for g in groups:
            gdir = os.path.join(root, g)
            dm_path = os.path.join(gdir, "dem_metrics.json")
            if os.path.exists(dm_path):
                with open(dm_path, "r", encoding="utf-8") as f:
                    dm = json.load(f)
            else:
                dm = analyze_result_dir(gdir, mu=0.5, make_dashboard=False)
            meta = np.load(os.path.join(gdir, "particle_meta.npz"))
            c_col = compute_contact_metrics(
                os.path.join(gdir, "collapsed_contacts.csv"), len(meta["d_eqs"]), d_eqs=meta["d_eqs"], mu=0.5
            )
            hist, _ = np.histogram(c_col["Im"], bins=bins)
            im_hists[g].append(hist / max(hist.sum(), 1) * 100.0)
            e1_seed[g] = np.array(dm["principal_dir_3d"], dtype=np.float64)

            rows.append({
                "Seed": seed,
                "Group": g,
                "Dep_Converged": dm["deposit_converged"],
                "Col_Converged": dm["collapse_converged"],
                "t_col_s": dm["t_collapse_used"],
                "vmax_col_mmps": dm["collapse_final_vmax_mmps"],
                "H0_mm": dm["H0_mm"],
                "n0_union": dm["porosity_n0_core_union_clipped"],
                "n0_nominal": dm["porosity_n0_core_nominal"],
                "H_final_mm": dm["H_final_sub_mm"],
                "L98_mm": dm["runout_p98_sub_mm"],
                "Lmax_mm": dm["runout_max_sub_mm"],
                "theta_r_deg": dm["repose_angle_multibin_mean_deg"],
                "disp_mean_mm": dm["disp_mean_mm"],
                "Z_coord": dm["coordination_number"],
                "Im_mean": dm["Im_mean"],
                "P_Im_ge_0.8_%": dm["P_Im_ge_0.8"] * 100.0,
                "P_sliding_%": dm["P_sliding"] * 100.0,
                "max_ov_%": dm["max_overlap_ratio_col"] * 100.0,
                "a_c_3D": dm["a_c_3d"],
                "a_c_2D": dm["a_c_2d_xz"],
            })
        ang = float(np.degrees(np.arccos(np.clip(abs(np.dot(e1_seed["real"], e1_seed["virtual"])), 0.0, 1.0))))
        fabric_angles.append(ang)

    df_all = pd.DataFrame(rows)
    df_all.to_csv(os.path.join(out_dir, "per_seed_metrics.csv"), index=False)

    # Aggregate 3-seed Mean +/- SD and paired (Virtual - Real) stats
    metric_specs = [
        ("Settled column height $H_0$ (mm)", "H0_mm", ".2f"),
        ("Core porosity (sub-sphere union) $n_0^{\\mathrm{union}}$", "n0_union", ".4f"),
        ("Core porosity (nominal vol.) $n_0^{\\mathrm{nom}}$", "n0_nominal", ".4f"),
        ("Final crest height $H_{99}$ (mm)", "H_final_mm", ".2f"),
        ("Runout distance $L_{98}$ (mm)", "L98_mm", ".2f"),
        ("Maximum runout $L_{\\max}$ (mm)", "Lmax_mm", ".2f"),
        ("**Stable repose angle $\\theta_r$ (7-bin mean, °)**", "theta_r_deg", ".2f"),
        ("Mean particle displacement (mm)", "disp_mean_mm", ".2f"),
        ("Coordination number $Z$", "Z_coord", ".3f"),
        ("Mean elastic mobilization $\\bar{I}_m$", "Im_mean", ".4f"),
        ("**High elastic mobilization $P(I_m \\ge 0.8)$ (%)**", "P_Im_ge_0.8_%", ".2f"),
        ("Active sliding fraction $P_{\\mathrm{sliding}}$ (%)", "P_sliding_%", ".2f"),
        ("Max contact overlap ratio $\\delta_{\\max}/D_{\\mathrm{eq}}$ (%)", "max_ov_%", ".3f"),
        ("3D fabric anisotropy $a_c^{\\mathrm{3D}}$", "a_c_3D", ".3f"),
        ("2D X–Z fabric anisotropy $a_c^{\\mathrm{2D}}$", "a_c_2D", ".3f"),
    ]

    agg_rows = []
    md_lines = [
        "# Table 4B (Plan B — 3-Seed Paired Trials: Seeds 42, 43, 44)",
        "",
        f"- **All 9 runs converged**: `dep={bool(df_all['Dep_Converged'].all())}`, `col={bool(df_all['Col_Converged'].all())}`",
        f"- **Real vs. Virtual 3D Fabric Principal Angle (3 seeds)**: "
        f"`{np.mean(fabric_angles):.2f}° ± {np.std(fabric_angles, ddof=1):.2f}°` (range `{min(fabric_angles):.2f}°–{max(fabric_angles):.2f}°`)",
        "",
        "| Metric | Sphere (Mean ± SD) | Real (Mean ± SD) | Virtual (Mean ± SD) | Paired `V - R` (Mean ± SD) | Paired `|V - R|` Rel. (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for label, col, fmt in metric_specs:
        s_vals = df_all[df_all["Group"] == "sphere"].sort_values("Seed")[col].values
        r_vals = df_all[df_all["Group"] == "real"].sort_values("Seed")[col].values
        v_vals = df_all[df_all["Group"] == "virtual"].sort_values("Seed")[col].values
        p_diff = v_vals - r_vals

        sm, ss = float(np.mean(s_vals)), float(np.std(s_vals, ddof=1))
        rm, rs = float(np.mean(r_vals)), float(np.std(r_vals, ddof=1))
        vm, vs = float(np.mean(v_vals)), float(np.std(v_vals, ddof=1))
        dm_val, ds_val = float(np.mean(p_diff)), float(np.std(p_diff, ddof=1))
        mean_abs_rel = float(abs(vm - rm) / max(abs(rm), 1e-12) * 100.0)

        agg_rows.append({
            "Metric": col,
            "Sphere_Mean": sm, "Sphere_SD": ss,
            "Real_Mean": rm, "Real_SD": rs,
            "Virtual_Mean": vm, "Virtual_SD": vs,
            "Paired_VR_Mean": dm_val, "Paired_VR_SD": ds_val,
            "Paired_VR_Min": float(np.min(p_diff)), "Paired_VR_Max": float(np.max(p_diff)),
            "Mean_Rel_Diff_%": mean_abs_rel,
        })
        md_lines.append(
            f"| {label} | {sm:{fmt}} ± {ss:{fmt}} | {rm:{fmt}} ± {rs:{fmt}} | {vm:{fmt}} ± {vs:{fmt}} | "
            f"{dm_val:+{fmt}} ± {ds_val:{fmt}} | {mean_abs_rel:.2f}% |"
        )

    pd.DataFrame(agg_rows).to_csv(os.path.join(out_dir, "table4_multiseed_summary.csv"), index=False)
    with open(os.path.join(out_dir, "table4_multiseed_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))

    # Figure 1: 2x3 Paired Multi-Seed Macro & Micro Comparison
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "figure.dpi": 300})
    panels = [
        ("theta_r_deg", "(a) Repose angle $\\theta_r$ (°)"),
        ("L98_mm", "(b) Runout $L_{98}$ (mm)"),
        ("n0_union", "(c) Sub-sphere porosity $n_0^{\\mathrm{union}}$"),
        ("Z_coord", "(d) Coordination number $Z$"),
        ("P_Im_ge_0.8_%", "(e) High mobilization $P(I_m\\geq 0.8)$ (%)"),
        ("a_c_3D", "(f) 3D fabric anisotropy $a_c^{\\mathrm{3D}}$"),
    ]
    colors = {"sphere": "#E64B35", "real": "#222222", "virtual": "#3C5488"}
    x_pos = [0, 1, 2]
    x_lbl = ["Sphere", "Real", "Virtual"]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), dpi=300, facecolor="white")
    for ax, (col, title) in zip(axes.flat, panels):
        means, sds = [], []
        for i, g in enumerate(groups):
            vals = df_all[df_all["Group"] == g].sort_values("Seed")[col].values
            means.append(np.mean(vals))
            sds.append(np.std(vals, ddof=1))
            # Plot individual seed points slightly jittered
            ax.scatter([i - 0.12, i, i + 0.12], vals, color=colors[g], s=28, zorder=5, edgecolor="white", linewidth=0.6)
        ax.bar(x_pos, means, yerr=sds, capsize=4, width=0.52,
               color=[colors[g] for g in groups], alpha=0.25, edgecolor=[colors[g] for g in groups], lw=1.4)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl, fontweight="bold")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(True, axis="y", ls="--", alpha=0.4)
        ax.tick_params(direction="in", labelsize=8.5)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_multiseed_macro_micro.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    # Figure 2: 3-Seed Elastic I_m Mean +/- SD Band
    fig, ax = plt.subplots(figsize=(5.6, 4.0), dpi=300, facecolor="white")
    st_map = {
        "sphere": {"color": "#E64B35", "marker": "^", "ls": "--", "label": "Sphere"},
        "real":   {"color": "#222222", "marker": "s", "ls": "-",  "label": "Real"},
        "virtual":{"color": "#3C5488", "marker": "o", "ls": "-.", "label": "Virtual"},
    }
    for g in groups:
        arr = np.vstack(im_hists[g])
        mu_p = arr.mean(axis=0)
        sd_p = arr.std(axis=0, ddof=1)
        st = st_map[g]
        p80_m = df_all[df_all["Group"] == g]["P_Im_ge_0.8_%"].mean()
        p80_s = df_all[df_all["Group"] == g]["P_Im_ge_0.8_%"].std(ddof=1)
        ax.plot(centers, mu_p, color=st["color"], marker=st["marker"], ls=st["ls"], lw=1.7, ms=4.5,
                markerfacecolor="white", markeredgewidth=1.2,
                label=f"{st['label']} ($P\\geq 0.8$: {p80_m:.1f}±{p80_s:.1f}%)")
        ax.fill_between(centers, np.maximum(mu_p - sd_p, 0.0), mu_p + sd_p, color=st["color"], alpha=0.14)
    ax.axvspan(0.8, 1.0, color="#E64B35", alpha=0.07)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("Elastic friction mobilization index, $I_m = f_t^e / (\\mu f_n^e)$", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Probability (%)", fontsize=9.5, fontweight="bold")
    ax.set_title("3-Seed Paired Elastic Mobilization Distribution (Mean ± 1 SD)", fontsize=9.8, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.45)
    ax.tick_params(direction="in", labelsize=8.5)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_multiseed_Im_band.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"\nALL PLAN B MULTI-SEED OUTPUTS COMPLETED in {out_dir}!")


if __name__ == "__main__":
    main()
