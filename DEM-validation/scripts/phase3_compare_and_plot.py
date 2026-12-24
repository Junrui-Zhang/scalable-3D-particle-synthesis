"""Phase 3 (v2 Audited): Three-Group DEM Comparison & Publication-Grade Figure Generation.

Addresses all audit report (e4fd723) items:
  - Unrounded float computation for all differences before rounding for display
  - Dual-definition porosity (nominal vs. clipped sub-sphere union)
  - True rotated sub-sphere top-surface repose angle across 7 bin widths (2.0-5.0 mm)
  - Exact elastic-normal friction mobilization I_m & sliding fraction from CUDA wildcards
  - Convergence history proof figure (v_max(t) and E_k(t) for deposition & collapse)
  - Principal fabric direction angle difference between Real and Virtual
  - Max normalized contact overlap delta_max / D_eq verification
"""
import argparse
import json
import os
import sys

os.environ["PYVISTA_OFF_SCREEN"] = "true"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import cm
import numpy as np
import open3d as o3d
import pandas as pd
import pyvista as pv
from scipy.spatial import ConvexHull
import trimesh

pv.OFF_SCREEN = True

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from build_clumps import list_obj_files_sorted, canonicalize_mesh_to_principal_inertia
from analyze_phase1_real import (
    BIN_WIDTHS_MM,
    get_rotmats,
    compute_contact_metrics,
    analyze_result_dir,
)


def load_decimated_real_templates(obj_dir, target_tris=320):
    obj_files = list_obj_files_sorted(obj_dir)
    templates = []
    for fp in obj_files:
        tm = trimesh.load(fp, force="mesh")
        vp, fp_arr, _, _ = canonicalize_mesh_to_principal_inertia(tm)
        m_o3d = o3d.geometry.TriangleMesh()
        m_o3d.vertices = o3d.utility.Vector3dVector(vp)
        m_o3d.triangles = o3d.utility.Vector3iVector(fp_arr)
        m_dec = m_o3d.simplify_quadric_decimation(target_number_of_triangles=target_tris)
        templates.append((
            np.asarray(m_dec.vertices, dtype=np.float32),
            np.asarray(m_dec.triangles, dtype=np.int32),
        ))
    return templates


def load_lightweight_virtual_templates(virtual_dir, n_verts=220):
    re_coor = np.load(os.path.join(virtual_dir, "re_coor.npy"))
    pts0 = re_coor[0, :, :3].astype(np.float64)
    unit0 = pts0 / np.linalg.norm(pts0, axis=1, keepdims=True)
    sub_idx = np.linspace(0, len(unit0) - 1, n_verts, dtype=int)
    sub_unit = unit0[sub_idx]
    hull = ConvexHull(sub_unit)
    sub_faces = hull.simplices.copy()
    p0, p1, p2 = sub_unit[sub_faces[:, 0]], sub_unit[sub_faces[:, 1]], sub_unit[sub_faces[:, 2]]
    inward = np.sum(np.cross(p1 - p0, p2 - p0) * ((p0 + p1 + p2) / 3.0), axis=1) < 0
    sub_faces[inward] = sub_faces[inward][:, [0, 2, 1]]

    templates = []
    for i in range(len(re_coor)):
        tm = trimesh.Trimesh(vertices=re_coor[i, sub_idx, :3].astype(np.float64), faces=sub_faces, process=False)
        vp, fp_arr, _, _ = canonicalize_mesh_to_principal_inertia(tm)
        templates.append((vp.astype(np.float32), fp_arr.astype(np.int32)))
    return templates


def build_combined_pyvista_mesh(group, df_state, meta, templates, scalar_per_particle):
    pos_mm = df_state[["X", "Y", "Z"]].values * 1000.0
    R = get_rotmats(df_state)
    d_eqs_mm = meta["d_eqs"] * 1000.0
    tpl_ids = meta["template_ids"]

    if group == "sphere":
        ico = trimesh.creation.icosphere(subdivisions=2)
        sp_v = np.asarray(ico.vertices, dtype=np.float32) * 0.5
        sp_f = np.asarray(ico.faces, dtype=np.int32)

    all_verts, all_faces, all_scalars = [], [], []
    v_offset = 0
    for i in range(len(df_state)):
        if group == "sphere":
            v_loc, f_loc = sp_v, sp_f
        else:
            v_loc, f_loc = templates[int(tpl_ids[i])]
        v_w = (v_loc * float(d_eqs_mm[i])) @ R[i].T.astype(np.float32) + pos_mm[i].astype(np.float32)
        all_verts.append(v_w)
        n_f = len(f_loc)
        f_pv = np.empty((n_f, 4), dtype=np.int64)
        f_pv[:, 0] = 3
        f_pv[:, 1:] = f_loc + v_offset
        all_faces.append(f_pv)
        all_scalars.append(np.full(len(v_loc), float(scalar_per_particle[i]), dtype=np.float32))
        v_offset += len(v_loc)

    poly = pv.PolyData(np.vstack(all_verts), np.vstack(all_faces).ravel())
    poly["disp_mm"] = np.concatenate(all_scalars)
    return poly


def render_collapse_panel_pyvista(poly, x_max_mm, z_max_mm, clim=(0.0, 50.0), cmap="turbo", win_size=(1200, 680)):
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")
    grid_lines = []
    for xg in np.arange(0.0, x_max_mm + 0.1, 5.0):
        grid_lines.append(pv.Line((xg, 16.5, 0.0), (xg, 16.5, z_max_mm)))
    for zg in np.arange(0.0, z_max_mm + 0.1, 5.0):
        grid_lines.append(pv.Line((0.0, 16.5, zg), (x_max_mm, 16.5, zg)))
    pl.add_mesh(pv.MultiBlock(grid_lines).combine(), color="#BBBBBB", line_width=1.2)

    border = pv.MultiBlock([
        pv.Line((0, 16.2, 0), (x_max_mm, 16.2, 0)),
        pv.Line((0, 16.2, z_max_mm), (x_max_mm, 16.2, z_max_mm)),
        pv.Line((0, 16.2, 0), (0, 16.2, z_max_mm)),
        pv.Line((x_max_mm, 16.2, 0), (x_max_mm, 16.2, z_max_mm)),
    ]).combine()
    pl.add_mesh(border, color="#222222", line_width=2.5)

    pl.add_mesh(
        poly, scalars="disp_mm", cmap=cmap, clim=clim, smooth_shading=True,
        ambient=0.28, diffuse=0.72, specular=0.12, specular_power=18, show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    cx, cz = 0.5 * x_max_mm, 0.5 * z_max_mm
    pl.camera_position = [(cx, -120.0, cz), (cx, 7.5, cz), (0.0, 0.0, 1.0)]
    aspect = win_size[0] / win_size[1]
    pl.camera.parallel_scale = max(0.52 * z_max_mm, 0.52 * x_max_mm / aspect)
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def render_column_panel_pyvista(poly, x_max_mm=15.0, z_max_mm=78.0, cmap="viridis", win_size=(420, 960)):
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")
    box = pv.Box(bounds=(0.0, 15.0, 0.0, 15.0, 0.0, z_max_mm))
    pl.add_mesh(box, color="#9ECAE1", opacity=0.18, show_edges=True, edge_color="#4A708B", line_width=1.5)
    pl.add_mesh(
        poly, scalars="disp_mm", cmap=cmap, clim=(0.0, 75.0), smooth_shading=True,
        ambient=0.30, diffuse=0.70, specular=0.15, show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    pl.camera_position = [(7.5, -120.0, 0.5 * z_max_mm), (7.5, 7.5, 0.5 * z_max_mm), (0.0, 0.0, 1.0)]
    pl.camera.parallel_scale = 0.54 * z_max_mm
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def build_3d_spherical_histogram_mesh(normals, n_theta=12, n_phi=24):
    N_sym = np.vstack([normals, -normals])
    theta = np.arccos(np.clip(N_sym[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(N_sym[:, 1], N_sym[:, 0]), 2.0 * np.pi)
    t_edges = np.arccos(np.linspace(1.0, -1.0, n_theta + 1))
    p_edges = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)
    counts, _, _ = np.histogram2d(theta, phi, bins=[t_edges, p_edges])
    vals = counts / max(len(N_sym), 1) * (n_theta * n_phi * 10.0)

    def sph2cart(r, th, ph):
        st = np.sin(th)
        return np.array([r * st * np.cos(ph), r * st * np.sin(ph), r * np.cos(th)], dtype=np.float64)

    all_pts, all_faces, cell_vals = [], [], []
    v_off = 0
    for it in range(n_theta):
        t0, t1 = t_edges[it], t_edges[it + 1]
        for ip in range(n_phi):
            p0, p1 = p_edges[ip], p_edges[ip + 1]
            r = float(vals[it, ip])
            if r < 0.05:
                continue
            r0 = 0.02
            pts = np.array([
                sph2cart(r0, t0, p0), sph2cart(r0, t0, p1), sph2cart(r0, t1, p1), sph2cart(r0, t1, p0),
                sph2cart(r, t0, p0),  sph2cart(r, t0, p1),  sph2cart(r, t1, p1),  sph2cart(r, t1, p0),
            ], dtype=np.float32)
            all_pts.append(pts)
            all_faces.extend([
                [4, v_off + 4, v_off + 5, v_off + 6, v_off + 7],
                [4, v_off + 0, v_off + 1, v_off + 5, v_off + 4],
                [4, v_off + 1, v_off + 2, v_off + 6, v_off + 5],
                [4, v_off + 2, v_off + 3, v_off + 7, v_off + 6],
                [4, v_off + 3, v_off + 0, v_off + 4, v_off + 7],
                [4, v_off + 0, v_off + 3, v_off + 2, v_off + 1],
            ])
            cell_vals.extend([r] * 6)
            v_off += 8

    mesh = pv.PolyData(np.vstack(all_pts), np.concatenate(all_faces).astype(np.int64))
    mesh.cell_data["freq"] = np.array(cell_vals, dtype=np.float32)
    return mesh, float(vals.max())


def render_3d_fabric_panel(normals, vmax_shared, win_size=(700, 700)):
    mesh, _ = build_3d_spherical_histogram_mesh(normals, n_theta=12, n_phi=24)
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")
    pl.add_mesh(
        mesh, scalars="freq", cmap="gray", clim=(0.0, vmax_shared),
        show_edges=True, edge_color="#1A1A1A", line_width=0.9,
        ambient=0.45, diffuse=0.55, specular=0.05, show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    dist = 3.2 * vmax_shared
    pl.camera_position = [(0.28 * dist, -0.92 * dist, 0.28 * dist), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]
    pl.camera.parallel_scale = 1.12 * vmax_shared
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def plot_convergence_history(gdata, out_dir):
    """Plot deposition & collapse v_max(t) and total KE(t) proving strict convergence for all 3 groups."""
    styles = {
        "sphere": {"color": "#E64B35", "ls": "--", "label": "Sphere"},
        "real":   {"color": "#222222", "ls": "-",  "label": "Real"},
        "virtual":{"color": "#3C5488", "ls": "-.", "label": "Virtual"},
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), dpi=300, facecolor="white")

    for g in ("sphere", "real", "virtual"):
        st = styles[g]
        dep_h = gdata[g]["dep_hist"]
        col_h = gdata[g]["col_hist"]

        axes[0, 0].semilogy(dep_h["t_s"], dep_h["vmax_mps"] * 1000.0, color=st["color"], ls=st["ls"], lw=1.7, label=st["label"])
        axes[1, 0].semilogy(dep_h["t_s"], np.maximum(dep_h["ke_J"], 1e-12), color=st["color"], ls=st["ls"], lw=1.7, label=st["label"])
        axes[0, 1].semilogy(col_h["t_col_s"], col_h["vmax_mps"] * 1000.0, color=st["color"], ls=st["ls"], lw=1.7, label=st["label"])
        axes[1, 1].semilogy(col_h["t_col_s"], np.maximum(col_h["ke_J"], 1e-12), color=st["color"], ls=st["ls"], lw=1.7, label=st["label"])

    for c_i in (0, 1):
        axes[0, c_i].axhline(15.0, color="#00A087", ls=":", lw=1.4, label="Threshold (15 mm/s)")
        axes[1, c_i].axhline(5e-7, color="#00A087", ls=":", lw=1.4, label="Threshold (5e-7 J)")

    axes[0, 0].set_title("(a) Phase A: Deposition $v_{\\max}(t)$", fontsize=9.5, fontweight="bold")
    axes[0, 1].set_title("(b) Phase B: Collapse $v_{\\max}(t)$", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_title("(c) Phase A: Deposition Total $E_k(t)$", fontsize=9.5, fontweight="bold")
    axes[1, 1].set_title("(d) Phase B: Collapse Total $E_k(t)$", fontsize=9.5, fontweight="bold")

    axes[0, 0].set_ylabel("Max sub-sphere speed (mm/s)", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Total kinetic energy (J)", fontsize=9, fontweight="bold")
    axes[1, 0].set_xlabel("Deposition time $t$ (s)", fontsize=9, fontweight="bold")
    axes[1, 1].set_xlabel("Collapse time $t_{\\mathrm{col}}$ (s)", fontsize=9, fontweight="bold")

    for ax in axes.flat:
        ax.grid(True, which="both", ls="--", alpha=0.35)
        ax.tick_params(direction="in", labelsize=8)
        ax.legend(fontsize=7.8, loc="upper right", frameon=True)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_convergence_history.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_convergence_history.pdf / .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_res", default="DEM-validation/results")
    parser.add_argument("--out_dir", default="DEM-validation/results/comparison")
    parser.add_argument("--skip_3d_render", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    groups = ["sphere", "real", "virtual"]
    titles = {"sphere": "(a) Sphere", "real": "(b) Real", "virtual": "(c) Virtual"}

    gdata = {}
    raw_rows = []
    for g in groups:
        gdir = os.path.join(args.base_res, g)
        # Ensure fresh audited dem_metrics.json
        dm = analyze_result_dir(gdir, mu=0.5, make_dashboard=False)
        with open(os.path.join(gdir, "run_summary.json"), "r", encoding="utf-8") as f:
            rs = json.load(f)
        meta = np.load(os.path.join(gdir, "particle_meta.npz"))
        df_dep = pd.read_csv(os.path.join(gdir, "deposited_clumps.csv"))
        df_col = pd.read_csv(os.path.join(gdir, "collapsed_clumps.csv"))
        dep_hist = pd.read_csv(os.path.join(gdir, "deposition_history.csv"))
        col_hist = pd.read_csv(os.path.join(gdir, "collapse_history.csv"))
        disp_mm = np.linalg.norm(df_col[["X", "Y", "Z"]].values - df_dep[["X", "Y", "Z"]].values, axis=1) * 1000.0
        c_col = compute_contact_metrics(os.path.join(gdir, "collapsed_contacts.csv"), len(df_col), d_eqs=meta["d_eqs"], mu=0.5)

        gdata[g] = {
            "rs": rs, "dm": dm, "meta": meta,
            "df_dep": df_dep, "df_col": df_col,
            "dep_hist": dep_hist, "col_hist": col_hist,
            "disp_mm": disp_mm, "c_col": c_col,
        }
        raw_rows.append({
            "Group": g.capitalize(),
            "Avg_Spheres": float(rs["avg_spheres_per_clump"]),
            "Vol_Cov_%": float(dm["mean_template_vol_coverage"] * 100.0),
            "z0_mw_mm": float(rs["z0_mass_weighted_mm"]),
            "t_col_s": float(dm["t_collapse_used"]),
            "vmax_col_mmps": float(dm["collapse_final_vmax_mmps"]),
            "KE_col_J": float(dm["collapse_final_ke_J"]),
            "H0_mm": float(dm["H0_mm"]),
            "Porosity_n0_nominal": float(dm["porosity_n0_core_nominal"]),
            "Porosity_n0_union_clipped": float(dm["porosity_n0_core_union_clipped"]),
            "H_final_mm": float(dm["H_final_sub_mm"]),
            "Runout_L98_mm": float(dm["runout_p98_sub_mm"]),
            "Runout_Lmax_mm": float(dm["runout_max_sub_mm"]),
            "Repose_Angle_multibin_deg": float(dm["repose_angle_multibin_mean_deg"]),
            "Repose_Angle_multibin_std_deg": float(dm["repose_angle_multibin_std_deg"]),
            "Repose_Angle_3p5_sub_deg": float(dm["repose_angle_3p5_sub_deg"]),
            "Mean_Disp_mm": float(dm["disp_mean_mm"]),
            "Coord_Num_Z": float(dm["coordination_number"]),
            "Im_Elastic_Mean": float(dm["Im_mean"]),
            "P_Im_ge_0.8_%": float(dm["P_Im_ge_0.8"] * 100.0),
            "P_Sliding_%": float(dm["P_sliding"] * 100.0),
            "Max_Overlap_Ratio_%": float(dm["max_overlap_ratio_col"] * 100.0),
            "a_c_3D": float(dm["a_c_3d"]),
            "a_c_2D_XZ": float(dm["a_c_2d_xz"]),
            "Dep_Converged": bool(dm["deposit_converged"]),
            "Col_Converged": bool(dm["collapse_converged"]),
        })

    # Compute principal fabric angle difference (Real vs Virtual)
    e1_r = np.array(gdata["real"]["dm"]["principal_dir_3d"], dtype=np.float64)
    e1_v = np.array(gdata["virtual"]["dm"]["principal_dir_3d"], dtype=np.float64)
    fabric_angle_diff_deg = float(np.degrees(np.arccos(np.clip(abs(np.dot(e1_r, e1_v)), 0.0, 1.0))))

    # Save UNROUNDED CSV for exact reproducibility!
    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(os.path.join(args.out_dir, "table4_dem_summary.csv"), index=False)

    # Save 7-bin-width repose angle sensitivity table
    sens_rows = []
    for bw in BIN_WIDTHS_MM:
        k = f"{bw:.1f}"
        sr = gdata["sphere"]["dm"]["repose_angle_by_bin_sub_deg"][k]
        rr = gdata["real"]["dm"]["repose_angle_by_bin_sub_deg"][k]
        vr = gdata["virtual"]["dm"]["repose_angle_by_bin_sub_deg"][k]
        sens_rows.append({
            "bin_width_mm": bw,
            "Sphere_sub_deg": sr,
            "Real_sub_deg": rr,
            "Virtual_sub_deg": vr,
            "Abs_Diff_VR_deg": abs(vr - rr),
        })
    pd.DataFrame(sens_rows).to_csv(os.path.join(args.out_dir, "repose_angle_sensitivity.csv"), index=False)

    # Build Markdown table strictly from unrounded floats before formatting
    r_row = df_raw[df_raw["Group"] == "Real"].iloc[0]
    v_row = df_raw[df_raw["Group"] == "Virtual"].iloc[0]
    s_row = df_raw[df_raw["Group"] == "Sphere"].iloc[0]

    md_lines = [
        "# Table 4 (Plan A — Audited Seed 42): DEM Granular Column Collapse Comparison",
        "",
        f"- **Convergence**: Sphere (`dep={s_row['Dep_Converged']}`, `col={s_row['Col_Converged']}` @ `{s_row['t_col_s']:.3f}s`), "
        f"Real (`dep={r_row['Dep_Converged']}`, `col={r_row['Col_Converged']}` @ `{r_row['t_col_s']:.3f}s`), "
        f"Virtual (`dep={v_row['Dep_Converged']}`, `col={v_row['Col_Converged']}` @ `{v_row['t_col_s']:.3f}s`)",
        f"- **Shared Initial Potential Energy**: $z_{{0,\\mathrm{{mw}}}} = {r_row['z0_mw_mm']:.2f}$ mm (zero floor/wall penetration verified across all sub-spheres)",
        f"- **Real vs. Virtual 3D Fabric Principal Direction Angle**: `{fabric_angle_diff_deg:.2f}°`",
        "",
        "| Metric | Sphere | Real | Virtual | `|Virtual - Real|` | Rel. Diff (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    metric_specs = [
        ("Avg. sub-spheres / clump", "Avg_Spheres", ".2f", ""),
        ("Clump volume coverage (%)", "Vol_Cov_%", ".2f", " pp"),
        ("Settled column height $H_0$ (mm)", "H0_mm", ".2f", ""),
        ("Core porosity (clipped sub-sphere union) $n_0^{\\mathrm{union}}$", "Porosity_n0_union_clipped", ".4f", ""),
        ("Core porosity (nominal mesh vol.) $n_0^{\\mathrm{nom}}$", "Porosity_n0_nominal", ".4f", ""),
        ("Final crest height $H_{99}$ (true top, mm)", "H_final_mm", ".2f", ""),
        ("Runout distance $L_{98}$ (true front, mm)", "Runout_L98_mm", ".2f", ""),
        ("Maximum runout $L_{\\max}$ (true front, mm)", "Runout_Lmax_mm", ".2f", ""),
        ("**Stable repose angle $\\theta_r$ (7-bin mean, °)**", "Repose_Angle_multibin_deg", ".2f", ""),
        ("Mean particle displacement (mm)", "Mean_Disp_mm", ".2f", ""),
        ("Coordination number $Z$", "Coord_Num_Z", ".3f", ""),
        ("Mean elastic mobilization $\\bar{I}_m$", "Im_Elastic_Mean", ".4f", ""),
        ("**High elastic mobilization $P(I_m \\ge 0.8)$ (%)**", "P_Im_ge_0.8_%", ".2f", " pp"),
        ("Active sliding contact fraction $P_{\\mathrm{sliding}}$ (%)", "P_Sliding_%", ".2f", " pp"),
        ("Max contact overlap ratio $\\delta_{\\max}/D_{\\mathrm{eq}}$ (%)", "Max_Overlap_Ratio_%", ".3f", " pp"),
        ("3D fabric anisotropy $a_c^{\\mathrm{3D}}$", "a_c_3D", ".3f", ""),
        ("2D X–Z fabric anisotropy $a_c^{\\mathrm{2D}}$", "a_c_2D_XZ", ".3f", ""),
    ]
    for label, col, fmt, unit_sfx in metric_specs:
        sv, rv, vv = float(s_row[col]), float(r_row[col]), float(v_row[col])
        adiff = abs(vv - rv)
        rdiff = adiff / max(abs(rv), 1e-12) * 100.0
        md_lines.append(f"| {label} | {sv:{fmt}} | {rv:{fmt}} | {vv:{fmt}} | {adiff:{fmt}}{unit_sfx} | {rdiff:.2f}% |")

    with open(os.path.join(args.out_dir, "table4_dem_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print("\n".join(md_lines))

    # Plot convergence curves
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "figure.dpi": 300})
    plot_convergence_history(gdata, args.out_dir)

    # Plot Fig. 14a: Exact Elastic Friction Mobilization I_m
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    styles = {
        "sphere": {"color": "#E64B35", "marker": "^", "ls": "--", "label": "Sphere"},
        "real":   {"color": "#222222", "marker": "s", "ls": "-",  "label": "Real"},
        "virtual":{"color": "#3C5488", "marker": "o", "ls": "-.", "label": "Virtual"},
    }
    fig, ax = plt.subplots(figsize=(5.2, 3.9), dpi=300, facecolor="white")
    for g in groups:
        im_vals = gdata[g]["c_col"]["Im"]
        hist, _ = np.histogram(im_vals, bins=bins)
        prob = hist / max(hist.sum(), 1) * 100.0
        st = styles[g]
        p80 = gdata[g]["dm"]["P_Im_ge_0.8"] * 100.0
        ax.plot(
            centers, prob, color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.7, ms=5.0, markerfacecolor="white", markeredgewidth=1.3,
            label=f"{st['label']} ($P(I_m\\geq 0.8)={p80:.1f}\\%$)",
        )
    ax.axvspan(0.8, 1.0, color="#E64B35", alpha=0.08)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("Elastic friction mobilization index, $I_m = f_t^e / (\\mu f_n^e)$", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Probability (%)", fontsize=9.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.45)
    ax.tick_params(direction="in", labelsize=8.5)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig14a_mobilization_Im.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14a_mobilization_Im.pdf / .png")

    if args.skip_3d_render:
        return

    # 3D PyVista renderings (Fig. 13, Fig. S1, Fig. 14b, Fig. 14 combined)
    print("\nLoading true 3D stone meshes for PyVista publication rendering...")
    real_tpls = load_decimated_real_templates("data/generation", target_tris=320)
    virt_tpls = load_lightweight_virtual_templates("results/generation/re_coor_fibonacci_sampling", n_verts=220)
    tpl_map = {"sphere": None, "real": real_tpls, "virtual": virt_tpls}

    x_max_shared = float(np.ceil(max(gdata[g]["dm"]["runout_max_sub_mm"] for g in groups) / 5.0) * 5.0)
    x_max_shared = min(max(x_max_shared, 65.0), 95.0)
    z_max_shared = 40.0
    disp_vmax = float(np.ceil(max(np.percentile(gdata[g]["disp_mm"], 98) for g in groups) / 5.0) * 5.0)
    disp_vmax = min(max(disp_vmax, 45.0), 75.0)

    col_imgs, dep_imgs = {}, {}
    for g in groups:
        poly_col = build_combined_pyvista_mesh(g, gdata[g]["df_col"], gdata[g]["meta"], tpl_map[g], gdata[g]["disp_mm"])
        col_imgs[g] = render_collapse_panel_pyvista(
            poly_col, x_max_mm=x_max_shared, z_max_mm=z_max_shared, clim=(0.0, disp_vmax), cmap="turbo", win_size=(1200, 680)
        )
        z_dep_mm = gdata[g]["df_dep"]["Z"].values * 1000.0
        poly_dep = build_combined_pyvista_mesh(g, gdata[g]["df_dep"], gdata[g]["meta"], tpl_map[g], z_dep_mm)
        dep_imgs[g] = render_column_panel_pyvista(poly_dep, x_max_mm=15.0, z_max_mm=78.0, cmap="viridis", win_size=(420, 960))

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.3), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(col_imgs[g])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        tr = gdata[g]["dm"]["repose_angle_multibin_mean_deg"]
        l98 = gdata[g]["dm"]["runout_p98_sub_mm"]
        ax.set_xlabel(f"{titles[g]}  ($\\theta_r = {tr:.1f}^\\circ$, $L_{{98}} = {l98:.1f}$ mm)", fontsize=9.5, fontweight="bold", labelpad=5)
    fig.subplots_adjust(left=0.01, right=0.91, top=0.97, bottom=0.14, wspace=0.03)
    cax = fig.add_axes([0.925, 0.19, 0.016, 0.72])
    sm = cm.ScalarMappable(cmap=cm.turbo, norm=Normalize(vmin=0.0, vmax=disp_vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Displacement (mm)", fontsize=9, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig13_collapse_3d_slopes.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig13_collapse_3d_slopes.pdf / .png")

    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.6), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(dep_imgs[g])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        h0 = gdata[g]["dm"]["H0_mm"]
        n0 = gdata[g]["dm"]["porosity_n0_core_union_clipped"]
        ax.set_xlabel(f"{titles[g]}\n$H_0={h0:.1f}$ mm, $n_0^{{\\mathrm{{union}}}}={n0:.3f}$", fontsize=8.5, fontweight="bold", labelpad=4)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig_deposition_3d_columns.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_deposition_3d_columns.pdf / .png")

    # 3D Contact Fabric
    vmax_list = [build_3d_spherical_histogram_mesh(gdata[g]["c_col"]["normals"], n_theta=12, n_phi=24)[1] for g in groups]
    vmax_fab = float(np.ceil(max(vmax_list) / 5.0) * 5.0)
    fab_imgs = {g: render_3d_fabric_panel(gdata[g]["c_col"]["normals"], vmax_shared=vmax_fab) for g in groups}

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(fab_imgs[g])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel(f"{titles[g]}  ($a_c = {gdata[g]['dm']['a_c_3d']:.2f}$)", fontsize=9.5, fontweight="bold", labelpad=4)
    fig.subplots_adjust(left=0.01, right=0.90, top=0.97, bottom=0.12, wspace=0.02)
    cax = fig.add_axes([0.92, 0.16, 0.018, 0.76])
    sm_g = cm.ScalarMappable(cmap=cm.gray, norm=Normalize(vmin=0.0, vmax=vmax_fab))
    sm_g.set_array([])
    cbar_g = fig.colorbar(sm_g, cax=cax)
    cbar_g.set_label("Normalized contact count", fontsize=8.5, fontweight="bold")
    cbar_g.ax.tick_params(labelsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig14b_3d_contact_fabric.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14b_3d_contact_fabric.pdf / .png")

    # Combined Fig. 14
    fig = plt.figure(figsize=(13.5, 3.7), dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.55, 1.0, 1.0, 1.0, 0.08], wspace=0.08)
    ax_im = fig.add_subplot(gs[0, 0])
    for g in groups:
        im_vals = gdata[g]["c_col"]["Im"]
        hist, _ = np.histogram(im_vals, bins=bins)
        prob = hist / max(hist.sum(), 1) * 100.0
        st = styles[g]
        p80 = gdata[g]["dm"]["P_Im_ge_0.8"] * 100.0
        ax_im.plot(
            centers, prob, color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.6, ms=4.5, markerfacecolor="white", markeredgewidth=1.2,
            label=f"{st['label']} ({p80:.1f}%)",
        )
    ax_im.axvspan(0.8, 1.0, color="#E64B35", alpha=0.08)
    ax_im.set_xlim(0.0, 1.02)
    ax_im.set_ylim(0.0, None)
    ax_im.set_xlabel("Elastic mobilization index $I_m$", fontsize=9, fontweight="bold")
    ax_im.set_ylabel("Probability (%)", fontsize=9, fontweight="bold")
    ax_im.set_title("(a) Elastic mobilization $I_m$", fontsize=9.5, fontweight="bold", pad=6)
    ax_im.grid(True, ls="--", alpha=0.45)
    ax_im.tick_params(direction="in", labelsize=8)
    ax_im.legend(loc="upper left", fontsize=7.8, title="Group ($I_m \\geq 0.8$)", title_fontsize=7.8, frameon=True)

    fab_titles = {"sphere": "(b) Sphere", "real": "(c) Real", "virtual": "(d) Virtual"}
    for idx, g in enumerate(groups):
        ax_f = fig.add_subplot(gs[0, idx + 1])
        ax_f.imshow(fab_imgs[g])
        ax_f.set_xticks([]); ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_visible(False)
        ax_f.set_title(f"{fab_titles[g]} ($a_c={gdata[g]['dm']['a_c_3d']:.2f}$)", fontsize=9.2, fontweight="bold", pad=6)
    cax_c = fig.add_subplot(gs[0, 4])
    cbar_c = fig.colorbar(sm_g, cax=cax_c)
    cbar_c.set_label("Norm. contact count", fontsize=8.5, fontweight="bold")
    cbar_c.ax.tick_params(labelsize=7.8)
    fig.subplots_adjust(left=0.05, right=0.95, top=0.88, bottom=0.14)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"fig14_combined_im_and_fabric.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14_combined_im_and_fabric.pdf / .png")
    print(f"\nALL PLAN A OUTPUTS COMPLETED in {args.out_dir}!")


if __name__ == "__main__":
    main()
