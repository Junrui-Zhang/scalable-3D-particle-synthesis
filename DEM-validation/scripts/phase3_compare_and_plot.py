"""Phase 3: Three-Group DEM Comparison & Publication-Grade Figure Generation (Wei et al. 2018 style).

Compares:
  1. Sphere  (1,000 ideal spheres)
  2. Real    (100 real scanned aggregates x 10 random rotations = 1,000)
  3. Virtual (1,000 unique SH-synthesized aggregates)

Generates strictly under DEM-validation/results/comparison/:
  - table4_dem_summary.csv / .md / .tex
  - fig13_collapse_3d_slopes.pdf / .png        (Wei Fig. 10 style: PyVista true-3D shaded piles + displacement)
  - fig14a_mobilization_Im.pdf / .png          (Wei Fig. 11 style: I_m probability curves)
  - fig14b_3d_contact_fabric.pdf / .png        (Wei Fig. 12 style: PyVista 3D spherical bin rose diagrams)
  - fig14_combined_im_and_fabric.pdf / .png    (Combined Fig. 14 for Computers and Geotechnics)
  - fig_deposition_3d_columns.pdf / .png       (Wei Fig. 8b style: settled columns before wall removal)
"""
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
from analyze_phase1_real import compute_repose_angle, compute_contact_metrics


def get_rotmats(df):
    qw, qx, qy, qz = df["Qw"].values, df["Qx"].values, df["Qy"].values, df["Qz"].values
    R = np.empty((len(df), 3, 3), dtype=np.float64)
    R[:, 0, 0] = 1 - 2 * (qy * qy + qz * qz)
    R[:, 0, 1] = 2 * (qx * qy - qz * qw)
    R[:, 0, 2] = 2 * (qx * qz + qy * qw)
    R[:, 1, 0] = 2 * (qx * qy + qz * qw)
    R[:, 1, 1] = 1 - 2 * (qx * qx + qz * qz)
    R[:, 1, 2] = 2 * (qy * qz - qx * qw)
    R[:, 2, 0] = 2 * (qx * qz - qy * qw)
    R[:, 2, 1] = 2 * (qy * qz + qx * qw)
    R[:, 2, 2] = 1 - 2 * (qx * qx + qy * qy)
    return R


def load_decimated_real_templates(obj_dir, target_tris=320):
    """Load 100 real OBJ meshes, canonicalize to principal inertia frame (D_eq=1), and decimate cleanly."""
    obj_files = list_obj_files_sorted(obj_dir)
    templates = []
    for fp in obj_files:
        tm = trimesh.load(fp, force="mesh")
        vp, fp_arr, _, _ = canonicalize_mesh_to_principal_inertia(tm)
        # Fast quadric decimation with Open3D for crisp, fast PyVista rendering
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
    """Load 1,000 virtual Fibonacci meshes at ~220 verts (~436 tris) canonicalized to principal inertia frame."""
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
    """Assemble all 1,000 particles as a single high-speed PyVista PolyData with per-vertex displacement scalar."""
    pos_mm = df_state[["X", "Y", "Z"]].values * 1000.0
    R = get_rotmats(df_state)
    d_eqs_mm = meta["d_eqs"] * 1000.0
    tpl_ids = meta["template_ids"]

    if group == "sphere":
        ico = trimesh.creation.icosphere(subdivisions=2)
        sp_v = np.asarray(ico.vertices, dtype=np.float32) * 0.5  # D_eq = 1.0 -> radius = 0.5
        sp_f = np.asarray(ico.faces, dtype=np.int32)

    all_verts = []
    all_faces = []
    all_scalars = []
    v_offset = 0

    for i in range(len(df_state)):
        if group == "sphere":
            v_loc, f_loc = sp_v, sp_f
        else:
            v_loc, f_loc = templates[int(tpl_ids[i])]

        # Scale by D_eq (mm), rotate by DEM quaternion, translate to world position (mm)
        v_w = (v_loc * float(d_eqs_mm[i])) @ R[i].T.astype(np.float32) + pos_mm[i].astype(np.float32)
        all_verts.append(v_w)

        n_f = len(f_loc)
        f_pv = np.empty((n_f, 4), dtype=np.int64)
        f_pv[:, 0] = 3
        f_pv[:, 1:] = f_loc + v_offset
        all_faces.append(f_pv)

        all_scalars.append(np.full(len(v_loc), float(scalar_per_particle[i]), dtype=np.float32))
        v_offset += len(v_loc)

    verts_cat = np.vstack(all_verts)
    faces_cat = np.vstack(all_faces).ravel()
    scalars_cat = np.concatenate(all_scalars)

    poly = pv.PolyData(verts_cat, faces_cat)
    poly["disp_mm"] = scalars_cat
    return poly


def render_collapse_panel_pyvista(poly, x_max_mm, z_max_mm, clim=(0.0, 50.0), cmap="turbo", win_size=(1100, 720)):
    """Render orthographic X-Z side view of 3D particles with Wei Fig. 10 style background grid & lighting."""
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")

    # Add uniform 5 mm background grid plane behind particles at Y = 16.5 mm
    grid_lines = []
    for xg in np.arange(0.0, x_max_mm + 0.1, 5.0):
        grid_lines.append(pv.Line((xg, 16.5, 0.0), (xg, 16.5, z_max_mm)))
    for zg in np.arange(0.0, z_max_mm + 0.1, 5.0):
        grid_lines.append(pv.Line((0.0, 16.5, zg), (x_max_mm, 16.5, zg)))
    grid_mesh = pv.MultiBlock(grid_lines).combine()
    pl.add_mesh(grid_mesh, color="#BBBBBB", line_width=1.2)

    # Outer frame border (black)
    border = pv.MultiBlock([
        pv.Line((0, 16.2, 0), (x_max_mm, 16.2, 0)),
        pv.Line((0, 16.2, z_max_mm), (x_max_mm, 16.2, z_max_mm)),
        pv.Line((0, 16.2, 0), (0, 16.2, z_max_mm)),
        pv.Line((x_max_mm, 16.2, 0), (x_max_mm, 16.2, z_max_mm)),
    ]).combine()
    pl.add_mesh(border, color="#222222", line_width=2.5)

    # Add shaded 3D granular pile
    pl.add_mesh(
        poly,
        scalars="disp_mm",
        cmap=cmap,
        clim=clim,
        smooth_shading=True,
        ambient=0.28,
        diffuse=0.72,
        specular=0.12,
        specular_power=18,
        show_scalar_bar=False,
    )

    # Add crisp studio lighting
    pl.enable_parallel_projection()
    cx, cz = 0.5 * x_max_mm, 0.5 * z_max_mm
    pl.camera_position = [
        (cx, -120.0, cz),   # camera in front (-Y looking toward +Y)
        (cx, 7.5, cz),      # focal point at channel mid-depth
        (0.0, 0.0, 1.0),    # +Z is up
    ]
    # Fit viewport tightly around [0, x_max] x [0, z_max]
    aspect = win_size[0] / win_size[1]
    half_h = max(0.52 * z_max_mm, 0.52 * x_max_mm / aspect)
    pl.camera.parallel_scale = half_h

    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def render_column_panel_pyvista(poly, x_max_mm=20.0, z_max_mm=78.0, cmap="viridis", win_size=(460, 1050)):
    """Render orthographic X-Z side view of deposited column (Wei Fig. 8b style)."""
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")

    # Translucent container box walls (X=0, X=15, Z=0)
    box = pv.Box(bounds=(0.0, 15.0, 0.0, 15.0, 0.0, z_max_mm))
    pl.add_mesh(box, color="#9ECAE1", opacity=0.18, show_edges=True, edge_color="#4A708B", line_width=1.5)

    pl.add_mesh(
        poly,
        scalars="disp_mm",
        cmap=cmap,
        clim=(0.0, 75.0),
        smooth_shading=True,
        ambient=0.30,
        diffuse=0.70,
        specular=0.15,
        show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    pl.camera_position = [
        (7.5, -120.0, 0.5 * z_max_mm),
        (7.5, 7.5, 0.5 * z_max_mm),
        (0.0, 0.0, 1.0),
    ]
    pl.camera.parallel_scale = 0.54 * z_max_mm
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def build_3d_spherical_histogram_mesh(normals, n_theta=12, n_phi=24):
    """Build Wei et al. (2018) Fig. 12 style 3D spherical bin histogram (radial wedges on S^2).

    Symmetrizes +/- n_c, counts contacts in each (theta, phi) bin, and extrudes radial
    pyramidal wedges of length proportional to contact count in that solid angle.
    """
    N_sym = np.vstack([normals, -normals])
    # Polar angle theta from +Z [0, pi], azimuth phi in [0, 2*pi)
    theta = np.arccos(np.clip(N_sym[:, 2], -1.0, 1.0))
    phi = np.mod(np.arctan2(N_sym[:, 1], N_sym[:, 0]), 2.0 * np.pi)

    # Equal solid-angle bins on S^2: uniform in cos(theta) in [-1, 1] and phi in [0, 2*pi)
    t_edges = np.arccos(np.linspace(1.0, -1.0, n_theta + 1))
    p_edges = np.linspace(0.0, 2.0 * np.pi, n_phi + 1)
    counts, _, _ = np.histogram2d(theta, phi, bins=[t_edges, p_edges])
    # Equal-area probability density scaled to equivalent contact frequency (matching Wei Fig. 12)
    vals = counts / max(len(N_sym), 1) * (n_theta * n_phi * 10.0)

    def sph2cart(r, th, ph):
        st = np.sin(th)
        return np.array([r * st * np.cos(ph), r * st * np.sin(ph), r * np.cos(th)], dtype=np.float64)

    all_pts = []
    all_faces = []
    cell_vals = []
    v_off = 0

    for it in range(n_theta):
        t0, t1 = t_edges[it], t_edges[it + 1]
        for ip in range(n_phi):
            p0, p1 = p_edges[ip], p_edges[ip + 1]
            r = float(vals[it, ip])
            if r < 0.05:
                continue
            # Build truncated frustum from r_in=0.25 to r_out=r (clean geometry at origin)
            r0 = 0.02
            v0 = sph2cart(r0, t0, p0)
            v1 = sph2cart(r0, t0, p1)
            v2 = sph2cart(r0, t1, p1)
            v3 = sph2cart(r0, t1, p0)
            v4 = sph2cart(r, t0, p0)
            v5 = sph2cart(r, t0, p1)
            v6 = sph2cart(r, t1, p1)
            v7 = sph2cart(r, t1, p0)
            pts = np.array([v0, v1, v2, v3, v4, v5, v6, v7], dtype=np.float32)
            all_pts.append(pts)
            # 6 quad faces of the radial wedge
            quads = [
                [4, v_off + 4, v_off + 5, v_off + 6, v_off + 7],  # outer cap
                [4, v_off + 0, v_off + 1, v_off + 5, v_off + 4],  # top side
                [4, v_off + 1, v_off + 2, v_off + 6, v_off + 5],  # right side
                [4, v_off + 2, v_off + 3, v_off + 7, v_off + 6],  # bottom side
                [4, v_off + 3, v_off + 0, v_off + 4, v_off + 7],  # left side
                [4, v_off + 0, v_off + 3, v_off + 2, v_off + 1],  # inner cap
            ]
            all_faces.extend(quads)
            cell_vals.extend([r] * 6)
            v_off += 8

    pts_cat = np.vstack(all_pts)
    faces_cat = np.concatenate(all_faces).astype(np.int64)
    mesh = pv.PolyData(pts_cat, faces_cat)
    mesh.cell_data["freq"] = np.array(cell_vals, dtype=np.float32)
    return mesh, float(vals.max())


def render_3d_fabric_panel(normals, vmax_shared, win_size=(680, 680)):
    """Render Wei et al. (2018) Fig. 12 style grayscale 3D polar rose diagram."""
    mesh, _ = build_3d_spherical_histogram_mesh(normals, n_theta=12, n_phi=24)
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")
    pl.add_mesh(
        mesh,
        scalars="freq",
        cmap="gray",
        clim=(0.0, vmax_shared),
        show_edges=True,
        edge_color="#1A1A1A",
        line_width=0.9,
        ambient=0.45,
        diffuse=0.55,
        specular=0.05,
        show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    # View from -Y slightly elevated so X-Z collapse plane is right in front and 3D depth is visible!
    dist = 3.2 * vmax_shared
    pl.camera_position = [
        (0.28 * dist, -0.92 * dist, 0.28 * dist),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    ]
    pl.camera.parallel_scale = 1.12 * vmax_shared
    img = pl.screenshot(return_img=True)
    pl.close()
    return img


def main():
    base_res = "DEM-validation/results"
    out_dir = os.path.join(base_res, "comparison")
    os.makedirs(out_dir, exist_ok=True)

    groups = ["sphere", "real", "virtual"]
    titles = {
        "sphere": "(a) Sphere",
        "real": "(b) Real",
        "virtual": "(c) Virtual",
    }

    # 1. Load all 3 groups' data & compute uniform metrics
    gdata = {}
    summary_rows = []
    for g in groups:
        gdir = os.path.join(base_res, g)
        with open(os.path.join(gdir, "run_summary.json")) as f:
            rs = json.load(f)
        with open(os.path.join(gdir, "dem_metrics.json")) as f:
            dm = json.load(f)
        meta = np.load(os.path.join(gdir, "particle_meta.npz"))
        df_dep = pd.read_csv(os.path.join(gdir, "deposited_clumps.csv"))
        df_col = pd.read_csv(os.path.join(gdir, "collapsed_clumps.csv"))
        pos_dep = df_dep[["X", "Y", "Z"]].values
        pos_col = df_col[["X", "Y", "Z"]].values
        disp_mm = np.linalg.norm(pos_col - pos_dep, axis=1) * 1000.0
        c_col = compute_contact_metrics(os.path.join(gdir, "collapsed_contacts.csv"), len(df_col), mu=0.5)
        theta_r, bx, bz, fit_p, span = compute_repose_angle(pos_col[:, 0], pos_col[:, 2], 0.5 * meta["d_eqs"])

        # Volume coverage from clump npz if applicable
        if g == "real":
            vol_cov = float(np.load("DEM-validation/clumps/real_100/clumps_real.npz")["vol_coverage"].mean() * 100.0)
        elif g == "virtual":
            vol_cov = float(np.load("DEM-validation/clumps/virtual_1000/clumps_virtual.npz")["vol_coverage"].mean() * 100.0)
        else:
            vol_cov = 100.0

        gdata[g] = {
            "rs": rs,
            "dm": dm,
            "meta": meta,
            "df_dep": df_dep,
            "df_col": df_col,
            "disp_mm": disp_mm,
            "c_col": c_col,
            "theta_r": theta_r,
            "bx": bx,
            "bz": bz,
            "fit_p": fit_p,
            "span": span,
            "vol_cov": vol_cov,
        }
        summary_rows.append({
            "Group": g.capitalize(),
            "Avg_Spheres": round(rs["avg_spheres_per_clump"], 2),
            "Vol_Cov_%": round(vol_cov, 2),
            "H0_mm": round(dm["H0_mm"], 2),
            "Porosity_n0_core": round(dm["porosity_n0_core"], 4),
            "H_final_mm": round(dm["H_final_mm"], 2),
            "Runout_L98_mm": round(dm["runout_p98_mm"], 2),
            "Repose_Angle_deg": round(dm["repose_angle_deg"], 2),
            "Mean_Disp_mm": round(dm["disp_mean_mm"], 2),
            "Coord_Num_Z": round(dm["coordination_number"], 2),
            "Im_Mean": round(dm["Im_mean"], 4),
            "P_Im_ge_0.8_%": round(dm["P_Im_ge_0.8"] * 100.0, 2),
            "a_c_3D": round(dm["a_c_3d"], 3),
            "a_c_2D_XZ": round(dm["a_c_2d_xz"], 3),
        })

    df_tab = pd.DataFrame(summary_rows)
    df_tab.to_csv(os.path.join(out_dir, "table4_dem_summary.csv"), index=False)
    print("\n=== TABLE 4: THREE-GROUP DEM COMPARISON SUMMARY ===")
    print(df_tab.to_string(index=False))

    # Write clean Markdown & LaTeX table
    r_row = df_tab[df_tab["Group"] == "Real"].iloc[0]
    v_row = df_tab[df_tab["Group"] == "Virtual"].iloc[0]
    s_row = df_tab[df_tab["Group"] == "Sphere"].iloc[0]

    md_lines = [
        "# Table 4: DEM Granular Column Collapse Comparison (`Sphere` vs. `Real` vs. `Virtual`)",
        "",
        "| Metric | Sphere | Real | Virtual | `|Virtual - Real|` | Rel. Diff (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    metric_specs = [
        ("Avg. sub-spheres / clump", "Avg_Spheres", ".2f"),
        ("Clump volume coverage (%)", "Vol_Cov_%", ".2f"),
        ("Settled column height $H_0$ (mm)", "H0_mm", ".2f"),
        ("Initial core porosity $n_0$", "Porosity_n0_core", ".4f"),
        ("Final crest height $H_\\infty$ (mm)", "H_final_mm", ".2f"),
        ("Runout distance $L_{98}$ (mm)", "Runout_L98_mm", ".2f"),
        ("**Stable repose angle $\\theta_r$ (°)**", "Repose_Angle_deg", ".2f"),
        ("Mean particle displacement (mm)", "Mean_Disp_mm", ".2f"),
        ("Coordination number $Z$", "Coord_Num_Z", ".2f"),
        ("Mean friction mobilization $\\bar{I}_m$", "Im_Mean", ".4f"),
        ("**High mobilization $P(I_m \\ge 0.8)$ (%)**", "P_Im_ge_0.8_%", ".2f"),
        ("3D fabric anisotropy $a_c^{\\text{3D}}$", "a_c_3D", ".3f"),
        ("2D X–Z fabric anisotropy $a_c^{\\text{2D}}$", "a_c_2D_XZ", ".3f"),
    ]
    for label, col, fmt in metric_specs:
        sv, rv, vv = float(s_row[col]), float(r_row[col]), float(v_row[col])
        adiff = abs(vv - rv)
        rdiff = adiff / max(abs(rv), 1e-12) * 100.0
        md_lines.append(f"| {label} | {sv:{fmt}} | {rv:{fmt}} | {vv:{fmt}} | {adiff:{fmt}} | {rdiff:.2f}% |")

    with open(os.path.join(out_dir, "table4_dem_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # ==========================================
    # 2. Load True 3D Stone Meshes for PyVista Rendering (Wei Fig. 10 & Fig. 8b)
    # ==========================================
    print("\nLoading true 3D stone meshes for PyVista publication rendering...")
    real_tpls = load_decimated_real_templates("data/generation", target_tris=320)
    virt_tpls = load_lightweight_virtual_templates("results/generation/re_coor_fibonacci_sampling", n_verts=220)
    tpl_map = {"sphere": None, "real": real_tpls, "virtual": virt_tpls}

    # Unified viewport bounds across all 3 collapsed slopes for 100% fair visual scale!
    x_max_shared = float(np.ceil(max(gdata[g]["dm"]["runout_max_mm"] for g in groups) / 5.0) * 5.0)
    x_max_shared = min(max(x_max_shared, 60.0), 85.0)
    z_max_shared = 40.0
    disp_vmax = float(np.ceil(max(np.percentile(gdata[g]["disp_mm"], 98) for g in groups) / 5.0) * 5.0)
    disp_vmax = min(max(disp_vmax, 45.0), 65.0)

    print(f"Rendering Fig. 13 (3D collapsed slopes: X=[0, {x_max_shared} mm], Z=[0, {z_max_shared} mm], disp=[0, {disp_vmax} mm])...")
    col_imgs = {}
    dep_imgs = {}
    for g in groups:
        poly_col = build_combined_pyvista_mesh(g, gdata[g]["df_col"], gdata[g]["meta"], tpl_map[g], gdata[g]["disp_mm"])
        col_imgs[g] = render_collapse_panel_pyvista(
            poly_col, x_max_mm=x_max_shared, z_max_mm=z_max_shared, clim=(0.0, disp_vmax), cmap="turbo", win_size=(1200, 680)
        )
        z_dep_mm = gdata[g]["df_dep"]["Z"].values * 1000.0
        poly_dep = build_combined_pyvista_mesh(g, gdata[g]["df_dep"], gdata[g]["meta"], tpl_map[g], z_dep_mm)
        dep_imgs[g] = render_column_panel_pyvista(poly_dep, x_max_mm=15.0, z_max_mm=78.0, cmap="viridis", win_size=(420, 960))

    # --- Save Fig. 13: 3-panel collapsed 3D slopes (Wei Fig. 10) ---
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "figure.dpi": 300,
    })
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.3), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(col_imgs[g])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        tr = gdata[g]["dm"]["repose_angle_deg"]
        l98 = gdata[g]["dm"]["runout_p98_mm"]
        ax.set_xlabel(f"{titles[g]}  ($\\theta_r = {tr:.1f}^\\circ$, $L_{{98}} = {l98:.1f}$ mm)", fontsize=9.5, fontweight="bold", labelpad=5)

    fig.subplots_adjust(left=0.01, right=0.91, top=0.97, bottom=0.14, wspace=0.03)
    cax = fig.add_axes([0.925, 0.19, 0.016, 0.72])
    sm = cm.ScalarMappable(cmap=cm.turbo, norm=Normalize(vmin=0.0, vmax=disp_vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("Displacement (mm)", fontsize=9, fontweight="bold")
    cbar.ax.tick_params(labelsize=8)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig13_collapse_3d_slopes.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig13_collapse_3d_slopes.pdf / .png")

    # --- Save Fig. S1: Deposited 3D Columns (Wei Fig. 8b) ---
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 4.6), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(dep_imgs[g])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        h0 = gdata[g]["dm"]["H0_mm"]
        n0 = gdata[g]["dm"]["porosity_n0_core"]
        ax.set_xlabel(f"{titles[g]}\n$H_0={h0:.1f}$ mm, $n_0={n0:.3f}$", fontsize=8.5, fontweight="bold", labelpad=4)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig_deposition_3d_columns.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig_deposition_3d_columns.pdf / .png")

    # ==========================================
    # 3. Fig. 14a: Friction Mobilization Index I_m (Wei Fig. 11)
    # ==========================================
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    styles = {
        "sphere": {"color": "#E64B35", "marker": "^", "ls": "--", "label": "Sphere"},
        "real":   {"color": "#222222", "marker": "s", "ls": "-",  "label": "Real"},
        "virtual":{"color": "#3C5488", "marker": "o", "ls": "-.", "label": "Virtual"},
    }

    fig, ax = plt.subplots(figsize=(5.0, 3.8), dpi=300, facecolor="white")
    for g in groups:
        im_vals = gdata[g]["c_col"]["Im"]
        hist, _ = np.histogram(im_vals, bins=bins)
        prob = hist / max(hist.sum(), 1) * 100.0
        st = styles[g]
        p80 = gdata[g]["dm"]["P_Im_ge_0.8"] * 100.0
        ax.plot(
            centers, prob,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.7, ms=5.0, markerfacecolor="white", markeredgewidth=1.3,
            label=f"{st['label']} ($P(I_m\\geq 0.8)={p80:.1f}\\%$)",
        )
    ax.axvspan(0.8, 1.0, color="#E64B35", alpha=0.08)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("Friction mobilization index, $I_m = f_t / (\\mu f_n)$", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Probability (%)", fontsize=9.5, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.45)
    ax.tick_params(direction="in", labelsize=8.5)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig14a_mobilization_Im.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14a_mobilization_Im.pdf / .png")

    # ==========================================
    # 4. Fig. 14b: 3D Contact Normal Polar Distributions (Wei Fig. 12)
    # ==========================================
    # Compute shared vmax across all 3 groups for fair grayscale & radial comparison
    vmax_list = []
    for g in groups:
        _, vm = build_3d_spherical_histogram_mesh(gdata[g]["c_col"]["normals"], n_theta=12, n_phi=24)
        vmax_list.append(vm)
    vmax_fab = float(np.ceil(max(vmax_list) / 5.0) * 5.0)
    print(f"Rendering Fig. 14b (3D spherical contact fabric rose diagrams, shared vmax={vmax_fab:.1f})...")

    fab_imgs = {}
    for g in groups:
        fab_imgs[g] = render_3d_fabric_panel(gdata[g]["c_col"]["normals"], vmax_shared=vmax_fab, win_size=(700, 700))

    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.4), dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(fab_imgs[g])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ac3 = gdata[g]["dm"]["a_c_3d"]
        ax.set_xlabel(f"{titles[g]}  ($a_c = {ac3:.2f}$)", fontsize=9.5, fontweight="bold", labelpad=4)

    fig.subplots_adjust(left=0.01, right=0.90, top=0.97, bottom=0.12, wspace=0.02)
    cax = fig.add_axes([0.92, 0.16, 0.018, 0.76])
    sm_g = cm.ScalarMappable(cmap=cm.gray, norm=Normalize(vmin=0.0, vmax=vmax_fab))
    sm_g.set_array([])
    cbar_g = fig.colorbar(sm_g, cax=cax)
    cbar_g.set_label("Normalized contact count", fontsize=8.5, fontweight="bold")
    cbar_g.ax.tick_params(labelsize=8)

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig14b_3d_contact_fabric.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14b_3d_contact_fabric.pdf / .png")

    # ==========================================
    # 5. Combined Fig. 14 (Left: I_m curves; Right: 3x 3D Contact Fabric)
    # ==========================================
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
            centers, prob,
            color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.6, ms=4.5, markerfacecolor="white", markeredgewidth=1.2,
            label=f"{st['label']} ({p80:.1f}%)",
        )
    ax_im.axvspan(0.8, 1.0, color="#E64B35", alpha=0.08)
    ax_im.set_xlim(0.0, 1.02)
    ax_im.set_ylim(0.0, None)
    ax_im.set_xlabel("Friction mobilization index $I_m$", fontsize=9, fontweight="bold")
    ax_im.set_ylabel("Probability (%)", fontsize=9, fontweight="bold")
    ax_im.set_title("(a) Contact mobilization $I_m$", fontsize=9.5, fontweight="bold", pad=6)
    ax_im.grid(True, ls="--", alpha=0.45)
    ax_im.tick_params(direction="in", labelsize=8)
    ax_im.legend(loc="upper left", fontsize=7.8, title="Group ($I_m \\geq 0.8$)", title_fontsize=7.8, frameon=True)

    fab_titles = {"sphere": "(b) Sphere", "real": "(c) Real", "virtual": "(d) Virtual"}
    for idx, g in enumerate(groups):
        ax_f = fig.add_subplot(gs[0, idx + 1])
        ax_f.imshow(fab_imgs[g])
        ax_f.set_xticks([])
        ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_visible(False)
        ac3 = gdata[g]["dm"]["a_c_3d"]
        ax_f.set_title(f"{fab_titles[g]} ($a_c={ac3:.2f}$)", fontsize=9.2, fontweight="bold", pad=6)

    cax_c = fig.add_subplot(gs[0, 4])
    cbar_c = fig.colorbar(sm_g, cax=cax_c)
    cbar_c.set_label("Norm. contact count", fontsize=8.5, fontweight="bold")
    cbar_c.ax.tick_params(labelsize=7.8)

    fig.subplots_adjust(left=0.05, right=0.95, top=0.88, bottom=0.14)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig14_combined_im_and_fabric.{ext}"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("Saved fig14_combined_im_and_fabric.pdf / .png")
    print(f"\nALL PHASE 3 OUTPUTS COMPLETED in {out_dir}!")


if __name__ == "__main__":
    main()
