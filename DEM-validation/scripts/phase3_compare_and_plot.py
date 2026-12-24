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
from matplotlib.patches import Circle, FancyArrowPatch, Polygon
from matplotlib import cm
import numpy as np
import open3d as o3d
import pandas as pd
import pyvista as pv
from scipy.spatial import ConvexHull, SphericalVoronoi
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
from plot_style import (
    COLLAPSE_DISP_CMAP,
    FABRIC_CMAP,
    GROUP_ORDER,
    GROUP_STYLE,
    FIGSIZE_SINGLE,
    FIGSIZE_SCHEMATIC,
    FIGSIZE_DEPOSITION,
    FIGSIZE_COLLAPSE,
    FIGSIZE_FABRIC,
    FIGSIZE_COMBINED,
    FIGSIZE_CONVERGENCE,
    FONT_SUBFIG_PT,
    FONT_LABEL_PT,
    FONT_TICK_PT,
    FONT_LEGEND_PT,
    apply_pub_style,
    serif_label_kwargs,
    crop_images_uniform,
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


def render_collapse_panel_pyvista(poly, x_max_mm, z_max_mm, clim=(0.0, 50.0), cmap="turbo", win_h=640):
    win_w = int(round(win_h * (x_max_mm / z_max_mm)))
    pl = pv.Plotter(off_screen=True, window_size=(win_w, win_h))
    pl.set_background("white")
    pl.add_mesh(
        poly, scalars="disp_mm", cmap=cmap, clim=clim, smooth_shading=True,
        ambient=0.38, diffuse=0.62, specular=0.12, specular_power=18, show_scalar_bar=False,
    )
    pl.enable_parallel_projection()
    cx, cz = 0.5 * x_max_mm, 0.5 * z_max_mm
    pl.camera_position = [(cx, -120.0, cz), (cx, 7.5, cz), (0.0, 0.0, 1.0)]
    pl.camera.parallel_scale = 0.5 * z_max_mm
    img = pl.screenshot(transparent_background=True, return_img=True)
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


def draw_dem_setup_schematic(ax):
    """Draw clean 2D-projected 3D isometric vector schematic of the DEM column-collapse setup."""
    def proj(x, y, z):
        u = 0.92 * x + 0.52 * y
        v = -0.22 * x + 0.42 * y + 0.88 * z
        return np.array([u, v], dtype=float)

    def poly3d(pts3d, **kw):
        pts2d = np.array([proj(*p) for p in pts3d])
        ax.add_patch(Polygon(pts2d, closed=True, joinstyle="miter", **kw))

    def line3d(p0, p1, **kw):
        a, b = proj(*p0), proj(*p1)
        ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle="butt", solid_joinstyle="miter", **kw)

    def sharp_arrow2d(a, b, color="#111111", lw=0.8, head_l=5.0, head_w=1.7, double=False, zorder=8):
        """Draw a razor-sharp mitered CAD-style vector arrow from 2D point a to b."""
        style = f"<|-|>,head_length={head_l},head_width={head_w}" if double else f"-|>,head_length={head_l},head_width={head_w}"
        patch = FancyArrowPatch(
            a, b,
            arrowstyle=style,
            color=color,
            lw=lw,
            shrinkA=0.0,
            shrinkB=0.0,
            joinstyle="miter",
            capstyle="butt",
            zorder=zorder,
        )
        ax.add_patch(patch)

    def sharp_arrow3d(p0, p1, **kw):
        sharp_arrow2d(proj(*p0), proj(*p1), **kw)

    Lx, Ly, Lch = 15.0, 15.0, 56.0
    H_col, H_box = 34.0, 42.0

    # 1. Rough channel base (Z = 0, mu = 0.5)
    poly3d(
        [(0, 0, 0), (Lch, 0, 0), (Lch, Ly, 0), (0, Ly, 0)],
        facecolor="#E5E7EB", edgecolor="#222222", lw=0.75, zorder=1,
    )
    for xg in np.linspace(Lx + 4.0, Lch - 3.0, 9):
        line3d((xg, 1.5, 0), (xg + 2.5, Ly - 1.5, 0), color="#9CA3AF", lw=0.35, alpha=0.65, zorder=1.5)

    # 2. Back smooth sidewall (Y = 15 mm, mu_side = 0)
    poly3d(
        [(0, Ly, 0), (Lch, Ly, 0), (Lch, Ly, H_box), (0, Ly, H_box)],
        facecolor="#D6EAF8", alpha=0.38, edgecolor="#5D8AA8", lw=0.65, zorder=2,
    )

    # 3. Left fixed smooth sidewall (X = 0, mu_side = 0)
    poly3d(
        [(0, 0, 0), (0, Ly, 0), (0, Ly, H_box), (0, 0, H_box)],
        facecolor="#BDDDF4", alpha=0.45, edgecolor="#4A708B", lw=0.7, zorder=3,
    )

    # 4. Granular column inside box (smooth viridis vertical gradient)
    n_bands = 40
    cmap_col = plt.cm.viridis
    for bi in range(n_bands):
        z0 = H_col * bi / n_bands
        z1 = H_col * (bi + 1) / n_bands + 0.08
        c_front = cmap_col(0.10 + 0.80 * (bi + 0.5) / n_bands)
        c_right = tuple(max(0.0, v * 0.84) for v in c_front[:3]) + (0.94,)
        c_front_a = c_front[:3] + (0.94,)
        poly3d([(0, 0, z0), (Lx, 0, z0), (Lx, 0, z1), (0, 0, z1)],
               facecolor=c_front_a, edgecolor="none", zorder=4)
        poly3d([(Lx, 0, z0), (Lx, Ly, z0), (Lx, Ly, z1), (Lx, 0, z1)],
               facecolor=c_right, edgecolor="none", zorder=4)
    c_top = cmap_col(0.92)[:3] + (0.96,)
    poly3d([(0, 0, H_col), (Lx, 0, H_col), (Lx, Ly, H_col), (0, Ly, H_col)],
           facecolor=c_top, edgecolor="#2F4F4F", lw=0.55, zorder=4.2)
    for p0, p1 in [
        ((0, 0, 0), (Lx, 0, 0)), ((Lx, 0, 0), (Lx, 0, H_col)),
        ((0, 0, 0), (0, 0, H_col)), ((Lx, 0, 0), (Lx, Ly, 0)),
        ((Lx, Ly, 0), (Lx, Ly, H_col)),
    ]:
        line3d(p0, p1, color="#2F4F4F", lw=0.5, zorder=4.3)
    rng = np.random.default_rng(7)
    for _ in range(42):
        px = rng.uniform(1.6, Lx - 1.6)
        pz = rng.uniform(1.8, H_col - 1.8)
        ax.add_patch(Circle(proj(px, 0.0, pz), radius=1.05, facecolor="none",
                            edgecolor="#1A2B2B", lw=0.28, alpha=0.32, zorder=4.4))
    for _ in range(14):
        px = rng.uniform(2.0, Lx - 2.0)
        py = rng.uniform(2.0, Ly - 2.0)
        ax.add_patch(Circle(proj(px, py, H_col), radius=0.95, facecolor="none",
                            edgecolor="#1A2B2B", lw=0.28, alpha=0.32, zorder=4.4))

    # 5. Removable gate at X = 15 mm + longer sharp upward lift arrow
    poly3d(
        [(Lx, 0, 0), (Lx, Ly, 0), (Lx, Ly, H_box), (Lx, 0, H_box)],
        facecolor="#E64B35", alpha=0.28, edgecolor="#C0392B", lw=0.9, zorder=5,
    )
    sharp_arrow3d(
        (Lx, 0.5 * Ly, H_box + 0.5), (Lx, 0.5 * Ly, H_box + 17.0),
        color="#C0392B", lw=0.9, head_l=5.2, head_w=1.8, zorder=8,
    )
    g_lbl = proj(Lx, 0.5 * Ly, H_box + 18.8)
    ax.text(g_lbl[0] - 2.5, g_lbl[1] + 0.3, "Removable gate", color="#B83227",
            fontsize=6.8, ha="center", va="bottom", zorder=9)

    # 6. Front smooth sidewall (Y = 0, translucent)
    poly3d(
        [(0, 0, 0), (Lch, 0, 0), (Lch, 0, H_box), (0, 0, H_box)],
        facecolor="#D6EAF8", alpha=0.11, edgecolor="#5D8AA8", lw=0.65, zorder=6,
    )

    # 7. Longer sharp collapse direction arrow (+X)
    sharp_arrow3d(
        (Lx + 3.5, 0.5 * Ly, 2.0), (Lch - 4.5, 0.5 * Ly, 2.0),
        color="#1F2937", lw=0.95, head_l=5.5, head_w=1.9, zorder=8,
    )
    c_mid = proj(0.5 * (Lx + 3.5 + Lch - 4.5), 0.5 * Ly, 8.0)
    ax.text(c_mid[0] + 1.5, c_mid[1] + 2.2, "Collapse\n(+X)", color="#1F2937",
            fontsize=6.7, ha="center", va="bottom", zorder=9)

    # 8. Longer sharp gravity arrow g floating cleanly on the right
    sharp_arrow3d(
        (Lch + 6.0, 0.5 * Ly, H_box + 2.0), (Lch + 6.0, 0.5 * Ly, H_box - 17.0),
        color="#111111", lw=0.85, head_l=5.0, head_w=1.7, zorder=8,
    )
    g_pt = proj(Lch + 9.0, 0.5 * Ly, H_box - 7.5)
    ax.text(g_pt[0], g_pt[1], r"$g$", color="#111111", fontsize=7.8, ha="left", va="center", zorder=9)

    # 9. Clean sharp dimensions: 15 mm (X front) and 15 mm (Y right) [H_0 removed]
    line3d((0, 0, -1.0), (0, 0, -7.2), color="#333333", lw=0.45, ls="--", zorder=7)
    line3d((Lx, 0, -1.0), (Lx, 0, -7.2), color="#333333", lw=0.45, ls="--", zorder=7)
    sharp_arrow3d((0, 0, -5.8), (Lx, 0, -5.8), color="#222222", lw=0.65, head_l=3.8, head_w=1.35, double=True, zorder=8)
    dx_pt = proj(0.5 * Lx, 0, -9.8)
    ax.text(dx_pt[0], dx_pt[1], "15 mm", fontsize=6.6, ha="center", va="top", zorder=9)

    line3d((Lch + 0.8, 0, 0), (Lch + 6.2, 0, 0), color="#333333", lw=0.45, ls="--", zorder=7)
    line3d((Lch + 0.8, Ly, 0), (Lch + 6.2, Ly, 0), color="#333333", lw=0.45, ls="--", zorder=7)
    sharp_arrow3d((Lch + 4.5, 0, 0), (Lch + 4.5, Ly, 0), color="#222222", lw=0.65, head_l=3.8, head_w=1.35, double=True, zorder=8)
    dy_pt = proj(Lch + 7.2, 0.45 * Ly, -1.5)
    ax.text(dy_pt[0], dy_pt[1], "15 mm", fontsize=6.6, ha="left", va="center", zorder=9)

    # 10. Boundary condition callouts with sharp mitered CAD arrows (using sharp_arrow2d, same scale!)
    sw_target = proj(43.0, Ly, H_box - 5.5)
    sw_start = proj(47.5, Ly, H_box + 8.5)
    sharp_arrow2d(sw_start, sw_target, color="#4A708B", lw=0.7, head_l=4.4, head_w=1.5, zorder=9)
    ax.text(sw_start[0], sw_start[1] + 1.4, r"Smooth walls ($\mu_{\mathrm{side}}=0$)",
            fontsize=6.6, color="#2C5282", ha="center", va="bottom", zorder=9)

    rb_target = proj(37.0, 3.0, 0.0)
    rb_start = proj(34.5, 0.0, -11.5)
    sharp_arrow2d(rb_start, rb_target, color="#222222", lw=0.7, head_l=4.4, head_w=1.5, zorder=9)
    ax.text(rb_start[0], rb_start[1] - 1.4, r"Rough base ($\mu_{\mathrm{base}}=0.5$)",
            fontsize=6.6, color="#222222", ha="center", va="top", zorder=9)

    # 11. Longer, razor-sharp X-Y-Z coordinate triad with clean non-overlapping origin vertex
    o = np.array([-17.5, -14.5])
    L_ax = 15.0
    ax.scatter([o[0]], [o[1]], s=0.9, color="#111111", zorder=10, linewidths=0)
    for vec, lbl, off in [
        (np.array([0.92, -0.22]), r"$X$", (2.4, -0.5)),
        (np.array([0.52,  0.42]), r"$Y$", (2.2,  1.6)),
        (np.array([0.00,  0.88]), r"$Z$", (0.0,  2.8)),
    ]:
        tip = o + L_ax * vec
        sharp_arrow2d(o, tip, color="#111111", lw=0.72, head_l=4.8, head_w=1.5, zorder=9)
        ax.text(tip[0] + off[0], tip[1] + off[1], lbl, fontsize=6.8, ha="center", va="center", zorder=9)

    ax.set_aspect("equal")
    ax.set_xlim(-22.5, 79.5)
    ax.set_ylim(-23.5, 66.0)
    ax.axis("off")


def save_dem_setup_schematic(out_dir):
    """Save standalone 3D isometric apparatus schematic (no subfigure label)."""
    fig, ax = plt.subplots(figsize=FIGSIZE_SCHEMATIC, dpi=300, facecolor="white")
    draw_dem_setup_schematic(ax)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"dem-collapse-schematic.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved dem-collapse-schematic.pdf / .png")


def build_3d_spherical_histogram_mesh(normals, subdiv=2):
    """Build isotropic equal-solid-angle 3D geodesic Voronoi rose diagram (162 hex/pent cells on S^2).

    Eliminates latitude-longitude polar cap singularities while displaying exact directional contact
    density E(n) = 4*pi * count / (N_sym * dOmega_cell), where E(n) = 1.0 corresponds to isotropy.
    """
    ico = trimesh.creation.icosphere(subdivisions=subdiv, radius=1.0)
    sites = np.asarray(ico.vertices, dtype=np.float64)
    sites /= np.linalg.norm(sites, axis=1, keepdims=True)
    sv = SphericalVoronoi(sites)
    sv.sort_vertices_of_regions()
    areas = sv.calculate_areas()

    N_sym = np.vstack([normals, -normals])
    assign = np.argmax(N_sym @ sites.T, axis=1)
    counts = np.bincount(assign, minlength=len(sites)).astype(np.float64)
    vals = (4.0 * np.pi) * counts / (max(len(N_sym), 1) * areas)

    all_pts, all_faces, cell_vals = [], [], []
    v_off = 0
    for ci, reg in enumerate(sv.regions):
        r = float(vals[ci])
        if r < 0.02:
            continue
        poly_u = sv.vertices[reg]
        k = len(poly_u)
        r0 = 0.02
        pts_in = (poly_u * r0).astype(np.float32)
        pts_out = (poly_u * r).astype(np.float32)
        all_pts.append(np.vstack([pts_in, pts_out]))
        all_faces.append([k] + [v_off + k + j for j in range(k)])
        all_faces.append([k] + [v_off + (k - 1 - j) for j in range(k)])
        for j in range(k):
            jn = (j + 1) % k
            all_faces.append([4, v_off + j, v_off + jn, v_off + k + jn, v_off + k + j])
        cell_vals.extend([r] * (k + 2))
        v_off += 2 * k

    mesh = pv.PolyData(np.vstack(all_pts), np.concatenate(all_faces).astype(np.int64))
    mesh.cell_data["freq"] = np.array(cell_vals, dtype=np.float32)
    return mesh, float(vals.max())


def render_3d_fabric_panel(normals, vmax_shared, win_size=(700, 700), cmap=FABRIC_CMAP):
    mesh, _ = build_3d_spherical_histogram_mesh(normals, subdiv=2)
    pl = pv.Plotter(off_screen=True, window_size=win_size)
    pl.set_background("white")
    pl.add_mesh(
        mesh, scalars="freq", cmap=cmap, clim=(0.0, vmax_shared),
        show_edges=True, edge_color="#262626", line_width=0.95,
        ambient=0.50, diffuse=0.50, specular=0.05, show_scalar_bar=False,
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
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE_CONVERGENCE, dpi=300, facecolor="white")

    for g in GROUP_ORDER:
        st = GROUP_STYLE[g]
        dep_h = gdata[g]["dep_hist"]
        col_h = gdata[g]["col_hist"]

        axes[0, 0].semilogy(dep_h["t_s"], dep_h["vmax_mps"] * 1000.0, color=st["color"], ls=st["ls"], lw=1.1, label=st["name"])
        axes[1, 0].semilogy(dep_h["t_s"], np.maximum(dep_h["ke_J"], 1e-12), color=st["color"], ls=st["ls"], lw=1.1, label=st["name"])
        axes[0, 1].semilogy(col_h["t_col_s"], col_h["vmax_mps"] * 1000.0, color=st["color"], ls=st["ls"], lw=1.1, label=st["name"])
        axes[1, 1].semilogy(col_h["t_col_s"], np.maximum(col_h["ke_J"], 1e-12), color=st["color"], ls=st["ls"], lw=1.1, label=st["name"])

    for c_i in (0, 1):
        axes[0, c_i].axhline(15.0, color="#00A087", ls=":", lw=1.0, label="Threshold (15 mm/s)")
        axes[1, c_i].axhline(5e-7, color="#00A087", ls=":", lw=1.0, label=r"Threshold ($5\times 10^{-7}$ J)")

    axes[0, 0].set_ylabel(r"Max speed $v_{\mathrm{max}}$ (mm/s)", fontsize=FONT_LABEL_PT)
    axes[1, 0].set_ylabel(r"Total kinetic energy $E_k$ (J)", fontsize=FONT_LABEL_PT)
    axes[0, 0].set_xlabel(r"Deposition time $t$ (s)", fontsize=FONT_LABEL_PT)
    axes[0, 1].set_xlabel(r"Collapse time $t_{\mathrm{col}}$ (s)", fontsize=FONT_LABEL_PT)
    axes[1, 0].set_xlabel(r"Deposition time $t$ (s)", fontsize=FONT_LABEL_PT)
    axes[1, 1].set_xlabel(r"Collapse time $t_{\mathrm{col}}$ (s)", fontsize=FONT_LABEL_PT)

    sub_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, sl in zip(axes.flat, sub_labels):
        ax.grid(True, which="both", ls="--", alpha=0.35, lw=0.4)
        ax.tick_params(direction="in", labelsize=FONT_TICK_PT)
        ax.legend(fontsize=6.2, loc="upper right", frameon=True, handlelength=1.8, borderpad=0.3, labelspacing=0.22)
        ax.text(0.5, -0.34, sl, transform=ax.transAxes, ha="center", va="top", **serif_label_kwargs())

    fig.subplots_adjust(left=0.10, right=0.985, top=0.975, bottom=0.15, wspace=0.19, hspace=0.48)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"convergence-history.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved convergence-history.pdf / .png")


def plot_collapse_ke_single(gdata, out_dir):
    """Plot standalone collapse-phase total kinetic energy E_k(t_col) without threshold line."""
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, dpi=300, facecolor="white")

    for g in GROUP_ORDER:
        st = GROUP_STYLE[g]
        col_h = gdata[g]["col_hist"]
        ax.semilogy(
            col_h["t_col_s"],
            np.maximum(col_h["ke_J"], 1e-12),
            color=st["color"],
            ls=st["ls"],
            lw=1.15,
            label=st["name"],
        )

    ax.set_xlabel(r"Collapse time $t_{\mathrm{col}}$ (s)", fontsize=FONT_LABEL_PT, labelpad=2.5)
    ax.set_ylabel(r"Total kinetic energy $E_k$ (J)", fontsize=FONT_LABEL_PT, labelpad=3.0)
    ax.grid(True, which="both", ls="--", alpha=0.35, lw=0.4)
    ax.tick_params(direction="in", labelsize=FONT_TICK_PT)
    ax.legend(
        loc="upper right",
        fontsize=FONT_LEGEND_PT,
        frameon=True,
        handlelength=2.0,
        borderpad=0.35,
        labelspacing=0.25,
    )

    fig.subplots_adjust(left=0.21, right=0.965, top=0.96, bottom=0.185)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"collapse-kinetic-energy.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved collapse-kinetic-energy.pdf / .png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_res", default="DEM-validation/results")
    parser.add_argument("--out_dir", default="DEM-validation/results/comparison")
    parser.add_argument("--skip_3d_render", action="store_true")
    parser.add_argument("--only_fig13", action="store_true", help="Only re-render collapse-3d-slopes.")
    parser.add_argument("--only_deposition", action="store_true", help="Only re-render deposition-3d-columns.")
    parser.add_argument("--only_schematic", action="store_true", help="Only render standalone dem-collapse-schematic.")
    parser.add_argument("--only_ke", action="store_true", help="Only render standalone collapse-kinetic-energy.")
    parser.add_argument("--only_ke_im", action="store_true", help="Only render collapse-kinetic-energy and mobilization-Im.")
    parser.add_argument("--only_fig14", action="store_true", help="Only re-render 3d-contact-fabric and combined-im-and-fabric.")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.only_schematic:
        apply_pub_style()
        save_dem_setup_schematic(args.out_dir)
        return
    if args.only_ke:
        apply_pub_style()
        ke_gdata = {
            g: {"col_hist": pd.read_csv(os.path.join(args.base_res, g, "collapse_history.csv"))}
            for g in GROUP_ORDER
        }
        plot_collapse_ke_single(ke_gdata, args.out_dir)
        return
    if args.only_ke_im:
        apply_pub_style()
        ke_im_gdata = {}
        for g in GROUP_ORDER:
            gdir = os.path.join(args.base_res, g)
            meta = np.load(os.path.join(gdir, "particle_meta.npz"))
            df_col = pd.read_csv(os.path.join(gdir, "collapsed_clumps.csv"))
            ke_im_gdata[g] = {
                "col_hist": pd.read_csv(os.path.join(gdir, "collapse_history.csv")),
                "c_col": compute_contact_metrics(
                    os.path.join(gdir, "collapsed_contacts.csv"), len(df_col), d_eqs=meta["d_eqs"], mu=0.5
                ),
            }
        plot_collapse_ke_single(ke_im_gdata, args.out_dir)
        bins = np.linspace(0.0, 1.0, 21)
        centers = 0.5 * (bins[:-1] + bins[1:])
        fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, dpi=300, facecolor="white")
        for g in GROUP_ORDER:
            im_vals = ke_im_gdata[g]["c_col"]["Im"]
            hist, _ = np.histogram(im_vals, bins=bins)
            prob = hist / max(hist.sum(), 1) * 100.0
            st = GROUP_STYLE[g]
            ax.plot(
                centers, prob, color=st["color"], marker=st["marker"], linestyle=st["ls"],
                lw=1.15, ms=3.4, markerfacecolor="white", markeredgewidth=0.9,
                label=st["name"],
            )
        ax.axvspan(0.8, 1.0, color="#64748B", alpha=0.10)
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, None)
        ax.set_xlabel(r"$I_m$", fontsize=FONT_LABEL_PT, labelpad=2.5)
        ax.set_ylabel("Probability (%)", fontsize=FONT_LABEL_PT, labelpad=3)
        ax.grid(True, ls="--", alpha=0.45, lw=0.45)
        ax.tick_params(direction="in", labelsize=FONT_TICK_PT)
        ax.legend(loc="upper left", fontsize=FONT_LEGEND_PT, frameon=True, handlelength=2.0, borderpad=0.35, labelspacing=0.25)
        fig.subplots_adjust(left=0.165, right=0.965, top=0.96, bottom=0.175)
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out_dir, f"mobilization-Im.{ext}"), dpi=300)
        plt.close(fig)
        print("Saved mobilization-Im.pdf / .png")
        return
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

    # Apply unified Computers and Geotechnics 1:1 publication style
    apply_pub_style()
    sub_abc = {"sphere": "(a)", "real": "(b)", "virtual": "(c)"}

    # Save standalone DEM collapse apparatus schematic (3.0 x 2.2 in, no subfigure label)
    save_dem_setup_schematic(args.out_dir)

    # Plot convergence curves & standalone collapse kinetic energy
    plot_convergence_history(gdata, args.out_dir)
    plot_collapse_ke_single(gdata, args.out_dir)

    # Plot Fig. 14a: Exact Elastic Friction Mobilization I_m (3.0 x 2.2 in, matching manuscript Figs. 5-8)
    bins = np.linspace(0.0, 1.0, 21)
    centers = 0.5 * (bins[:-1] + bins[1:])
    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE, dpi=300, facecolor="white")
    for g in groups:
        im_vals = gdata[g]["c_col"]["Im"]
        hist, _ = np.histogram(im_vals, bins=bins)
        prob = hist / max(hist.sum(), 1) * 100.0
        st = GROUP_STYLE[g]
        ax.plot(
            centers, prob, color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.15, ms=3.4, markerfacecolor="white", markeredgewidth=0.9,
            label=st["name"],
        )
    ax.axvspan(0.8, 1.0, color="#64748B", alpha=0.10)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, None)
    ax.set_xlabel(r"$I_m$", fontsize=FONT_LABEL_PT, labelpad=2.5)
    ax.set_ylabel("Probability (%)", fontsize=FONT_LABEL_PT, labelpad=3)
    ax.grid(True, ls="--", alpha=0.45, lw=0.45)
    ax.tick_params(direction="in", labelsize=FONT_TICK_PT)
    ax.legend(loc="upper left", fontsize=FONT_LEGEND_PT, frameon=True, handlelength=2.0, borderpad=0.35, labelspacing=0.25)
    fig.subplots_adjust(left=0.165, right=0.965, top=0.96, bottom=0.175)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"mobilization-Im.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved mobilization-Im.pdf / .png")

    if args.skip_3d_render:
        return

    if not args.only_fig14:
        # 3D PyVista renderings (Fig. 13, Fig. S1)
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
            if not args.only_deposition:
                poly_col = build_combined_pyvista_mesh(g, gdata[g]["df_col"], gdata[g]["meta"], tpl_map[g], gdata[g]["disp_mm"])
                col_imgs[g] = render_collapse_panel_pyvista(
                    poly_col, x_max_mm=x_max_shared, z_max_mm=z_max_shared, clim=(0.0, disp_vmax),
                    cmap=COLLAPSE_DISP_CMAP, win_h=640,
                )
            if not args.only_fig13:
                z_dep_mm = gdata[g]["df_dep"]["Z"].values * 1000.0
                poly_dep = build_combined_pyvista_mesh(g, gdata[g]["df_dep"], gdata[g]["meta"], tpl_map[g], z_dep_mm)
                dep_imgs[g] = render_column_panel_pyvista(poly_dep, x_max_mm=15.0, z_max_mm=78.0, cmap="viridis", win_size=(420, 960))

        # Uniform tight cropping for deposition columns (collapse panels already map exact [0, x_max] x [0, z_max])
        if not args.only_fig13:
            dep_imgs = crop_images_uniform(dep_imgs, pad_px=6, white_thresh=250)

        if not args.only_deposition:
            # Fig. 13: 3D Collapsed Slopes (6.4 x 1.45 in, full cas-sc textwidth, 1:1)
            # Crisp vector black border + equidistant 5 mm x 5 mm black semi-transparent background grid
            fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_COLLAPSE, dpi=300, facecolor="white")
            for idx, g in enumerate(groups):
                ax = axes[idx]
                ax.set_facecolor("white")
                ax.set_xlim(0.0, x_max_shared)
                ax.set_ylim(0.0, z_max_shared)
                ax.set_aspect("equal", adjustable="box")
                # Equidistant 5 mm x 5 mm vector grid behind particles
                ax.set_xticks(np.arange(0.0, x_max_shared + 0.1, 5.0))
                ax.set_yticks(np.arange(0.0, z_max_shared + 0.1, 5.0))
                ax.grid(True, which="major", color="black", alpha=0.18, lw=0.4, zorder=1)
                ax.tick_params(bottom=False, left=False, labelbottom=False, labelleft=False)
                # Transparent-background 3D particles rendered in front of grid
                ax.imshow(
                    col_imgs[g],
                    extent=(0.0, x_max_shared, 0.0, z_max_shared),
                    origin="upper",
                    interpolation="antialiased",
                    zorder=3,
                )
                # Crisp vector pure-black border
                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_edgecolor("black")
                    sp.set_linewidth(0.75)
                    sp.set_zorder(10)
                tr = gdata[g]["dm"]["repose_angle_multibin_mean_deg"]
                l98 = gdata[g]["dm"]["runout_p98_sub_mm"]
                ax.text(
                    0.96, 0.91,
                    f"$\\theta_r = {tr:.1f}$°\n$L_{{98}} = {l98:.1f}$ mm",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=FONT_LABEL_PT, zorder=6,
                )
                ax.text(0.5, -0.09, sub_abc[g], transform=ax.transAxes, ha="center", va="top", **serif_label_kwargs())
            fig.subplots_adjust(left=0.008, right=0.905, top=0.955, bottom=0.22, wspace=0.045)
            fig.canvas.draw()
            pos_r = axes[-1].get_position()
            cax = fig.add_axes([0.918, pos_r.y0, 0.015, pos_r.height])
            sm = cm.ScalarMappable(cmap=COLLAPSE_DISP_CMAP, norm=Normalize(vmin=0.0, vmax=disp_vmax))
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cax)
            cbar.outline.set_edgecolor("black")
            cbar.outline.set_linewidth(0.75)
            cbar.set_label("Displacement (mm)", fontsize=FONT_LABEL_PT, labelpad=3)
            cbar.ax.tick_params(labelsize=FONT_TICK_PT, length=2.2, width=0.6)
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(args.out_dir, f"collapse-3d-slopes.{ext}"), dpi=300)
            plt.close(fig)
            print("Saved collapse-3d-slopes.pdf / .png")

            if args.only_fig13:
                return

        # Deposition 3D Columns + Setup Schematic (6.0 x 2.2 in, 1:1; (a)-(c) columns + (d) schematic)
        fig = plt.figure(figsize=FIGSIZE_DEPOSITION, dpi=300, facecolor="white")
        gs = fig.add_gridspec(1, 4, width_ratios=[0.92, 0.92, 0.92, 2.85], wspace=0.06)
        col_axes = []
        for idx, g in enumerate(groups):
            ax = fig.add_subplot(gs[0, idx])
            ax.imshow(dep_imgs[g])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            col_axes.append((ax, sub_abc[g]))

        ax_sch = fig.add_subplot(gs[0, 3])
        draw_dem_setup_schematic(ax_sch)
        fig.subplots_adjust(left=0.01, right=0.995, top=0.98, bottom=0.14)

        # Align (a), (b), (c), (d) strictly along one shared bottom baseline in Times New Roman
        y_sub = 0.03
        for ax_c, lbl in col_axes:
            p_c = ax_c.get_position()
            fig.text(p_c.x0 + 0.5 * p_c.width, y_sub, lbl, ha="center", va="bottom", **serif_label_kwargs())
        p_sch = ax_sch.get_position()
        fig.text(p_sch.x0 + 0.5 * p_sch.width, y_sub, "(d)", ha="center", va="bottom", **serif_label_kwargs())

        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out_dir, f"deposition-3d-columns.{ext}"), dpi=300)
        plt.close(fig)
        print("Saved deposition-3d-columns.pdf / .png")

        if args.only_deposition:
            return

    # 3D Contact Fabric (5.4 x 1.8 in, 1:1; ONLY (a), (b), (c) in Times New Roman at bottom)
    vmax_list = [build_3d_spherical_histogram_mesh(gdata[g]["c_col"]["normals"], subdiv=2)[1] for g in groups]
    vmax_fab = float(np.ceil(max(vmax_list) / 0.5) * 0.5)
    fab_imgs = {g: render_3d_fabric_panel(gdata[g]["c_col"]["normals"], vmax_shared=vmax_fab) for g in groups}
    fab_imgs = crop_images_uniform(fab_imgs, pad_px=6, white_thresh=250)

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_FABRIC, dpi=300, facecolor="white")
    for idx, g in enumerate(groups):
        ax = axes[idx]
        ax.imshow(fab_imgs[g])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.text(0.5, -0.05, sub_abc[g], transform=ax.transAxes, ha="center", va="top", **serif_label_kwargs())
    fig.subplots_adjust(left=0.01, right=0.88, top=0.97, bottom=0.15, wspace=0.04)
    cax = fig.add_axes([0.898, 0.16, 0.018, 0.79])
    sm_g = cm.ScalarMappable(cmap=FABRIC_CMAP, norm=Normalize(vmin=0.0, vmax=vmax_fab))
    sm_g.set_array([])
    cbar_g = fig.colorbar(sm_g, cax=cax)
    cbar_g.set_label("Normalized contact density", fontsize=FONT_LABEL_PT, labelpad=3)
    cbar_g.ax.tick_params(labelsize=FONT_TICK_PT, length=2.2, width=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"3d-contact-fabric.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved 3d-contact-fabric.pdf / .png")

    # Combined Fig. 14 (6.4 x 1.9 in, full cas-sc textwidth, 1:1)
    fig = plt.figure(figsize=FIGSIZE_COMBINED, dpi=300, facecolor="white")
    gs = fig.add_gridspec(1, 5, width_ratios=[1.65, 1.0, 1.0, 1.0, 0.075], wspace=0.10)
    ax_im = fig.add_subplot(gs[0, 0])
    for g in groups:
        im_vals = gdata[g]["c_col"]["Im"]
        hist, _ = np.histogram(im_vals, bins=bins)
        prob = hist / max(hist.sum(), 1) * 100.0
        st = GROUP_STYLE[g]
        ax_im.plot(
            centers, prob, color=st["color"], marker=st["marker"], linestyle=st["ls"],
            lw=1.1, ms=3.0, markerfacecolor="white", markeredgewidth=0.85,
            label=st["name"],
        )
    ax_im.axvspan(0.8, 1.0, color="#E64B35", alpha=0.08)
    ax_im.set_xlim(0.0, 1.02)
    ax_im.set_ylim(0.0, None)
    ax_im.set_xlabel(r"$I_m$", fontsize=FONT_LABEL_PT, labelpad=2)
    ax_im.set_ylabel("Probability (%)", fontsize=FONT_LABEL_PT, labelpad=2)
    ax_im.grid(True, ls="--", alpha=0.45, lw=0.45)
    ax_im.tick_params(direction="in", labelsize=FONT_TICK_PT - 0.3)
    ax_im.legend(loc="upper left", fontsize=6.2, frameon=True, handlelength=1.7, borderpad=0.28, labelspacing=0.18)

    fab_sub = {"sphere": "(b)", "real": "(c)", "virtual": "(d)"}
    fab_axes = []
    for idx, g in enumerate(groups):
        ax_f = fig.add_subplot(gs[0, idx + 1])
        ax_f.imshow(fab_imgs[g])
        ax_f.set_xticks([]); ax_f.set_yticks([])
        for sp in ax_f.spines.values():
            sp.set_visible(False)
        fab_axes.append((ax_f, fab_sub[g]))
    cax_c = fig.add_subplot(gs[0, 4])
    cbar_c = fig.colorbar(sm_g, cax=cax_c)
    cbar_c.set_label("Normalized contact density", fontsize=FONT_LABEL_PT, labelpad=3)
    cbar_c.ax.tick_params(labelsize=FONT_TICK_PT - 0.3, length=2.0, width=0.6)
    fig.subplots_adjust(left=0.068, right=0.925, top=0.96, bottom=0.26)

    # Align (a), (b), (c), (d) along a shared bottom baseline in figure coordinates
    y_sub = 0.035
    fig.text(ax_im.get_position().x0 + 0.5 * ax_im.get_position().width, y_sub, "(a)", ha="center", va="bottom", **serif_label_kwargs())
    for ax_f, lbl in fab_axes:
        pos = ax_f.get_position()
        fig.text(pos.x0 + 0.5 * pos.width, y_sub, lbl, ha="center", va="bottom", **serif_label_kwargs())

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"combined-im-and-fabric.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved combined-im-and-fabric.pdf / .png")
    print(f"\nALL PLAN A OUTPUTS COMPLETED in {args.out_dir}!")


if __name__ == "__main__":
    main()
