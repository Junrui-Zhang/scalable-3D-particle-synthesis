"""Audited DEM Granular Column Collapse Post-Processing & Metrics Engine (v2).

Addresses all methodological & statistical items from the e4fd723 audit report:
  1. Dual-definition core porosity in [0.15 H0, 0.80 H0]:
       - Nominal source-mesh volume porosity (mass/bulk-density basis)
       - Sub-sphere union porosity (whole-clump union & exact z-clipped 2D-grid union)
  2. True rotated sub-sphere top-surface repose angle theta_r:
       - Computes exact per-particle highest sub-sphere surface Z_top under DEM quaternion
       - Evaluates across 7 bin widths [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0] mm
       - Primary metric: multi-bin mean +/- std (eliminates single bin-width sensitivity)
       - Also records legacy equivalent-radius 3.5 mm fit for full traceability
  3. Exact elastic-normal friction mobilization I_m = ft_mag / (mu * fn_e):
       - Reads exact per-contact wildcards (fn_e_out, fn_d_out, ft_mag_out, is_sliding_out, overlap_out)
         exported directly from the CUDA contact kernel (zero damping-cutoff >1 artifact!)
       - Reports exact elastic I_m mean, P(I_m >= 0.8), exact sliding fraction P_sliding,
         and max normalized contact overlap ratio delta_max / min(D_eq_A, D_eq_B)
  4. Independent CSV translational + rotational kinetic energy & velocity verification
  5. 3D & 2D X-Z contact fabric tensors, scalar anisotropies a_c, and principal eigenvector
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BIN_WIDTHS_MM = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]


def get_rotmats(df: pd.DataFrame) -> np.ndarray:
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


def load_clump_template_arrays(group: str, real_npz: str, virtual_npz: str):
    if group == "sphere":
        return None
    npz_path = real_npz if group == "real" else virtual_npz
    data = np.load(npz_path)
    return {
        "centers": data["centers"],
        "radii": data["radii"],
        "offsets": data["offsets"],
        "vol_coverage": data["vol_coverage"],
    }


def compute_true_subsphere_extents(df_state, meta, group, tpl_data):
    """Compute exact rotated per-particle top Z and max X from true sub-sphere surfaces (in meters)."""
    pos = df_state[["X", "Y", "Z"]].values.astype(np.float64)
    d_eqs = meta["d_eqs"].astype(np.float64)
    if group == "sphere" or tpl_data is None:
        r = 0.5 * d_eqs
        return pos[:, 2] + r, pos[:, 0] + r

    R = get_rotmats(df_state)
    tpl_ids = meta["template_ids"].astype(np.int64)
    centers_all = tpl_data["centers"]
    radii_all = tpl_data["radii"]
    offsets = tpl_data["offsets"]

    z_top = np.empty(len(pos), dtype=np.float64)
    x_max = np.empty(len(pos), dtype=np.float64)
    for i in range(len(pos)):
        t_id = int(tpl_ids[i])
        s0, s1 = int(offsets[t_id]), int(offsets[t_id + 1])
        d_i = d_eqs[i]
        c_w = (centers_all[s0:s1] * d_i) @ R[i].T + pos[i]
        r_i = radii_all[s0:s1] * d_i
        z_top[i] = float(np.max(c_w[:, 2] + r_i))
        x_max[i] = float(np.max(c_w[:, 0] + r_i))
    return z_top, x_max


def compute_clipped_subsphere_union_porosity(
    df_dep, meta, group, tpl_data, z_lo: float, z_hi: float, box_x: float = 0.015, box_y: float = 0.015, grid_n: int = 128
):
    """Compute exact sub-sphere union volume clipped to [z_lo, z_hi] via per-particle 2D-grid z-interval merging.

    Matches the audit report Section 3.1 methodology (128x128 per-particle grid accuracy < 9e-5 in porosity).
    """
    pos = df_dep[["X", "Y", "Z"]].values.astype(np.float64)
    d_eqs = meta["d_eqs"].astype(np.float64)
    vol_core = box_x * box_y * (z_hi - z_lo)

    if group == "sphere" or tpl_data is None:
        # Exact analytical spherical cap clipping to [z_lo, z_hi]
        v_clipped = 0.0
        for i in range(len(pos)):
            r = 0.5 * d_eqs[i]
            zc = pos[i, 2]
            a = max(-r, z_lo - zc)
            b = min(r, z_hi - zc)
            if b > a:
                # Integral of pi * (r^2 - u^2) du from a to b
                v_clipped += np.pi * (r * r * (b - a) - (b**3 - a**3) / 3.0)
        return 1.0 - v_clipped / vol_core, v_clipped

    R = get_rotmats(df_dep)
    tpl_ids = meta["template_ids"].astype(np.int64)
    centers_all = tpl_data["centers"]
    radii_all = tpl_data["radii"]
    offsets = tpl_data["offsets"]

    v_clipped_total = 0.0
    for i in range(len(pos)):
        t_id = int(tpl_ids[i])
        s0, s1 = int(offsets[t_id]), int(offsets[t_id + 1])
        d_i = d_eqs[i]
        c_w = (centers_all[s0:s1] * d_i) @ R[i].T + pos[i]
        r_i = radii_all[s0:s1] * d_i

        # Quick z-slab rejection
        if np.max(c_w[:, 2] + r_i) <= z_lo or np.min(c_w[:, 2] - r_i) >= z_hi:
            continue

        # Bounding box in X-Y clipped to container [0, box_x] x [0, box_y]
        x0 = max(0.0, float(np.min(c_w[:, 0] - r_i)))
        x1 = min(box_x, float(np.max(c_w[:, 0] + r_i)))
        y0 = max(0.0, float(np.min(c_w[:, 1] - r_i)))
        y1 = min(box_y, float(np.max(c_w[:, 1] + r_i)))
        if x1 <= x0 or y1 <= y0:
            continue

        dx = (x1 - x0) / grid_n
        dy = (y1 - y0) / grid_n
        gx = x0 + (np.arange(grid_n) + 0.5) * dx
        gy = y0 + (np.arange(grid_n) + 0.5) * dy
        XX, YY = np.meshgrid(gx, gy, indexing="ij")
        px = XX.ravel()  # (G,)
        py = YY.ravel()  # (G,)

        # Vectorized z-interval computation across sub-spheres for each (x, y) ray
        dx2 = (px[:, None] - c_w[None, :, 0]) ** 2
        dy2 = (py[:, None] - c_w[None, :, 1]) ** 2
        rem = r_i[None, :] ** 2 - dx2 - dy2
        hit = rem > 0.0
        if not np.any(hit):
            continue

        dz = np.sqrt(np.maximum(rem, 0.0))
        lo = np.where(hit, np.maximum(c_w[None, :, 2] - dz, z_lo), np.inf)
        hi = np.where(hit, np.minimum(c_w[None, :, 2] + dz, z_hi), -np.inf)
        valid = hi > lo
        if not np.any(valid):
            continue

        # Merge intervals along z for rays with at least one valid interval
        ray_has = np.any(valid, axis=1)
        lo_v = np.where(valid[ray_has], lo[ray_has], np.inf)
        hi_v = np.where(valid[ray_has], hi[ray_has], -np.inf)

        # Sort intervals by start lo_v along axis=1
        order = np.argsort(lo_v, axis=1)
        rows = np.arange(lo_v.shape[0])[:, None]
        lo_s = lo_v[rows, order]
        hi_s = hi_v[rows, order]

        # Vectorized union length of sorted intervals per ray
        # Running max of hi up to previous interval
        prev_hi = np.maximum.accumulate(hi_s, axis=1)
        # Shift prev_hi right by 1; first interval starts at lo_s[:, 0]
        eff_lo = np.empty_like(lo_s)
        eff_lo[:, 0] = lo_s[:, 0]
        eff_lo[:, 1:] = np.maximum(lo_s[:, 1:], prev_hi[:, :-1])
        contrib = np.where(np.isfinite(lo_s) & (hi_s > eff_lo), hi_s - eff_lo, 0.0)
        v_clipped_total += float(np.sum(contrib)) * dx * dy

    return 1.0 - v_clipped_total / vol_core, v_clipped_total


def compute_repose_angle_single(x_m, z_top_m, bin_w=3.5):
    """Fit stable repose angle theta_r from the upper free surface profile z_top(x) of the collapsed pile."""
    x_mm = x_m * 1000.0
    z_mm = z_top_m * 1000.0

    x_max = float(np.percentile(x_mm, 99.0))
    edges = np.arange(0.0, x_max + bin_w, bin_w)
    bx, bz = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x_mm >= lo) & (x_mm < hi)
        if np.sum(m) >= 3:
            bx.append(0.5 * (lo + hi))
            bz.append(float(np.percentile(z_mm[m], 95)))
    bx = np.asarray(bx)
    bz = np.asarray(bz)

    if len(bx) < 4:
        return np.nan, bx, bz, (np.nan, np.nan), (0.0, 0.0)

    h_crest = float(np.max(bz))
    i_crest = int(np.argmax(bz))
    mask_slope = (np.arange(len(bx)) >= i_crest) & (bz <= 0.88 * h_crest) & (bz >= max(3.0, 0.12 * h_crest))
    if np.sum(mask_slope) < 3:
        mask_slope = (np.arange(len(bx)) >= i_crest) & (bz >= 2.5)

    sx, sz = bx[mask_slope], bz[mask_slope]
    slope, intercept = np.polyfit(sx, sz, 1)
    theta_deg = float(np.degrees(np.arctan(abs(slope))))
    return theta_deg, bx, bz, (float(slope), float(intercept)), (float(sx.min()), float(sx.max()))


def compute_repose_angle(x, z, r_eq, bin_w=3.5):
    """Backward-compatible wrapper using z + r_eq."""
    return compute_repose_angle_single(x, z + r_eq, bin_w=bin_w)


def compute_repose_angle_multibin(x_m, z_top_m, bin_widths=BIN_WIDTHS_MM):
    """Evaluate repose angle across multiple bin widths to eliminate single-bin bias."""
    by_bin = {}
    vals = []
    fit_3p5 = None
    for bw in bin_widths:
        th, bx, bz, fit_p, span = compute_repose_angle_single(x_m, z_top_m, bin_w=bw)
        by_bin[f"{bw:.1f}"] = th
        if np.isfinite(th):
            vals.append(th)
        if abs(bw - 3.5) < 1e-6:
            fit_3p5 = (th, bx, bz, fit_p, span)
    return {
        "mean_deg": float(np.mean(vals)) if vals else np.nan,
        "std_deg": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
        "min_deg": float(np.min(vals)) if vals else np.nan,
        "max_deg": float(np.max(vals)) if vals else np.nan,
        "by_bin_mm": by_bin,
        "fit_3p5": fit_3p5,
    }


def compute_csv_kinetic_energy_and_speed(df_state: pd.DataFrame, meta, group: str, tpl_data) -> dict:
    """Independently compute exact translational + rotational kinetic energy and exact unified-frame
    max sub-sphere speed v + R(w_local x r_local) directly from exported CSV columns.

    Note: DEME exports w_x, w_y, w_z in the clump principal (local) frame, matching DEME's
    clump_kinetic_energy inspector: KE_rot = 0.5 * sum(I_i * w_local_i^2).
    """
    masses = meta["masses"].astype(np.float64) if "masses" in meta else (2600.0 * meta["volumes"].astype(np.float64))
    absv = df_state["absv"].values.astype(np.float64)
    ke_trans = float(0.5 * np.sum(masses * absv * absv))

    ke_rot = np.nan
    has_vel = all(c in df_state.columns for c in ("v_x", "v_y", "v_z"))
    has_ang = all(c in df_state.columns for c in ("w_x", "w_y", "w_z"))
    if has_ang and "moi" in meta:
        w_loc = df_state[["w_x", "w_y", "w_z"]].values.astype(np.float64)
        moi = meta["moi"].astype(np.float64)  # principal inertia in body frame (N, 3)
        # DEME exports angular velocity in local principal frame -> no R^T rotation!
        ke_rot = float(0.5 * np.sum(moi * w_loc * w_loc))

    ke_total = ke_trans + (ke_rot if np.isfinite(ke_rot) else 0.0)

    # Exact unified-frame rigid-body sub-sphere velocity: v_sub = v_cm + R @ (w_local x r_local)
    max_sub_v_mmps = float(np.max(absv) * 1000.0)
    n_sub_ge_15 = int(np.sum(absv >= 0.015))
    vmax_clump_id = int(np.argmax(absv))
    vmax_sub_id = 0

    if group != "sphere" and tpl_data is not None and has_vel and has_ang:
        v_cm = df_state[["v_x", "v_y", "v_z"]].values.astype(np.float64)
        w_loc = df_state[["w_x", "w_y", "w_z"]].values.astype(np.float64)
        R = get_rotmats(df_state)
        d_eqs = meta["d_eqs"].astype(np.float64)
        tpl_ids = meta["template_ids"].astype(np.int64)
        centers_all = tpl_data["centers"]
        offsets = tpl_data["offsets"]

        max_v = -1.0
        n_over = 0
        best_c, best_s = -1, -1
        for i in range(len(df_state)):
            t_id = int(tpl_ids[i])
            s0, s1 = int(offsets[t_id]), int(offsets[t_id + 1])
            r_loc = centers_all[s0:s1] * d_eqs[i]  # (ns, 3)
            # Local rotational velocity: w_loc x r_loc, then rotate to global via R[i]
            v_rot_loc = np.cross(w_loc[i], r_loc)  # (ns, 3)
            v_sub = v_cm[i] + v_rot_loc @ R[i].T   # (ns, 3)
            spd = np.linalg.norm(v_sub, axis=1)
            n_over += int(np.sum(spd >= 0.015))
            loc_max_idx = int(np.argmax(spd))
            if spd[loc_max_idx] > max_v:
                max_v = float(spd[loc_max_idx])
                best_c = i
                best_s = loc_max_idx
        max_sub_v_mmps = max_v * 1000.0
        n_sub_ge_15 = n_over
        vmax_clump_id = best_c
        vmax_sub_id = best_s

    return {
        "max_centroid_v_mmps": float(np.max(absv) * 1000.0),
        "p99_centroid_v_mmps": float(np.percentile(absv, 99) * 1000.0),
        "median_centroid_v_mmps": float(np.median(absv) * 1000.0),
        "n_centroids_ge_15mmps": int(np.sum(absv >= 0.015)),
        "max_subsphere_v_true_mmps": max_sub_v_mmps,
        "n_subspheres_ge_15mmps": n_sub_ge_15,
        "vmax_clump_id": vmax_clump_id,
        "vmax_subsphere_id": vmax_sub_id,
        "ke_trans_J": ke_trans,
        "ke_rot_J": ke_rot,
        "ke_total_csv_J": ke_total,
    }


def compute_contact_metrics(contact_csv, n_particles, d_eqs=None, mu=0.5):
    """Extract exact elastic-normal I_m, sliding fraction, overlap ratio, and 3D/2D contact fabric."""
    df = pd.read_csv(contact_csv)
    cols = list(df.columns)

    def _find_col(candidates):
        for c in candidates:
            if c in df.columns:
                return c
        low = {col.lower(): col for col in df.columns}
        for c in candidates:
            if c.lower() in low:
                return low[c.lower()]
        return None

    col_a = _find_col(["A", "OwnerA", "AOwner", "ownerA"])
    col_b = _find_col(["B", "OwnerB", "BOwner", "ownerB"])
    col_fx = _find_col(["f_a_x", "fx", "Fx", "ForceX", "force_x"])
    col_fy = _find_col(["f_a_y", "fy", "Fy", "ForceY", "force_y"])
    col_fz = _find_col(["f_a_z", "fz", "Fz", "ForceZ", "force_z"])
    col_nx = _find_col(["n_x", "nx", "Nx", "NormalX", "normal_x"])
    col_ny = _find_col(["n_y", "ny", "Ny", "NormalY", "normal_y"])
    col_nz = _find_col(["n_z", "nz", "Nz", "NormalZ", "normal_z"])

    a = df[col_a].values.astype(np.int64)
    b = df[col_b].values.astype(np.int64)
    is_pp = (a >= 0) & (a < n_particles) & (b >= 0) & (b < n_particles) & (a != b)
    df_pp = df[is_pp].copy()

    F = df_pp[[col_fx, col_fy, col_fz]].values.astype(np.float64)
    N = df_pp[[col_nx, col_ny, col_nz]].values.astype(np.float64)
    n_norm = np.linalg.norm(N, axis=1, keepdims=True)
    valid_n = (n_norm[:, 0] > 1e-12)

    has_wildcards = all(c in df_pp.columns for c in ("fn_e_out", "fn_d_out", "ft_mag_out", "is_sliding_out", "overlap_out"))

    F = F[valid_n]
    N = N[valid_n] / n_norm[valid_n]
    a_pp = a[is_pp][valid_n]
    b_pp = b[is_pp][valid_n]

    # Legacy total-force projection (for comparison/diagnostics)
    fn_tot_signed = np.sum(F * N, axis=1)
    fn_tot = np.abs(fn_tot_signed)
    Ft_tot = F - fn_tot_signed[:, None] * N
    ft_tot = np.linalg.norm(Ft_tot, axis=1)

    if has_wildcards:
        fn_e = df_pp["fn_e_out"].values.astype(np.float64)[valid_n]
        fn_d = df_pp["fn_d_out"].values.astype(np.float64)[valid_n]
        ft_e = df_pp["ft_mag_out"].values.astype(np.float64)[valid_n]
        sliding = df_pp["is_sliding_out"].values.astype(np.float64)[valid_n]
        overlap = df_pp["overlap_out"].values.astype(np.float64)[valid_n]
        f_pos = fn_e > 1e-9
        fn_e = fn_e[f_pos]
        fn_d = fn_d[f_pos]
        ft_e = ft_e[f_pos]
        sliding = sliding[f_pos]
        overlap = overlap[f_pos]
        fn_tot = fn_tot[f_pos]
        ft_tot = ft_tot[f_pos]
        N = N[f_pos]
        a_pp = a_pp[f_pos]
        b_pp = b_pp[f_pos]

        Im_raw_elastic = ft_e / (mu * fn_e)
        frac_elastic_gt1 = float(np.mean(Im_raw_elastic > 1.0 + 1e-4))
        Im = np.clip(Im_raw_elastic, 0.0, 1.0)
        p_sliding = float(np.mean(sliding > 0.5))

        # Legacy raw >1 rate for audit transparency
        tot_valid = fn_tot > 1e-9
        frac_legacy_gt1 = float(np.mean((ft_tot[tot_valid] / (mu * fn_tot[tot_valid])) > 1.0)) if np.any(tot_valid) else 0.0

        # Normalized contact overlap delta / min(D_eq_A, D_eq_B)
        if d_eqs is not None and len(overlap) > 0:
            d_min_pair = np.minimum(d_eqs[a_pp], d_eqs[b_pp])
            ov_ratio = overlap / d_min_pair
            max_ov_ratio = float(np.max(ov_ratio))
            p99_ov_ratio = float(np.percentile(ov_ratio, 99))
            mean_ov_ratio = float(np.mean(ov_ratio))
        else:
            max_ov_ratio = p99_ov_ratio = mean_ov_ratio = np.nan
        fn_mean_mN = float(np.mean(fn_e) * 1e3)
    else:
        f_pos = fn_tot > 1e-9
        fn_tot = fn_tot[f_pos]
        ft_tot = ft_tot[f_pos]
        N = N[f_pos]
        a_pp = a_pp[f_pos]
        b_pp = b_pp[f_pos]
        Im_raw = ft_tot / (mu * fn_tot)
        frac_legacy_gt1 = float(np.mean(Im_raw > 1.0))
        frac_elastic_gt1 = np.nan
        Im = np.clip(Im_raw, 0.0, 1.0)
        p_sliding = np.nan
        max_ov_ratio = p99_ov_ratio = mean_ov_ratio = np.nan
        fn_mean_mN = float(np.mean(fn_tot) * 1e3)

    p_im_high = float(np.mean(Im >= 0.8))
    p_im_mid = float(np.mean(Im >= 0.5))

    # Coordination number (unique clump-clump contacting pairs)
    pairs = np.sort(np.column_stack([a_pp, b_pp]), axis=1)
    unique_pairs = np.unique(pairs, axis=0)
    coord_num = 2.0 * len(unique_pairs) / n_particles

    # 3D Contact Fabric Tensor & Scalar Anisotropy a_c (Rothenburg & Bathurst / Oda)
    phi = (N.T @ N) / max(len(N), 1)
    dev = (15.0 / 2.0) * (phi - (1.0 / 3.0) * np.eye(3))
    a_c = float(np.sqrt(1.5 * np.sum(dev * dev)))
    eigvals, eigvecs = np.linalg.eigh(phi)
    e1 = eigvecs[:, np.argmax(eigvals)]
    if e1[2] < 0:
        e1 = -e1

    # 2D X-Z plane fabric anisotropy (collapse plane)
    nxz = N[:, [0, 2]]
    nxz_len = np.linalg.norm(nxz, axis=1, keepdims=True)
    m_xz = nxz_len[:, 0] > 1e-6
    u_xz = nxz[m_xz] / nxz_len[m_xz]
    phi_2d = (u_xz.T @ u_xz) / max(len(u_xz), 1)
    dev_2d = 4.0 * (phi_2d - 0.5 * np.eye(2))
    a_c_2d = float(np.sqrt(0.5 * np.sum(dev_2d * dev_2d)))

    return {
        "has_elastic_wildcards": has_wildcards,
        "n_subsphere_contacts": int(len(Im)),
        "n_clump_pairs": int(len(unique_pairs)),
        "coordination_number": float(coord_num),
        "fn_mean_mN": fn_mean_mN,
        "Im": Im,
        "Im_mean": float(np.mean(Im)),
        "P_Im_ge_0.8": p_im_high,
        "P_Im_ge_0.5": p_im_mid,
        "P_sliding": p_sliding,
        "frac_elastic_gt1": frac_elastic_gt1,
        "frac_legacy_total_gt1": frac_legacy_gt1,
        "max_overlap_ratio": max_ov_ratio,
        "p99_overlap_ratio": p99_ov_ratio,
        "mean_overlap_ratio": mean_ov_ratio,
        "normals": N,
        "fabric_tensor": phi,
        "principal_dir": e1.tolist(),
        "a_c_3d": a_c,
        "a_c_2d_xz": a_c_2d,
    }


def analyze_result_dir(
    result_dir: str,
    mu: float = 0.5,
    real_npz: str = "DEM-validation/clumps/real_100/clumps_real.npz",
    virtual_npz: str = "DEM-validation/clumps/virtual_1000/clumps_virtual.npz",
    make_dashboard: bool = True,
) -> dict:
    with open(os.path.join(result_dir, "run_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    meta = np.load(os.path.join(result_dir, "particle_meta.npz"))
    group = summary["group"]
    d_eqs = meta["d_eqs"].astype(np.float64)
    volumes = meta["volumes"].astype(np.float64)
    vol_covs = meta["vol_coverages"].astype(np.float64) if "vol_coverages" in meta else np.ones_like(volumes)
    n_particles = len(d_eqs)

    tpl_data = load_clump_template_arrays(group, real_npz, virtual_npz)

    df_dep = pd.read_csv(os.path.join(result_dir, "deposited_clumps.csv"))
    df_col = pd.read_csv(os.path.join(result_dir, "collapsed_clumps.csv"))

    pos_dep = df_dep[["X", "Y", "Z"]].values
    pos_col = df_col[["X", "Y", "Z"]].values
    disp = np.linalg.norm(pos_col - pos_dep, axis=1) * 1000.0  # mm

    # Independent CSV KE & exact unified-frame sub-sphere velocity audit
    ke_dep = compute_csv_kinetic_energy_and_speed(df_dep, meta, group, tpl_data)
    ke_col = compute_csv_kinetic_energy_and_speed(df_col, meta, group, tpl_data)

    # Independently verify all 3 consecutive quiet checkpoint snapshots if saved
    conv_checks_audit = {}
    for phase_tag in ("dep", "col"):
        phase_list = []
        for k in (1, 2, 3):
            fp = os.path.join(result_dir, f"{phase_tag}_conv_check_{k}.csv")
            if os.path.exists(fp):
                df_k = pd.read_csv(fp)
                chk = compute_csv_kinetic_energy_and_speed(df_k, meta, group, tpl_data)
                phase_list.append({
                    "check_idx": k,
                    "max_subsphere_v_true_mmps": chk["max_subsphere_v_true_mmps"],
                    "n_subspheres_ge_15mmps": chk["n_subspheres_ge_15mmps"],
                    "vmax_clump_id": chk["vmax_clump_id"],
                    "vmax_subsphere_id": chk["vmax_subsphere_id"],
                    "ke_total_csv_J": chk["ke_total_csv_J"],
                    "passes_v_and_ke": bool(chk["max_subsphere_v_true_mmps"] < 15.0 and chk["ke_total_csv_J"] < 5e-7),
                })
        conv_checks_audit[phase_tag] = phase_list

    # Dual-definition Core Porosity in [0.15 H0, 0.80 H0]
    h0 = summary["H0_p98_mm"] / 1000.0
    z_lo, z_hi = 0.15 * h0, 0.80 * h0
    vol_core = 0.015 * 0.015 * (z_hi - z_lo)
    in_core = (pos_dep[:, 2] >= z_lo) & (pos_dep[:, 2] <= z_hi)
    n0_core_nominal = 1.0 - float(volumes[in_core].sum()) / vol_core
    n0_core_union_whole = 1.0 - float((volumes[in_core] * vol_covs[in_core]).sum()) / vol_core
    n0_core_union_clipped, _ = compute_clipped_subsphere_union_porosity(
        df_dep, meta, group, tpl_data, z_lo, z_hi, grid_n=128
    )

    # True rotated sub-sphere top surface & runout extents
    z_top_col, x_max_col = compute_true_subsphere_extents(df_col, meta, group, tpl_data)
    mb_sub = compute_repose_angle_multibin(pos_col[:, 0], z_top_col)
    mb_eq = compute_repose_angle_multibin(pos_col[:, 0], pos_col[:, 2] + 0.5 * d_eqs)

    runout_p98_sub = float(np.percentile(x_max_col * 1000.0, 98))
    runout_max_sub = float(np.max(x_max_col * 1000.0))
    h_final_sub = float(np.percentile(z_top_col * 1000.0, 99))

    runout_p98_eq = float(np.percentile((pos_col[:, 0] + 0.5 * d_eqs) * 1000.0, 98))
    runout_max_eq = float(np.max((pos_col[:, 0] + 0.5 * d_eqs) * 1000.0))
    h_final_eq = float(np.percentile((pos_col[:, 2] + 0.5 * d_eqs) * 1000.0, 99))

    # Contact mechanics (collapsed & deposited overlap check)
    c_col = compute_contact_metrics(os.path.join(result_dir, "collapsed_contacts.csv"), n_particles, d_eqs=d_eqs, mu=mu)
    c_dep = compute_contact_metrics(os.path.join(result_dir, "deposited_contacts.csv"), n_particles, d_eqs=d_eqs, mu=mu)

    metrics = {
        "group": group,
        "seed": summary.get("seed", 42),
        "avg_spheres_per_clump": summary["avg_spheres_per_clump"],
        "mean_template_vol_coverage": float(vol_covs.mean()),
        "deposit_converged": summary.get("deposit_converged", False),
        "collapse_converged": summary.get("collapse_converged", False),
        "t_deposit_used": summary["t_deposit_used"],
        "t_collapse_used": summary["t_collapse_used"],
        "deposit_final_vmax_mmps": summary.get("deposit_final_vmax_mps", np.nan) * 1000.0,
        "collapse_final_vmax_mmps": summary.get("collapse_final_vmax_mps", np.nan) * 1000.0,
        "collapse_final_ke_J": summary.get("collapse_final_ke_J", np.nan),
        "csv_dep_ke": ke_dep,
        "csv_col_ke": ke_col,
        "conv_checks_audit": conv_checks_audit,
        "H0_mm": summary["H0_p98_mm"],
        "porosity_n0_core_nominal": n0_core_nominal,
        "porosity_n0_core_union_whole": n0_core_union_whole,
        "porosity_n0_core_union_clipped": n0_core_union_clipped,
        "H_final_sub_mm": h_final_sub,
        "H_final_eq_mm": h_final_eq,
        "runout_p98_sub_mm": runout_p98_sub,
        "runout_max_sub_mm": runout_max_sub,
        "runout_p98_eq_mm": runout_p98_eq,
        "runout_max_eq_mm": runout_max_eq,
        "repose_angle_multibin_mean_deg": mb_sub["mean_deg"],
        "repose_angle_multibin_std_deg": mb_sub["std_deg"],
        "repose_angle_multibin_min_deg": mb_sub["min_deg"],
        "repose_angle_multibin_max_deg": mb_sub["max_deg"],
        "repose_angle_by_bin_sub_deg": mb_sub["by_bin_mm"],
        "repose_angle_3p5_sub_deg": mb_sub["by_bin_mm"]["3.5"],
        "repose_angle_multibin_eq_mean_deg": mb_eq["mean_deg"],
        "repose_angle_3p5_eq_deg": mb_eq["by_bin_mm"]["3.5"],
        "disp_mean_mm": float(np.mean(disp)),
        "disp_max_mm": float(np.max(disp)),
        "has_elastic_wildcards": c_col["has_elastic_wildcards"],
        "n_subsphere_contacts": c_col["n_subsphere_contacts"],
        "n_clump_pairs": c_col["n_clump_pairs"],
        "coordination_number": c_col["coordination_number"],
        "Im_mean": c_col["Im_mean"],
        "P_Im_ge_0.8": c_col["P_Im_ge_0.8"],
        "P_Im_ge_0.5": c_col["P_Im_ge_0.5"],
        "P_sliding": c_col["P_sliding"],
        "frac_elastic_gt1": c_col["frac_elastic_gt1"],
        "frac_legacy_total_gt1": c_col["frac_legacy_total_gt1"],
        "max_overlap_ratio_dep": c_dep["max_overlap_ratio"],
        "max_overlap_ratio_col": c_col["max_overlap_ratio"],
        "p99_overlap_ratio_col": c_col["p99_overlap_ratio"],
        "mean_overlap_ratio_col": c_col["mean_overlap_ratio"],
        "a_c_3d": c_col["a_c_3d"],
        "a_c_2d_xz": c_col["a_c_2d_xz"],
        "principal_dir_3d": c_col["principal_dir"],
    }
    with open(os.path.join(result_dir, "dem_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\n=== AUDITED DEM METRICS ({group}, seed={metrics['seed']}) ===")
    print(f"  Convergence: dep={metrics['deposit_converged']} ({metrics['t_deposit_used']:.3f}s), "
          f"col={metrics['collapse_converged']} ({metrics['t_collapse_used']:.3f}s), "
          f"vmax_col={metrics['collapse_final_vmax_mmps']:.2f} mm/s, KE_col={metrics['collapse_final_ke_J']:.2e} J")
    print(f"  H0={metrics['H0_mm']:.2f} mm | n0_nom={n0_core_nominal:.4f}, n0_union_clip={n0_core_union_clipped:.4f}")
    print(f"  H_inf={h_final_sub:.2f} mm | L98={runout_p98_sub:.2f} mm (Lmax={runout_max_sub:.2f} mm) | "
          f"theta_r(multi-bin sub)={mb_sub['mean_deg']:.2f} +/- {mb_sub['std_deg']:.2f} deg (3.5mm: {mb_sub['by_bin_mm']['3.5']:.2f})")
    print(f"  Z={c_col['coordination_number']:.3f} | Im_elastic={c_col['Im_mean']:.4f}, P(Im>=0.8)={c_col['P_Im_ge_0.8']*100:.2f}%, "
          f"P_sliding={c_col['P_sliding']*100:.2f}%, raw_elastic>1={c_col['frac_elastic_gt1']*100:.3f}%")
    print(f"  Overlap ratio (col): max={c_col['max_overlap_ratio']*100:.3f}%, p99={c_col['p99_overlap_ratio']*100:.3f}% | "
          f"a_c_3D={c_col['a_c_3d']:.3f}, a_c_2D={c_col['a_c_2d_xz']:.3f}")

    if make_dashboard:
        th35, bx, bz, (slope, intercept), (sx0, sx1) = mb_sub["fit_3p5"]
        fig = plt.figure(figsize=(14.5, 9.2), dpi=180, facecolor="white")

        ax1 = fig.add_subplot(2, 2, 1)
        ax1.scatter(pos_dep[:, 0] * 1000, pos_dep[:, 2] * 1000, s=(d_eqs * 1000) ** 2 * 5.0,
                    c=pos_dep[:, 2] * 1000, cmap="viridis", alpha=0.85, edgecolors="k", linewidths=0.2)
        ax1.axvline(0, color="k", lw=2); ax1.axvline(15, color="r", lw=2, ls="--", label="Removable gate (X=15 mm)")
        ax1.axhline(0, color="k", lw=2)
        ax1.set_xlim(-3, 25); ax1.set_ylim(-2, max(85, summary["H0_max_mm"] + 8))
        ax1.set_aspect("equal")
        ax1.set_xlabel("X (mm)", fontweight="bold"); ax1.set_ylabel("Z (mm)", fontweight="bold")
        ax1.set_title(f"1. Deposited ({group}, H0={summary['H0_p98_mm']:.1f} mm, n0_clip={n0_core_union_clipped:.3f})", fontweight="bold")
        ax1.grid(True, ls="--", alpha=0.4); ax1.legend(fontsize=8)

        ax2 = fig.add_subplot(2, 2, 2)
        sc2 = ax2.scatter(pos_col[:, 0] * 1000, pos_col[:, 2] * 1000, s=(d_eqs * 1000) ** 2 * 3.8,
                          c=disp, cmap="turbo", alpha=0.90, edgecolors="k", linewidths=0.15)
        plt.colorbar(sc2, ax=ax2, label="Displacement |Δx| (mm)", fraction=0.035, pad=0.02)
        ax2.plot(bx, bz, "k-o", ms=3, lw=1.2, alpha=0.7, label="True sub-sphere top (3.5 mm bins)")
        if np.isfinite(slope):
            xf = np.linspace(sx0, sx1, 50)
            ax2.plot(xf, slope * xf + intercept, "r--", lw=2.2,
                     label=f"Multi-bin θ_r = {mb_sub['mean_deg']:.2f}±{mb_sub['std_deg']:.2f}°")
        ax2.axvline(0, color="k", lw=2); ax2.axhline(0, color="k", lw=2)
        ax2.set_xlim(-3, max(100, runout_p98_sub + 15)); ax2.set_ylim(-2, max(55, h_final_sub + 10))
        ax2.set_aspect("equal")
        ax2.set_xlabel("X (mm)", fontweight="bold"); ax2.set_ylabel("Z (mm)", fontweight="bold")
        ax2.set_title(f"2. Collapsed ({group}, θ_r={mb_sub['mean_deg']:.2f}°, L98={runout_p98_sub:.1f} mm)", fontweight="bold")
        ax2.grid(True, ls="--", alpha=0.4); ax2.legend(fontsize=8, loc="upper right")

        ax3 = fig.add_subplot(2, 2, 3)
        bins = np.linspace(0.0, 1.0, 21)
        hist, edges = np.histogram(c_col["Im"], bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        ax3.plot(centers, hist / max(hist.sum(), 1) * 100.0, "-o", color="#2B5B84", lw=2, ms=4,
                 label=f"Elastic I_m (P>=0.8: {c_col['P_Im_ge_0.8']*100:.1f}%, sliding: {c_col['P_sliding']*100:.1f}%)")
        ax3.axvspan(0.8, 1.0, color="#E64B35", alpha=0.15, label="High mobilization [0.8, 1.0]")
        ax3.set_xlabel("Exact Elastic Mobilization $I_m = f_t^e / (\\mu f_n^e)$", fontweight="bold")
        ax3.set_ylabel("Probability (%)", fontweight="bold")
        ax3.set_title(f"3. Elastic Mobilization (N_cnt={c_col['n_subsphere_contacts']}, Z={c_col['coordination_number']:.2f})", fontweight="bold")
        ax3.grid(True, ls="--", alpha=0.4); ax3.legend(fontsize=8)

        ax4 = fig.add_subplot(2, 2, 4, projection="polar")
        N = c_col["normals"]
        ang = np.arctan2(N[:, 2], N[:, 0])
        ang_sym = np.concatenate([ang, ang + np.pi]) % (2.0 * np.pi)
        rose_edges = np.linspace(0, 2.0 * np.pi, 37)
        counts, _ = np.histogram(ang_sym, bins=rose_edges)
        rose_prob = counts / max(counts.sum(), 1) * 100.0
        rose_centers = 0.5 * (rose_edges[:-1] + rose_edges[1:])
        ax4.plot(np.append(rose_centers, rose_centers[0]), np.append(rose_prob, rose_prob[0]), color="#2B5B84", lw=2)
        ax4.fill(np.append(rose_centers, rose_centers[0]), np.append(rose_prob, rose_prob[0]), color="#2B5B84", alpha=0.25)
        ax4.set_title(f"4. Contact Fabric (X-Z, a_c_3D={c_col['a_c_3d']:.3f})", fontweight="bold", pad=12)

        plt.tight_layout()
        fig.savefig(os.path.join(result_dir, f"dem_summary_{group}.png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", default="DEM-validation/results/real")
    parser.add_argument("--mu", type=float, default=0.5)
    parser.add_argument("--no_dashboard", action="store_true")
    args = parser.parse_args()
    analyze_result_dir(args.result_dir, mu=args.mu, make_dashboard=(not args.no_dashboard))


if __name__ == "__main__":
    main()
