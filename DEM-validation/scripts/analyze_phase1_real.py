"""Phase 1 Real Aggregate DEM Analysis & Visual Inspection (Wei et al. 2018 metrics).

Computes and visualizes:
1. Deposited column porosity n0 (full & core) and settled height H0.
2. Collapsed deposit geometry: runout L_inf, final height H_inf, stable repose angle theta_r,
   and particle displacement cloud (Wei Fig. 10).
3. Inter-particle friction mobilization index I_m = f_t / (mu * f_n) distribution and P(I_m >= 0.8) (Wei Fig. 11).
4. Inter-particle contact normal fabric tensor, scalar anisotropy a_c, and X-Z / 3D polar rose plots (Wei Fig. 12).
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_repose_angle(x, z, r_eq):
    """Fit stable repose angle theta_r from the upper free surface profile z_top(x) of the collapsed pile."""
    x_mm = x * 1000.0
    z_mm = (z + r_eq) * 1000.0

    # Bin along X (bin width = 3.5 mm) to extract upper free surface envelope
    x_max = float(np.percentile(x_mm, 99.0))
    bin_w = 3.5
    edges = np.arange(0.0, x_max + bin_w, bin_w)
    bx, bz, bcnt = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x_mm >= lo) & (x_mm < hi)
        if np.sum(m) >= 3:
            bx.append(0.5 * (lo + hi))
            bz.append(float(np.percentile(z_mm[m], 95)))
            bcnt.append(int(np.sum(m)))
    bx = np.asarray(bx)
    bz = np.asarray(bz)

    if len(bx) < 4:
        return np.nan, bx, bz, (np.nan, np.nan), (0.0, 0.0)

    # Crest: max surface height near left wall; toe: where surface drops near bottom layer (< 15% crest)
    h_crest = float(np.max(bz))
    i_crest = int(np.argmax(bz))
    # Select slope region between 85% and 15% of crest height (clean linear slope body, excluding flat top & thin toe)
    mask_slope = (np.arange(len(bx)) >= i_crest) & (bz <= 0.88 * h_crest) & (bz >= max(3.0, 0.12 * h_crest))
    if np.sum(mask_slope) < 3:
        mask_slope = (np.arange(len(bx)) >= i_crest) & (bz >= 2.5)

    sx, sz = bx[mask_slope], bz[mask_slope]
    slope, intercept = np.polyfit(sx, sz, 1)
    theta_deg = float(np.degrees(np.arctan(abs(slope))))
    return theta_deg, bx, bz, (float(slope), float(intercept)), (float(sx.min()), float(sx.max()))


def compute_contact_metrics(contact_csv, n_particles, mu=0.5):
    """Extract inter-particle contact forces (f_n, f_t, I_m) and 3D contact normals & fabric anisotropy a_c."""
    df = pd.read_csv(contact_csv)
    cols = list(df.columns)
    print(f"Contact CSV columns ({len(df)} total rows): {cols}")

    # Identify owner columns (DEME CSV naming: A, B or OwnerA, OwnerB, etc.)
    def _find_col(candidates):
        for c in candidates:
            if c in df.columns:
                return c
        # Case-insensitive fallback
        low = {col.lower(): col for col in df.columns}
        for c in candidates:
            if c.lower() in low:
                return low[c.lower()]
        raise KeyError(f"Could not find any of {candidates} in {cols}")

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

    # Inter-particle contacts only (clump owners are 0..n_particles-1)
    is_pp = (a >= 0) & (a < n_particles) & (b >= 0) & (b < n_particles) & (a != b)
    df_pp = df[is_pp].copy()

    F = df_pp[[col_fx, col_fy, col_fz]].values.astype(np.float64)
    N = df_pp[[col_nx, col_ny, col_nz]].values.astype(np.float64)
    n_norm = np.linalg.norm(N, axis=1, keepdims=True)
    valid_n = (n_norm[:, 0] > 1e-12)
    F = F[valid_n]
    N = N[valid_n] / n_norm[valid_n]
    a_pp = a[is_pp][valid_n]
    b_pp = b[is_pp][valid_n]

    # Normal & tangential force magnitudes
    fn_signed = np.sum(F * N, axis=1)
    fn = np.abs(fn_signed)
    Ft = F - fn_signed[:, None] * N
    ft = np.linalg.norm(Ft, axis=1)

    # Filter non-zero active mechanical contacts (avoid numerical zero-force potential contacts)
    f_pos = fn > 1e-9
    fn = fn[f_pos]
    ft = ft[f_pos]
    N = N[f_pos]
    a_pp = a_pp[f_pos]
    b_pp = b_pp[f_pos]

    Im = np.clip(ft / (mu * fn), 0.0, 1.0)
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

    # 2D X-Z plane fabric anisotropy (collapse plane)
    nxz = N[:, [0, 2]]
    nxz_len = np.linalg.norm(nxz, axis=1, keepdims=True)
    m_xz = nxz_len[:, 0] > 1e-6
    u_xz = nxz[m_xz] / nxz_len[m_xz]
    phi_2d = (u_xz.T @ u_xz) / max(len(u_xz), 1)
    dev_2d = 4.0 * (phi_2d - 0.5 * np.eye(2))
    a_c_2d = float(np.sqrt(0.5 * np.sum(dev_2d * dev_2d)))

    return {
        "n_subsphere_contacts": int(len(fn)),
        "n_clump_pairs": int(len(unique_pairs)),
        "coordination_number": float(coord_num),
        "fn_mean_mN": float(np.mean(fn) * 1e3),
        "Im": Im,
        "Im_mean": float(np.mean(Im)),
        "P_Im_ge_0.8": p_im_high,
        "P_Im_ge_0.5": p_im_mid,
        "normals": N,
        "fabric_tensor": phi,
        "a_c_3d": a_c,
        "a_c_2d_xz": a_c_2d,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result_dir", default="DEM-validation/results/real")
    parser.add_argument("--mu", type=float, default=0.5)
    args = parser.parse_args()

    with open(os.path.join(args.result_dir, "run_summary.json"), "r") as f:
        summary = json.load(f)
    meta = np.load(os.path.join(args.result_dir, "particle_meta.npz"))
    d_eqs = meta["d_eqs"]
    volumes = meta["volumes"]
    n_particles = len(d_eqs)

    df_dep = pd.read_csv(os.path.join(args.result_dir, "deposited_clumps.csv"))
    df_col = pd.read_csv(os.path.join(args.result_dir, "collapsed_clumps.csv"))

    pos_dep = df_dep[["X", "Y", "Z"]].values
    pos_col = df_col[["X", "Y", "Z"]].values
    disp = np.linalg.norm(pos_col - pos_dep, axis=1) * 1000.0  # mm

    # Core porosity in [0.15 H0, 0.80 H0]
    h0 = summary["H0_p98_mm"] / 1000.0
    z_lo, z_hi = 0.15 * h0, 0.80 * h0
    in_core = (pos_dep[:, 2] >= z_lo) & (pos_dep[:, 2] <= z_hi)
    n0_core = 1.0 - float(volumes[in_core].sum()) / (0.015 * 0.015 * (z_hi - z_lo))

    # Repose angle & runout
    theta_r, bx, bz, (slope, intercept), (sx0, sx1) = compute_repose_angle(
        pos_col[:, 0], pos_col[:, 2], 0.5 * d_eqs
    )
    runout_p98 = float(np.percentile((pos_col[:, 0] + 0.5 * d_eqs) * 1000.0, 98))
    runout_max = float(np.max((pos_col[:, 0] + 0.5 * d_eqs) * 1000.0))
    h_final = float(np.percentile((pos_col[:, 2] + 0.5 * d_eqs) * 1000.0, 99))

    # Contact mechanics
    c_col = compute_contact_metrics(os.path.join(args.result_dir, "collapsed_contacts.csv"), n_particles, mu=args.mu)

    metrics = {
        "group": summary["group"],
        "avg_spheres_per_clump": summary["avg_spheres_per_clump"],
        "H0_mm": summary["H0_p98_mm"],
        "porosity_n0_full": summary["porosity_n0"],
        "porosity_n0_core": n0_core,
        "H_final_mm": h_final,
        "runout_p98_mm": runout_p98,
        "runout_max_mm": runout_max,
        "repose_angle_deg": theta_r,
        "disp_mean_mm": float(np.mean(disp)),
        "disp_max_mm": float(np.max(disp)),
        "n_subsphere_contacts": c_col["n_subsphere_contacts"],
        "n_clump_pairs": c_col["n_clump_pairs"],
        "coordination_number": c_col["coordination_number"],
        "Im_mean": c_col["Im_mean"],
        "P_Im_ge_0.8": c_col["P_Im_ge_0.8"],
        "P_Im_ge_0.5": c_col["P_Im_ge_0.5"],
        "a_c_3d": c_col["a_c_3d"],
        "a_c_2d_xz": c_col["a_c_2d_xz"],
    }
    with open(os.path.join(args.result_dir, "dem_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== PHASE 1 REAL AGGREGATE DEM METRICS ===")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<24}: {v:.4f}")
        else:
            print(f"  {k:<24}: {v}")

    # ==========================================
    # Phase 1 Visual Verification Dashboard (2x2)
    # ==========================================
    fig = plt.figure(figsize=(14.5, 9.2), dpi=180, facecolor="white")

    # (1) Deposited Column (X-Z)
    ax1 = fig.add_subplot(2, 2, 1)
    sc1 = ax1.scatter(pos_dep[:, 0]*1000, pos_dep[:, 2]*1000, s=(d_eqs*1000)**2 * 5.0,
                      c=pos_dep[:, 2]*1000, cmap="viridis", alpha=0.85, edgecolors="k", linewidths=0.2)
    ax1.axvline(0, color="k", lw=2); ax1.axvline(15, color="r", lw=2, ls="--", label="Removable gate (X=15 mm)")
    ax1.axhline(0, color="k", lw=2)
    ax1.set_xlim(-3, 25); ax1.set_ylim(-2, max(85, summary["H0_max_mm"] + 8))
    ax1.set_aspect("equal")
    ax1.set_xlabel("X (mm)", fontweight="bold"); ax1.set_ylabel("Z (mm)", fontweight="bold")
    ax1.set_title(f"1. Deposited Real Column (H0={summary['H0_p98_mm']:.1f} mm, n0_core={n0_core:.3f})", fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4); ax1.legend(fontsize=8)

    # (2) Collapsed Deposit + Displacement Field + Repose Angle (X-Z)
    ax2 = fig.add_subplot(2, 2, 2)
    sc2 = ax2.scatter(pos_col[:, 0]*1000, pos_col[:, 2]*1000, s=(d_eqs*1000)**2 * 3.8,
                      c=disp, cmap="turbo", alpha=0.90, edgecolors="k", linewidths=0.15)
    plt.colorbar(sc2, ax=ax2, label="Displacement |Δx| (mm)", fraction=0.035, pad=0.02)
    ax2.plot(bx, bz, "k-o", ms=3, lw=1.2, alpha=0.7, label="Upper envelope")
    if np.isfinite(slope):
        xf = np.linspace(sx0, sx1, 50)
        ax2.plot(xf, slope * xf + intercept, "r--", lw=2.2, label=f"Slope fit: θ_r = {theta_r:.2f}°")
    ax2.axvline(0, color="k", lw=2); ax2.axhline(0, color="k", lw=2)
    ax2.set_xlim(-3, max(125, runout_p98 + 15)); ax2.set_ylim(-2, max(65, h_final + 10))
    ax2.set_aspect("equal")
    ax2.set_xlabel("X (mm)", fontweight="bold"); ax2.set_ylabel("Z (mm)", fontweight="bold")
    ax2.set_title(f"2. Collapsed Real Pile (θ_r = {theta_r:.2f}°, L_98 = {runout_p98:.1f} mm)", fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4); ax2.legend(fontsize=8, loc="upper right")

    # (3) Friction Mobilization Index I_m PDF
    ax3 = fig.add_subplot(2, 2, 3)
    bins = np.linspace(0.0, 1.0, 21)
    hist, edges = np.histogram(c_col["Im"], bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax3.plot(centers, hist / np.sum(hist) * 100.0, "-o", color="#2B5B84", lw=2, ms=4, label=f"Real (P(I_m≥0.8)={c_col['P_Im_ge_0.8']*100:.1f}%)")
    ax3.axvspan(0.8, 1.0, color="#E64B35", alpha=0.15, label="High mobilization [0.8, 1.0]")
    ax3.set_xlabel("Friction Mobilization Index $I_m = f_t / (\\mu f_n)$", fontweight="bold")
    ax3.set_ylabel("Probability (%)", fontweight="bold")
    ax3.set_title(f"3. Inter-Particle Mobilization (N_cnt={c_col['n_subsphere_contacts']}, Z_coord={c_col['coordination_number']:.2f})", fontweight="bold")
    ax3.grid(True, ls="--", alpha=0.4); ax3.legend(fontsize=8)

    # (4) Contact Normal Polar Rose Diagram in X-Z Collapse Plane
    ax4 = fig.add_subplot(2, 2, 4, projection="polar")
    N = c_col["normals"]
    ang = np.arctan2(N[:, 2], N[:, 0])
    ang_sym = np.concatenate([ang, ang + np.pi]) % (2.0 * np.pi)
    n_bins = 36
    rose_edges = np.linspace(0, 2.0 * np.pi, n_bins + 1)
    counts, _ = np.histogram(ang_sym, bins=rose_edges)
    rose_prob = counts / counts.sum() * 100.0
    rose_centers = 0.5 * (rose_edges[:-1] + rose_edges[1:])
    # Close loop
    rc_c = np.append(rose_centers, rose_centers[0])
    rp_c = np.append(rose_prob, rose_prob[0])
    ax4.plot(rc_c, rp_c, color="#2B5B84", lw=2)
    ax4.fill(rc_c, rp_c, color="#2B5B84", alpha=0.25)
    ax4.set_title(f"4. Contact Normal Fabric (X-Z plane, a_c(3D)={c_col['a_c_3d']:.3f})", fontweight="bold", pad=12)

    plt.tight_layout()
    out_png = os.path.join(args.result_dir, "phase1_real_dem_summary.png")
    fig.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved Phase 1 visual dashboard: {out_png}")


if __name__ == "__main__":
    main()
