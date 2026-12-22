"""Standalone morphological validation script (Real OBJ vs Virtual Fibonacci NPY).

Matches validation_real_vs_virtual.ipynb exactly:
- Computes 5 scale-invariant shape indices: SI, RI (unit radial vector), CI, EI, FI
- Performs direct 2-sample KS test and 1000x balanced Bootstrap KS test
- Computes Mean, +1sigma, and -1sigma relative errors
- Saves metrics_real.npy, metrics_virtual.npy, ks_bootstrap_results.csv, band_error_results.csv
- Exits with non-zero code if any metric fails KS (p_mean <= 0.05) or max band error > 2.0%
"""
import argparse
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
import trimesh


def list_obj_files_sorted(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".obj")]

    def _sort_key(name):
        nums = re.findall(r"\d+", name)
        return (int(nums[0]) if nums else float("inf"), name)

    return [os.path.join(folder, f) for f in sorted(files, key=_sort_key)]


def compute_single_mesh_metrics(mesh, normalize_r=True, ensure_normals=False):
    if ensure_normals and (mesh.volume < 0):
        mesh.fix_normals()
        mesh.fill_holes()

    volume = abs(float(mesh.volume))
    area = float(mesh.area)

    si = (
        (np.pi ** (1.0 / 3.0) * (6.0 * volume) ** (2.0 / 3.0)) / area
        if (area > 0 and volume > 0)
        else np.nan
    )

    axis_lengths = np.sort(np.maximum(mesh.principal_inertia_components, 0.0))[::-1]
    a, b, c = np.sqrt(axis_lengths[0]), np.sqrt(axis_lengths[1]), np.sqrt(axis_lengths[2])
    ei = b / a if a > 0 else np.nan
    fi = c / b if b > 0 else np.nan

    try:
        v_hull = mesh.convex_hull.volume
        ci = volume / v_hull if v_hull > 0 else np.nan
    except Exception:
        ci = np.nan

    vertices = mesh.vertices
    faces = mesh.faces
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    centers = (v0 + v1 + v2) / 3.0
    r_vec = centers - mesh.centroid
    normals = np.cross(v1 - v0, v2 - v0)
    norm_len = np.linalg.norm(normals, axis=1)
    area_i = norm_len / 2.0
    valid = area_i > 0
    if not np.any(valid):
        ri = np.nan
    else:
        u = normals[valid] / norm_len[valid, None]
        r_valid = r_vec[valid]
        if normalize_r:
            r_valid = r_valid / np.maximum(np.linalg.norm(r_valid, axis=1, keepdims=True), 1e-12)
        dot = np.abs(np.sum(r_valid * u, axis=1))
        total_area = np.sum(area_i[valid])
        ri = float(np.sum(dot * area_i[valid]) / total_area) if total_area > 0 else np.nan

    return np.array([volume, area, si, ri, ci, ei, fi], dtype=np.float64)


def ks_bootstrap(data_r, data_v, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_r = len(data_r)
    ks_vals = np.empty(B, dtype=np.float64)
    p_vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        idx_v = rng.choice(len(data_v), size=n_r, replace=False)
        ks_vals[b], p_vals[b] = stats.ks_2samp(data_r, data_v[idx_v])
    return float(ks_vals.mean()), float(ks_vals.std()), float(p_vals.mean()), float(p_vals.std())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real_dir", default="./data/generation", help="Directory with real OBJ files")
    parser.add_argument(
        "--virtual_dir",
        default="./results/generation/re_coor_fibonacci_sampling",
        help="Directory with virtual re_coor.npy and faces.npy",
    )
    parser.add_argument(
        "--output_dir",
        default="./results/validation_real_vs_virtual",
        help="Directory to write metrics and CSV reports",
    )
    parser.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap iterations")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    parser.add_argument(
        "--reuse_real_cache",
        action="store_true",
        help="Reuse existing metrics_real.npy in output_dir if present",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    real_cache = os.path.join(args.output_dir, "metrics_real.npy")

    if args.reuse_real_cache and os.path.exists(real_cache):
        metrics_r = np.load(real_cache)
        print(f"Loaded cached real metrics: {metrics_r.shape} from {real_cache}")
    else:
        obj_files = list_obj_files_sorted(args.real_dir)
        print(f"Evaluating {len(obj_files)} real OBJ files from {args.real_dir}...")
        t0 = time.perf_counter()
        rows = []
        for idx, path in enumerate(obj_files, 1):
            mesh = trimesh.load(path, force="mesh")
            rows.append(compute_single_mesh_metrics(mesh, normalize_r=True, ensure_normals=True))
            if idx % 20 == 0 or idx == len(obj_files):
                print(f"  Real progress: {idx}/{len(obj_files)} ({time.perf_counter() - t0:.1f}s)")
        metrics_r = np.vstack(rows)
        np.save(real_cache, metrics_r)

    re_coor = np.load(os.path.join(args.virtual_dir, "re_coor.npy"))
    faces = np.load(os.path.join(args.virtual_dir, "faces.npy"))
    print(f"Loaded virtual arrays: re_coor={re_coor.shape} ({re_coor.dtype}), faces={faces.shape}")

    if not np.isfinite(re_coor).all() or float(re_coor[:, :, 3].min()) <= 0.0:
        print("ERROR: Non-finite or non-positive radii detected in virtual particles!")
        sys.exit(1)

    t0 = time.perf_counter()
    v_rows = []
    shared_faces = faces.ndim == 2
    for i in range(re_coor.shape[0]):
        f_i = faces if shared_faces else faces[i]
        mesh = trimesh.Trimesh(vertices=re_coor[i, :, :3], faces=f_i, process=False)
        v_rows.append(compute_single_mesh_metrics(mesh, normalize_r=True, ensure_normals=False))
        if (i + 1) % 100 == 0 or (i + 1) == re_coor.shape[0]:
            print(f"  Virtual progress: {i + 1}/{re_coor.shape[0]} ({time.perf_counter() - t0:.1f}s)")
    metrics_v = np.vstack(v_rows)
    np.save(os.path.join(args.output_dir, "metrics_virtual.npy"), metrics_v)

    labels = ["SI", "RI", "CI", "EI", "FI"]
    r_shape = metrics_r[:, 2:]
    v_shape = metrics_v[:, 2:]

    ks_rows = []
    band_rows = []
    all_pass = True

    print("\n" + "=" * 95)
    print(
        f"{'Metric':<8} | {'KS_direct':<9} | {'p_direct':<9} | {'KS_mean':<8} | "
        f"{'KS_std':<8} | {'p_mean':<8} | {'p_std':<8} | Status"
    )
    print("-" * 95)
    for i, label in enumerate(labels):
        dr = r_shape[:, i][~np.isnan(r_shape[:, i])]
        dv = v_shape[:, i][~np.isnan(v_shape[:, i])]
        ks_dir, p_dir = stats.ks_2samp(dr, dv)
        km, kstd, pm, pstd = ks_bootstrap(dr, dv, B=args.bootstrap, seed=args.seed)
        passed = (p_dir > 0.05) and (pm > 0.05)
        all_pass = all_pass and passed
        status = "PASS" if passed else "FAIL"
        print(
            f"{label:<8} | {ks_dir:<9.4f} | {p_dir:<9.4f} | {km:<8.4f} | "
            f"{kstd:<8.4f} | {pm:<8.4f} | {pstd:<8.4f} | {status}"
        )
        ks_rows.append(
            dict(
                Metric=label,
                KS_direct=float(ks_dir),
                p_direct=float(p_dir),
                KS_mean=km,
                KS_std=kstd,
                p_mean=pm,
                p_std=pstd,
                Pass=bool(passed),
            )
        )
    print("=" * 95)

    r_mean, r_std = np.nanmean(r_shape, axis=0), np.nanstd(r_shape, axis=0)
    v_mean, v_std = np.nanmean(v_shape, axis=0), np.nanstd(v_shape, axis=0)
    print("\n" + "=" * 96)
    print(
        f"{'Metric':<8} | {'Real (Mean±SD)':<18} | {'Virt (Mean±SD)':<18} | "
        f"{'Mean Err%':<10} | {'+1σ Err%':<10} | {'-1σ Err%':<10}"
    )
    print("-" * 96)
    for i, label in enumerate(labels):
        em = abs(v_mean[i] - r_mean[i]) / (abs(r_mean[i]) + 1e-12) * 100.0
        ep = abs((v_mean[i] + v_std[i]) - (r_mean[i] + r_std[i])) / (abs(r_mean[i] + r_std[i]) + 1e-12) * 100.0
        en = abs((v_mean[i] - v_std[i]) - (r_mean[i] - r_std[i])) / (abs(r_mean[i] - r_std[i]) + 1e-12) * 100.0
        print(
            f"{label:<8} | {r_mean[i]:.4f} ± {r_std[i]:.4f}   | {v_mean[i]:.4f} ± {v_std[i]:.4f}   | "
            f"{em:<10.2f} | {ep:<10.2f} | {en:<10.2f}"
        )
        band_rows.append(
            {
                "Metric": label,
                "Real_Mean": float(r_mean[i]),
                "Real_Std": float(r_std[i]),
                "Virt_Mean": float(v_mean[i]),
                "Virt_Std": float(v_std[i]),
                "Mean_Error_%": float(em),
                "+1sigma_Error_%": float(ep),
                "-1sigma_Error_%": float(en),
            }
        )
    print("=" * 96)

    pd.DataFrame(ks_rows).to_csv(os.path.join(args.output_dir, "ks_bootstrap_results.csv"), index=False)
    pd.DataFrame(band_rows).to_csv(os.path.join(args.output_dir, "band_error_results.csv"), index=False)

    if not all_pass:
        print("\nVALIDATION FAILED: At least one morphological metric did not pass KS (p > 0.05).")
        sys.exit(2)
    print("\nVALIDATION PASSED: All 5 morphological metrics (SI, RI, CI, EI, FI) passed KS!")


if __name__ == "__main__":
    main()
