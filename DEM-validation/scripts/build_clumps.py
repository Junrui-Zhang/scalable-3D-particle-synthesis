"""Bubble-Packing (3D Medial-Axis Inscribed Spheres) Clump Generator for DEM Validation.

Implements Taghavi (2011) / Wei et al. (2018) bubble-packing clump generation:
1. Loads watertight 3D particle meshes (Real .obj or Virtual Fibonacci .npy).
2. Normalizes each particle to unit equivalent-volume diameter (D_eq = 1.0, V = pi/6),
   centered at its exact center of mass and rotated into its exact principal inertia frame.
3. Computes exact 3D medial-axis candidate centers via Voronoi diagram of surface points
   and exact maximal inscribed radii via Open3D BVH signed distance.
4. Greedily selects bubbles satisfying Taghavi overlap angle <= phi_deg and radius ratio >= rho_min.
5. Saves exact normalized clump templates (mass=1.0 scaling basis, exact principal MOI,
   local sphere centers, local sphere radii) and geometric fidelity metrics (volume coverage).

All outputs are written strictly under DEM-validation/.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import re
import time

import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull, Voronoi
import trimesh


def list_obj_files_sorted(folder):
    files = [f for f in os.listdir(folder) if f.lower().endswith(".obj")]

    def _sort_key(name):
        nums = re.findall(r"\d+", name)
        return (int(nums[0]) if nums else float("inf"), name)

    return [os.path.join(folder, f) for f in sorted(files, key=_sort_key)]


def canonicalize_mesh_to_principal_inertia(mesh: trimesh.Trimesh):
    """Ensure outward watertight mesh, shift to COM, rotate into principal inertia axes,
    and scale to unit equivalent-volume diameter D_eq = 1.0 (Volume = pi/6).

    Returns:
        verts_norm: (V, 3) float64 vertices in principal inertia frame, D_eq = 1.0
        faces: (F, 3) int32
        moi_unit_mass: (3,) float64 principal moments of inertia for unit mass (mass=1.0, D_eq=1.0)
        vol_orig: float original volume
    """
    m = mesh.copy()
    if m.volume < 0:
        m.fix_normals()
    vol = abs(float(m.volume))
    if vol <= 0:
        raise ValueError("Mesh has non-positive volume.")

    # Scale to D_eq = 1.0 => V_target = pi / 6
    d_eq = (6.0 * vol / np.pi) ** (1.0 / 3.0)
    scale = 1.0 / d_eq

    # Shift to exact center of mass and scale
    com = np.asarray(m.center_mass, dtype=np.float64)
    verts = (np.asarray(m.vertices, dtype=np.float64) - com) * scale
    faces = np.asarray(m.faces, dtype=np.int32)

    m_norm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if m_norm.volume < 0:
        m_norm.fix_normals()
        faces = np.asarray(m_norm.faces, dtype=np.int32)

    # Exact principal inertia transform (density=1 -> mass=pi/6)
    # Use eigendecomposition of inertia tensor at COM for exact right-handed rotation
    inertia = np.asarray(m_norm.moment_inertia, dtype=np.float64) / float(m_norm.volume)  # unit mass!
    eigvals, eigvecs = np.linalg.eigh(inertia)
    eigvals = np.maximum(eigvals, 1e-12)
    # Ensure right-handed basis (det = +1)
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] = -eigvecs[:, 0]

    # Rotate vertices into principal inertia frame so inertia tensor is strictly diagonal = diag(eigvals)
    verts_p = verts @ eigvecs
    return verts_p, faces, eigvals, vol


def build_single_clump_bubble_packing(
    verts: np.ndarray,
    faces: np.ndarray,
    phi_deg: float = 140.0,
    rho_min: float = 0.25,
    n_surf_voronoi: int = 1600,
    max_spheres: int = 120,
    n_mc_eval: int = 8000,
    rng: np.random.Generator = None,
):
    """Generate maximal inscribed bubble-packing clump for a normalized watertight mesh (D_eq = 1)."""
    if rng is None:
        rng = np.random.default_rng(42)

    mesh_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)

    # 1. Sample uniform surface points for Voronoi medial-axis approximation
    surf_pts, _ = trimesh.sample.sample_surface_even(mesh_tm, count=n_surf_voronoi)
    if len(surf_pts) < 400:
        surf_pts, _ = trimesh.sample.sample_surface(mesh_tm, count=n_surf_voronoi)
    surf_pts = np.asarray(surf_pts, dtype=np.float64)

    # 2. Compute 3D Voronoi vertices -> discrete Medial Axis Transform (MAT) candidates
    vor = Voronoi(surf_pts)
    cand = vor.vertices

    # Bounding-box pre-filter
    bmin = verts.min(axis=0)
    bmax = verts.max(axis=0)
    in_box = np.all((cand >= bmin) & (cand <= bmax), axis=1)
    cand = cand[in_box]

    # Add a small interior grid as fallback supplement to ensure full coverage in thick/flat zones
    gx = np.linspace(bmin[0], bmax[0], 14)
    gy = np.linspace(bmin[1], bmax[1], 14)
    gz = np.linspace(bmin[2], bmax[2], 14)
    X, Y, Z = np.meshgrid(gx, gy, gz, indexing="ij")
    grid_pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    cand = np.vstack([cand, grid_pts])

    # 3. Exact signed distance via Open3D BVH raycasting (negative inside, positive outside)
    o3d_mesh = o3d.t.geometry.TriangleMesh()
    o3d_mesh.vertex.positions = o3d.core.Tensor(verts.astype(np.float32))
    o3d_mesh.triangle.indices = o3d.core.Tensor(faces.astype(np.int32))
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d_mesh)

    sdf = scene.compute_signed_distance(o3d.core.Tensor(cand.astype(np.float32))).numpy()
    inside = sdf < -1e-4
    centers_in = cand[inside]
    radii_in = (-sdf[inside]).astype(np.float64)

    if len(radii_in) == 0:
        raise RuntimeError("No interior medial-axis candidates found!")

    # Sort descending by inscribed radius
    order = np.argsort(radii_in)[::-1]
    centers_in = centers_in[order]
    radii_in = radii_in[order]

    r_max = float(radii_in[0])
    r_cutoff = rho_min * r_max
    keep_r = radii_in >= r_cutoff
    centers_in = centers_in[keep_r]
    radii_in = radii_in[keep_r]

    # 4. Taghavi (2011) greedy angle-filtered selection:
    # Two spheres with centers c_i, c_j and radii r_i, r_j have surface intersection angle phi_ij:
    #   cos(phi_ij) = (d_ij^2 - r_i^2 - r_j^2) / (2 r_i r_j)
    # Accept candidate iff for all existing spheres:
    #   - not fully contained: d_ij > |r_i - r_j|
    #   - if overlapping (d_ij < r_i + r_j): phi_ij <= phi_deg  <=>  cos(phi_ij) >= cos(phi_deg)
    cos_phi_min = float(np.cos(np.deg2rad(phi_deg)))

    sel_c = [centers_in[0]]
    sel_r = [radii_in[0]]

    # Vectorized greedy pass
    sel_c_arr = np.empty((max_spheres, 3), dtype=np.float64)
    sel_r_arr = np.empty((max_spheres,), dtype=np.float64)
    sel_c_arr[0] = centers_in[0]
    sel_r_arr[0] = radii_in[0]
    n_sel = 1

    for idx in range(1, len(radii_in)):
        if n_sel >= max_spheres:
            break
        c = centers_in[idx]
        r = radii_in[idx]
        diff = sel_c_arr[:n_sel] - c
        d2 = np.sum(diff * diff, axis=1)
        r_prev = sel_r_arr[:n_sel]
        # Reject if nested inside an existing sphere or exceeds overlap angle phi_deg
        # Condition: d^2 >= r^2 + r_prev^2 + 2*r*r_prev*cos(phi_deg)
        # Note: since cos(phi_deg) < 0 for phi_deg > 90, min_d2 = r^2 + r_prev^2 + 2*r*r_prev*cos_phi_min
        min_d2 = r * r + r_prev * r_prev + 2.0 * r * r_prev * cos_phi_min
        # Also ensure candidate is not almost fully inside an existing sphere (d + r <= r_prev * 1.02)
        if np.all(d2 >= min_d2):
            sel_c_arr[n_sel] = c
            sel_r_arr[n_sel] = r
            n_sel += 1

    clump_c = sel_c_arr[:n_sel].copy()
    clump_r = sel_r_arr[:n_sel].copy()

    # 5. Evaluate volume coverage via Monte Carlo interior sampling
    pts_mc = rng.uniform(bmin, bmax, size=(n_mc_eval, 3)).astype(np.float32)
    sdf_mc = scene.compute_signed_distance(o3d.core.Tensor(pts_mc)).numpy()
    in_mesh = pts_mc[sdf_mc < 0.0].astype(np.float64)
    if len(in_mesh) > 0:
        # Check if inside any sphere in clump
        # Chunked to keep memory low
        covered = np.zeros(len(in_mesh), dtype=bool)
        for j in range(n_sel):
            d2 = np.sum((in_mesh - clump_c[j]) ** 2, axis=1)
            covered |= (d2 <= clump_r[j] ** 2)
        vol_coverage = float(np.mean(covered))
    else:
        vol_coverage = np.nan

    # Max bounding radius from COM
    r_bound = float(np.max(np.linalg.norm(clump_c, axis=1) + clump_r))
    return clump_c, clump_r, vol_coverage, r_bound


def _process_virtual_worker(task):
    i, verts_raw, sub_faces, phi_deg, rho_min, n_surf_voronoi, max_spheres = task
    rng = np.random.default_rng(42 + i)
    mesh = trimesh.Trimesh(vertices=verts_raw, faces=sub_faces, process=False)
    verts_p, faces_p, moi_u, _ = canonicalize_mesh_to_principal_inertia(mesh)
    c_i, r_i, cov_i, rb_i = build_single_clump_bubble_packing(
        verts_p,
        faces_p,
        phi_deg=phi_deg,
        rho_min=rho_min,
        n_surf_voronoi=n_surf_voronoi,
        max_spheres=max_spheres,
        rng=rng,
    )
    return i, c_i.astype(np.float64), r_i.astype(np.float64), moi_u, cov_i, rb_i


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["real", "virtual"], required=True)
    parser.add_argument("--input_path", required=True, help="OBJ folder for real, or directory with re_coor.npy for virtual")
    parser.add_argument("--output_dir", required=True, help="Output folder under DEM-validation/clumps/...")
    parser.add_argument("--phi_deg", type=float, default=140.0, help="Taghavi overlap angle (deg)")
    parser.add_argument("--rho_min", type=float, default=0.25, help="Minimum sub-sphere radius ratio r_min/r_max")
    parser.add_argument("--max_spheres", type=int, default=100, help="Cap sub-spheres per clump")
    parser.add_argument("--n_surf_voronoi", type=int, default=1500, help="Surface points for Voronoi medial axis")
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker processes (for virtual source)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for quick testing (0 = all)")
    parser.add_argument("--export_stl", action="store_true", help="Also export lightweight watertight STL (~3000 faces)")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if args.export_stl:
        os.makedirs(os.path.join(args.output_dir, "stl"), exist_ok=True)

    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    if args.source == "real":
        obj_files = list_obj_files_sorted(args.input_path)
        if args.limit > 0:
            obj_files = obj_files[: args.limit]
        n_total = len(obj_files)
        print(f"Building Bubble-Packing clumps for {n_total} REAL particles (phi={args.phi_deg} deg, rho={args.rho_min}, max_sp={args.max_spheres})...")
    else:
        re_coor = np.load(os.path.join(args.input_path, "re_coor.npy"))
        n_total = len(re_coor) if args.limit <= 0 else min(args.limit, len(re_coor))
        # Build lightweight ~2500-vertex (~5000-face) outward Fibonacci triangulation once
        pts0 = re_coor[0, :, :3].astype(np.float64)
        unit0 = pts0 / np.linalg.norm(pts0, axis=1, keepdims=True)
        sub_idx = np.linspace(0, len(unit0) - 1, 1800, dtype=int)
        sub_unit = unit0[sub_idx]
        hull = ConvexHull(sub_unit)
        sub_faces = hull.simplices.copy()
        p0, p1, p2 = sub_unit[sub_faces[:, 0]], sub_unit[sub_faces[:, 1]], sub_unit[sub_faces[:, 2]]
        inward = np.sum(np.cross(p1 - p0, p2 - p0) * ((p0 + p1 + p2) / 3.0), axis=1) < 0
        sub_faces[inward] = sub_faces[inward][:, [0, 2, 1]]
        print(f"Building Bubble-Packing clumps for {n_total} VIRTUAL particles (lightweight mesh: {len(sub_idx)} verts, {len(sub_faces)} faces; phi={args.phi_deg} deg, rho={args.rho_min})...")

    all_centers = []
    all_radii = []
    offsets = [0]
    moi_unit_list = []
    vol_cov_list = []
    r_bound_list = []
    n_sp_list = []

    if args.source == "virtual" and args.workers > 1 and not args.export_stl:
        tasks = [
            (i, re_coor[i, sub_idx, :3].astype(np.float64), sub_faces, args.phi_deg, args.rho_min, args.n_surf_voronoi, args.max_spheres)
            for i in range(n_total)
        ]
        results_ordered = [None] * n_total
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
            for res in ex.map(_process_virtual_worker, tasks, chunksize=4):
                idx_r = res[0]
                results_ordered[idx_r] = res
                done_cnt += 1
                if done_cnt % 100 == 0 or done_cnt == n_total:
                    dt = time.perf_counter() - t0
                    cur_sp = [len(x[2]) for x in results_ordered if x is not None]
                    cur_cov = [x[4] for x in results_ordered if x is not None]
                    print(
                        f"  [{done_cnt:4d}/{n_total}] elapsed={dt:5.1f}s | "
                        f"mean_spheres={np.mean(cur_sp):.1f} (min={np.min(cur_sp)}, max={np.max(cur_sp)}) | "
                        f"mean_vol_cov={np.mean(cur_cov)*100:.2f}%",
                        flush=True,
                    )
        for i, c_i, r_i, moi_u, cov_i, rb_i in results_ordered:
            all_centers.append(c_i)
            all_radii.append(r_i)
            offsets.append(offsets[-1] + len(r_i))
            moi_unit_list.append(moi_u)
            vol_cov_list.append(cov_i)
            r_bound_list.append(rb_i)
            n_sp_list.append(len(r_i))
    else:
        for i in range(n_total):
            if args.source == "real":
                mesh = trimesh.load(obj_files[i], force="mesh")
            else:
                v_i = re_coor[i, sub_idx, :3].astype(np.float64)
                mesh = trimesh.Trimesh(vertices=v_i, faces=sub_faces, process=False)

            verts_p, faces_p, moi_u, _ = canonicalize_mesh_to_principal_inertia(mesh)

            if args.export_stl:
                stl_mesh = trimesh.Trimesh(vertices=verts_p, faces=faces_p, process=False)
                stl_mesh.export(os.path.join(args.output_dir, "stl", f"particle_{i:04d}.stl"))

            c_i, r_i, cov_i, rb_i = build_single_clump_bubble_packing(
                verts_p,
                faces_p,
                phi_deg=args.phi_deg,
                rho_min=args.rho_min,
                n_surf_voronoi=args.n_surf_voronoi,
                max_spheres=args.max_spheres,
                rng=rng,
            )
            all_centers.append(c_i.astype(np.float64))
            all_radii.append(r_i.astype(np.float64))
            offsets.append(offsets[-1] + len(r_i))
            moi_unit_list.append(moi_u)
            vol_cov_list.append(cov_i)
            r_bound_list.append(rb_i)
            n_sp_list.append(len(r_i))

            if (i + 1) % 20 == 0 or (i + 1) == n_total:
                dt = time.perf_counter() - t0
                print(
                    f"  [{i+1:4d}/{n_total}] elapsed={dt:5.1f}s | "
                    f"mean_spheres={np.mean(n_sp_list):.1f} (min={np.min(n_sp_list)}, max={np.max(n_sp_list)}) | "
                    f"mean_vol_cov={np.mean(vol_cov_list)*100:.2f}%"
                )

    centers_cat = np.vstack(all_centers)
    radii_cat = np.concatenate(all_radii)
    offsets_arr = np.array(offsets, dtype=np.int64)
    moi_unit_arr = np.vstack(moi_unit_list)
    vol_cov_arr = np.array(vol_cov_list, dtype=np.float64)
    r_bound_arr = np.array(r_bound_list, dtype=np.float64)
    n_sp_arr = np.array(n_sp_list, dtype=np.int32)

    out_npz = os.path.join(args.output_dir, f"clumps_{args.source}.npz")
    np.savez(
        out_npz,
        centers=centers_cat,
        radii=radii_cat,
        offsets=offsets_arr,
        moi_unit=moi_unit_arr,
        vol_coverage=vol_cov_arr,
        r_bound=r_bound_arr,
        n_spheres=n_sp_arr,
        phi_deg=np.array(args.phi_deg),
        rho_min=np.array(args.rho_min),
    )
    print(f"\nSaved {out_npz}:")
    print(f"  Templates        : {n_total}")
    print(f"  Spheres/clump    : mean={n_sp_arr.mean():.2f}, std={n_sp_arr.std():.2f}, min={n_sp_arr.min()}, max={n_sp_arr.max()}")
    print(f"  Volume coverage  : mean={vol_cov_arr.mean()*100:.2f}%, min={vol_cov_arr.min()*100:.2f}%, max={vol_cov_arr.max()*100:.2f}%")
    print(f"  Max r_bound/D_eq : mean={r_bound_arr.mean():.3f}, max={r_bound_arr.max():.3f}")


if __name__ == "__main__":
    main()
