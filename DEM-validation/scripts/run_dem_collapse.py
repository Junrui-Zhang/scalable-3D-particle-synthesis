"""GPU-Accelerated 3D Granular Column Collapse DEM Solver (Chrono::DEM-Engine).

Implements the exact Wei et al. (2018) / Computers & Geotechnics benchmark:
  - 1,000 particles (Sphere / Real 100x10 / Virtual 1000) with uniform D_eq in [1.2, 3.6] mm
  - Container box: 15 mm (X) x 15 mm (Y), open top (+Z), removable right gate at X = 15 mm
  - Floor (Z=0) friction mu=0.5; side walls (X=0, Y=0, Y=15mm) frictionless (mu=0.0)
  - Zero-penetration paired initial placement (shared across Sphere/Real/Virtual per seed)
    with explicit per-sub-sphere boundary clearance verification & saved initial state
  - Phase A: Gravity deposition to strict multi-checkpoint static equilibrium
  - Phase B: Instantaneous right-wall removal and collapse to strict multi-checkpoint equilibrium
  - Exports full clump state (XYZ, QUAT, ABSV, VEL, ANG_VEL), exact per-contact wildcards
    (fn_e_out, fn_d_out, ft_mag_out, is_sliding_out, overlap_out), and full time-series logs.
"""
import argparse
import csv
import json
import os
import time
import numpy as np
import pandas as pd

# Ensure NVRTC finds system CUDA headers (/usr/include/cuda_runtime.h)
if "CUDA_HOME" not in os.environ and os.path.exists("/usr/include/cuda_runtime.h"):
    os.environ["CUDA_HOME"] = "/usr"

import DEME


def quat_xyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion [qx, qy, qz, qw] (DEME SetOwnerOriQ / Tracker order) to 3x3 rotation matrix."""
    qx, qy, qz, qw = q_xyzw
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw),     2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw),     1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw),     2 * (qy * qz + qx * qw),     1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float64)


def quats_xyzw_to_rotmats(q_xyzw: np.ndarray) -> np.ndarray:
    """Vectorized conversion of (N, 4) [qx, qy, qz, qw] quaternions to (N, 3, 3) rotation matrices."""
    qx, qy, qz, qw = q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2], q_xyzw[:, 3]
    R = np.empty((len(q_xyzw), 3, 3), dtype=np.float64)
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


def build_subsphere_kinematics_arrays(specs):
    """Flatten per-clump local sub-sphere centers for fast exact rigid-body velocity evaluation."""
    owners, locals_idx, r_locs = [], [], []
    for i, s in enumerate(specs):
        c = np.asarray(s["centers"], dtype=np.float64)
        ns = len(c)
        owners.append(np.full(ns, i, dtype=np.int32))
        locals_idx.append(np.arange(ns, dtype=np.int32))
        r_locs.append(c)
    return np.concatenate(owners), np.concatenate(locals_idx), np.vstack(r_locs)


def compute_exact_kinematics(tracker, masses, moi, sub_owner_idx, sub_local_idx, sub_r_loc, vmax_tol=0.015):
    """Compute exact unified-frame rigid-body max sub-sphere speed v + R(w_local x r_local)
    and exact total kinetic energy (translational + rotational) directly from DEME.Tracker.

    Bypasses DEME 3.2.0's clump_max_absv inspector coordinate bug (which computes v + R(w x (Rr))).
    """
    v_cm = np.asarray(tracker.Velocities(), dtype=np.float64)              # (N, 3) global
    w_loc = np.asarray(tracker.AngularVelocitiesLocal(), dtype=np.float64) # (N, 3) local principal
    q_xyzw = np.asarray(tracker.OrientationQuaternions(), dtype=np.float64) # (N, 4) xyzw

    ke_trans = float(0.5 * np.sum(masses * np.sum(v_cm * v_cm, axis=1)))
    ke_rot = float(0.5 * np.sum(moi * w_loc * w_loc))
    ke_true = ke_trans + ke_rot

    R = quats_xyzw_to_rotmats(q_xyzw)
    v_rot_loc = np.cross(w_loc[sub_owner_idx], sub_r_loc)
    v_sub = v_cm[sub_owner_idx] + np.einsum("mij,mj->mi", R[sub_owner_idx], v_rot_loc)
    spd = np.linalg.norm(v_sub, axis=1)

    imax = int(np.argmax(spd))
    return {
        "vmax_true_mps": float(spd[imax]),
        "vmax_clump_id": int(sub_owner_idx[imax]),
        "vmax_subsphere_id": int(sub_local_idx[imax]),
        "n_subspheres_over_tol": int(np.sum(spd >= vmax_tol)),
        "ke_true_J": ke_true,
        "ke_trans_J": ke_trans,
        "ke_rot_J": ke_rot,
    }


def generate_non_overlapping_initial_positions(
    r_bounds: np.ndarray,
    box_x: float = 0.015,
    box_y: float = 0.015,
    margin: float = 0.00015,
    floor_pad: float = 0.00025,
    wall_pad: float = 0.00025,
    seed: int = 42,
):
    """Place N particles sequentially above Z=0 inside [0, box_x] x [0, box_y] with strictly zero overlap
    and strictly positive clearance to the floor (Z=0) and all four vertical walls for ANY orientation.
    """
    rng = np.random.default_rng(seed)
    n = len(r_bounds)
    order = rng.permutation(n)
    positions = np.zeros((n, 3), dtype=np.float64)
    placed_pos = np.empty((n, 3), dtype=np.float64)
    placed_rad = np.empty(n, dtype=np.float64)
    n_placed = 0

    for idx in order:
        r = float(r_bounds[idx]) + margin
        z_floor_min = r + floor_pad
        r_xy = min(r + wall_pad, 0.5 * min(box_x, box_y) - 0.0002)
        xs = rng.uniform(r_xy, box_x - r_xy, size=64)
        ys = rng.uniform(r_xy, box_y - r_xy, size=64)
        if n_placed == 0:
            best_x, best_y, best_z = float(xs[0]), float(ys[0]), z_floor_min
        else:
            p_prev = placed_pos[:n_placed]
            r_prev = placed_rad[:n_placed]
            r_sum = r_prev + r
            r_sum2 = r_sum * r_sum
            best_z = np.inf
            best_x, best_y = float(xs[0]), float(ys[0])
            for cx, cy in zip(xs, ys):
                dx = p_prev[:, 0] - cx
                dy = p_prev[:, 1] - cy
                dxy2 = dx * dx + dy * dy
                hit = dxy2 < r_sum2
                if np.any(hit):
                    z_neighbor = float(np.max(p_prev[hit, 2] + np.sqrt(r_sum2[hit] - dxy2[hit]))) + 1e-5
                    z_req = max(z_floor_min, z_neighbor)
                else:
                    z_req = z_floor_min
                if z_req < best_z:
                    best_z = z_req
                    best_x, best_y = float(cx), float(cy)
        cand = np.array([best_x, best_y, best_z], dtype=np.float64)
        positions[idx] = cand
        placed_pos[n_placed] = cand
        placed_rad[n_placed] = r
        n_placed += 1

    z_max = float(np.max(positions[:, 2] + r_bounds))
    return positions, z_max


def random_unit_quaternions(n: int, seed: int = 123):
    """Uniformly distributed random unit quaternions [qx, qy, qz, qw] (Shoemake 1992)."""
    rng = np.random.default_rng(seed)
    u1 = rng.uniform(0.0, 1.0, size=n)
    u2 = rng.uniform(0.0, 2.0 * np.pi, size=n)
    u3 = rng.uniform(0.0, 2.0 * np.pi, size=n)
    s1 = np.sqrt(1.0 - u1)
    s2 = np.sqrt(u1)
    q = np.column_stack([
        s1 * np.sin(u2),
        s1 * np.cos(u2),
        s2 * np.sin(u3),
        s2 * np.cos(u3),
    ])
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def build_particle_specs(
    group: str,
    clump_npz: str,
    n_particles: int = 1000,
    d_min: float = 0.0012,
    d_max: float = 0.0036,
    density: float = 2600.0,
    seed: int = 42,
):
    """Build exact per-particle physical properties (scaled D_eq in [1.2, 3.6] mm)."""
    rng = np.random.default_rng(seed)
    # Identical PSD across all 3 groups for a given seed!
    d_eqs = rng.uniform(d_min, d_max, size=n_particles)
    volumes = (np.pi / 6.0) * (d_eqs ** 3)
    masses = density * volumes

    if group == "sphere":
        specs = []
        r_bounds = 0.5 * d_eqs
        vol_covs = np.ones(n_particles, dtype=np.float64)
        for i in range(n_particles):
            r = float(0.5 * d_eqs[i])
            m = float(masses[i])
            moi = 0.4 * m * r * r
            specs.append({
                "template_id": i,
                "mass": m,
                "moi": [moi, moi, moi],
                "radii": [r],
                "centers": [[0.0, 0.0, 0.0]],
                "n_spheres": 1,
                "d_eq": float(d_eqs[i]),
                "volume": float(volumes[i]),
                "vol_coverage": 1.0,
            })
        return specs, r_bounds, d_eqs, volumes, vol_covs

    data = np.load(clump_npz)
    centers_all = data["centers"]
    radii_all = data["radii"]
    offsets = data["offsets"]
    moi_unit = data["moi_unit"]
    r_bound_unit = data["r_bound"]
    vol_cov_unit = data["vol_coverage"]
    n_templates = len(offsets) - 1

    if group == "real":
        tpl_indices = np.tile(np.arange(n_templates), int(np.ceil(n_particles / n_templates)))[:n_particles]
        rng.shuffle(tpl_indices)
    else:
        assert n_templates >= n_particles, f"Expected >= {n_particles} templates, got {n_templates}"
        tpl_indices = np.arange(n_particles)
        # Shuffle template order with seed so different seeds pair different templates with different sizes/positions
        if seed != 42:
            rng.shuffle(tpl_indices)

    specs = []
    r_bounds = np.empty(n_particles, dtype=np.float64)
    vol_covs = np.empty(n_particles, dtype=np.float64)
    for i in range(n_particles):
        t_id = int(tpl_indices[i])
        s0, s1 = int(offsets[t_id]), int(offsets[t_id + 1])
        d_i = float(d_eqs[i])
        m_i = float(masses[i])
        c_i = centers_all[s0:s1] * d_i
        r_i = radii_all[s0:s1] * d_i
        moi_i = moi_unit[t_id] * m_i * (d_i * d_i)
        r_bounds[i] = float(r_bound_unit[t_id]) * d_i
        vol_covs[i] = float(vol_cov_unit[t_id])
        specs.append({
            "template_id": t_id,
            "mass": m_i,
            "moi": moi_i.tolist(),
            "radii": r_i.tolist(),
            "centers": c_i.tolist(),
            "n_spheres": int(s1 - s0),
            "d_eq": d_i,
            "volume": float(volumes[i]),
            "vol_coverage": float(vol_cov_unit[t_id]),
        })
    return specs, r_bounds, d_eqs, volumes, vol_covs


def compute_shared_placement_r_bounds(
    n_particles: int,
    seed: int,
    real_npz: str,
    virtual_npz: str,
) -> np.ndarray:
    """Compute elementwise max bounding radius across Sphere, Real, and Virtual for identical paired initial positions."""
    _, rb_s, _, _, _ = build_particle_specs("sphere", "", n_particles=n_particles, seed=seed)
    _, rb_r, _, _, _ = build_particle_specs("real", real_npz, n_particles=n_particles, seed=seed)
    _, rb_v, _, _, _ = build_particle_specs("virtual", virtual_npz, n_particles=n_particles, seed=seed)
    return np.maximum(np.maximum(rb_s, rb_r), rb_v)


def verify_zero_initial_penetration(specs, init_pos, init_quat_xyzw, box_x=0.015, box_y=0.015):
    """Strictly verify EVERY rotated sub-sphere has positive clearance to floor & all 4 walls
    and zero pairwise bounding-sphere overlap. Raises AssertionError on any violation.
    """
    min_floor = np.inf
    min_x0 = np.inf
    min_x1 = np.inf
    min_y0 = np.inf
    min_y1 = np.inf

    for i, s in enumerate(specs):
        R = quat_xyzw_to_rotmat(init_quat_xyzw[i])
        c_loc = np.asarray(s["centers"], dtype=np.float64)
        rad = np.asarray(s["radii"], dtype=np.float64)
        c_w = c_loc @ R.T + init_pos[i]
        min_floor = min(min_floor, float(np.min(c_w[:, 2] - rad)))
        min_x0 = min(min_x0, float(np.min(c_w[:, 0] - rad)))
        min_x1 = min(min_x1, float(np.min(box_x - (c_w[:, 0] + rad))))
        min_y0 = min(min_y0, float(np.min(c_w[:, 1] - rad)))
        min_y1 = min(min_y1, float(np.min(box_y - (c_w[:, 1] + rad))))

    min_wall = min(min_floor, min_x0, min_x1, min_y0, min_y1)

    # Check pairwise bounding-sphere clearance
    n = len(specs)
    rb = np.array([
        float(np.max(np.linalg.norm(np.asarray(s["centers"], dtype=np.float64), axis=1) + np.asarray(s["radii"], dtype=np.float64)))
        for s in specs
    ])
    diff = init_pos[:, None, :] - init_pos[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    r_sum = rb[:, None] + rb[None, :]
    np.fill_diagonal(dist, np.inf)
    min_pair = float(np.min(dist - r_sum))

    report = {
        "min_floor_clearance_mm": min_floor * 1000.0,
        "min_x0_clearance_mm": min_x0 * 1000.0,
        "min_x1_clearance_mm": min_x1 * 1000.0,
        "min_y0_clearance_mm": min_y0 * 1000.0,
        "min_y1_clearance_mm": min_y1 * 1000.0,
        "min_wall_clearance_mm": min_wall * 1000.0,
        "min_pair_bound_clearance_mm": min_pair * 1000.0,
    }
    assert min_wall > 0.0, f"Initial wall penetration detected! {report}"
    assert min_pair > 0.0, f"Initial pairwise bounding-sphere overlap detected! {report}"
    return report


def write_history_csv(path: str, rows: list, fieldnames: list):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["sphere", "real", "virtual"], required=True)
    parser.add_argument("--clump_npz", default="", help="Path to clumps_*.npz (for real/virtual)")
    parser.add_argument("--real_npz", default="DEM-validation/clumps/real_100/clumps_real.npz",
                        help="Path to real clump npz (for shared initial placement)")
    parser.add_argument("--virtual_npz", default="DEM-validation/clumps/virtual_1000/clumps_virtual.npz",
                        help="Path to virtual clump npz (for shared initial placement)")
    parser.add_argument("--no_shared_placement", action="store_true",
                        help="Disable shared max-r_bound initial placement across groups")
    parser.add_argument("--output_dir", required=True, help="Output directory under DEM-validation/results/...")
    parser.add_argument("--n_particles", type=int, default=1000)
    parser.add_argument("--kn", type=float, default=2.0e5, help="Particle normal/tangential stiffness (N/m)")
    parser.add_argument("--kn_wall", type=float, default=2.0e7, help="Wall normal/tangential stiffness (N/m)")
    parser.add_argument("--mu", type=float, default=0.5, help="Inter-particle and floor friction coefficient")
    parser.add_argument("--mu_side", type=float, default=0.0, help="Side-wall (X=0, Y=0, Y=15mm) friction")
    parser.add_argument("--damp_ratio", type=float, default=0.3, help="Contact viscous damping ratio")
    parser.add_argument("--bg_damp", type=float, default=30.0, help="Quasi-static velocity damping rate (1/s)")
    parser.add_argument("--bg_damp_fall", type=float, default=5.0, help="Light velocity damping rate (1/s) during free fall")
    parser.add_argument("--t_damp_switch", type=float, default=0.55, help="Sim time (s) to switch damping")
    parser.add_argument("--dt", type=float, default=7.5e-7, help="Time step size (s)")
    parser.add_argument("--t_deposit", type=float, default=1.20, help="Max gravity deposition time (s)")
    parser.add_argument("--t_collapse", type=float, default=2.20, help="Max collapse time after wall removal (s)")
    parser.add_argument("--vmax_tol", type=float, default=0.015, help="Convergence max velocity threshold (m/s)")
    parser.add_argument("--ke_tol", type=float, default=5.0e-7, help="Convergence total kinetic energy threshold (J)")
    parser.add_argument("--consec_checks", type=int, default=3, help="Consecutive quiet checkpoints (0.025s each) required")
    parser.add_argument("--cd_freq", type=int, default=20, help="Contact detection update frequency")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark_only", action="store_true", help="Run only 0.01s to verify GPU + export")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    force_model_path = os.path.join(script_dir, "linear_contact_model.cu")

    t_start = time.perf_counter()
    quat_seed = args.seed + 100
    print(f"=== DEM Column Collapse (v2 Audited): group={args.group}, seed={args.seed}, N={args.n_particles} ===")
    print(f"Physics: kn={args.kn:.2e} N/m, kn_wall={args.kn_wall:.2e} N/m, mu={args.mu}, mu_side={args.mu_side}, "
          f"zeta={args.damp_ratio}, bg_damp={args.bg_damp_fall}->{args.bg_damp} s^-1 @ {args.t_damp_switch}s, dt={args.dt:.2e}s")

    specs, r_bounds, d_eqs, volumes, vol_covs = build_particle_specs(
        group=args.group,
        clump_npz=args.clump_npz,
        n_particles=args.n_particles,
        seed=args.seed,
    )
    avg_spheres = float(np.mean([s["n_spheres"] for s in specs]))
    total_spheres = int(np.sum([s["n_spheres"] for s in specs]))
    masses = np.array([s["mass"] for s in specs], dtype=np.float64)
    print(f"Particle specs built: avg_spheres={avg_spheres:.2f}, total_spheres={total_spheres}, "
          f"V_nominal={volumes.sum()*1e6:.4f} cm^3, mean_vol_cov={vol_covs.mean()*100:.2f}%")

    box_x, box_y = 0.015, 0.015
    use_shared = (not args.no_shared_placement) and os.path.exists(args.real_npz) and os.path.exists(args.virtual_npz)
    if use_shared:
        r_bounds_place = compute_shared_placement_r_bounds(
            args.n_particles, args.seed, args.real_npz, args.virtual_npz
        )
    else:
        r_bounds_place = r_bounds.copy()

    init_pos, z_top = generate_non_overlapping_initial_positions(
        r_bounds_place, box_x=box_x, box_y=box_y, seed=args.seed
    )
    init_quat = random_unit_quaternions(args.n_particles, seed=quat_seed)
    clear_report = verify_zero_initial_penetration(specs, init_pos, init_quat, box_x=box_x, box_y=box_y)
    z0_mass_weighted_mm = float(np.sum(masses * init_pos[:, 2]) / np.sum(masses) * 1000.0)
    print(f"Initial placement verified ZERO penetration (shared={use_shared}): "
          f"z_max={z_top*1000:.1f} mm, z0_mass_weighted={z0_mass_weighted_mm:.2f} mm, "
          f"min_wall_clr={clear_report['min_wall_clearance_mm']:.4f} mm, "
          f"min_pair_clr={clear_report['min_pair_bound_clearance_mm']:.4f} mm")

    # Save exact initial state for 100% reproducibility
    np.savez(
        os.path.join(args.output_dir, "initial_state.npz"),
        init_pos=init_pos,
        init_quat_xyzw=init_quat,
        d_eqs=d_eqs,
        volumes=volumes,
        masses=masses,
        r_bounds=r_bounds,
        r_bounds_place=r_bounds_place,
        seed=np.int64(args.seed),
        quat_seed=np.int64(quat_seed),
        shared_placement=np.bool_(use_shared),
    )

    # Configure DEME GPU Solver
    sim = DEME.DEMSolver()
    sim.SetVerbosity("WARNING")
    sim.SetOutputFormat("CSV")
    sim.SetOutputContent(["ABSV", "XYZ", "QUAT", "VEL", "ANG_VEL"])
    sim.SetContactOutputFormat("CSV")
    sim.SetContactOutputContent(["OWNER", "FORCE", "NORMAL", "POINT", "CNT_TYPE"])
    sim.EnableContactWildcardOutput()
    sim.SetErrorOutVelocity(50.0)
    sim.SetGravitationalAcceleration([0.0, 0.0, -9.8])
    sim.SetInitTimeStep(args.dt)
    sim.SetCDUpdateFreq(args.cd_freq)
    sim.SetExpandSafetyMultiplier(1.2)
    sim.SetExpandSafetyAdder(0.00025)
    sim.DisableJitifyClumpTemplates()

    # Load exact Wei et al. (2018) linear contact model with exact mechanical wildcard outputs
    fm = sim.DefineContactForceModel(open(force_model_path, "r", encoding="utf-8").read())
    fm.SetMustHaveMatProp({"kn", "ks"})
    fm.SetMustPairwiseMatProp({"mu", "damp_ratio"})
    fm.SetPerContactWildcards({
        "delta_tan_x", "delta_tan_y", "delta_tan_z",
        "fn_e_out", "fn_d_out", "ft_mag_out", "is_sliding_out", "overlap_out",
    })

    mat_p = sim.LoadMaterial({"kn": args.kn, "ks": args.kn, "mu": args.mu, "damp_ratio": args.damp_ratio})
    mat_floor = sim.LoadMaterial({"kn": args.kn_wall, "ks": args.kn_wall, "mu": args.mu, "damp_ratio": args.damp_ratio})
    mat_side = sim.LoadMaterial({"kn": args.kn_wall, "ks": args.kn_wall, "mu": args.mu_side, "damp_ratio": args.damp_ratio})

    sim.SetMaterialPropertyPair("mu", mat_p, mat_p, args.mu)
    sim.SetMaterialPropertyPair("damp_ratio", mat_p, mat_p, args.damp_ratio)
    sim.SetMaterialPropertyPair("mu", mat_p, mat_floor, args.mu)
    sim.SetMaterialPropertyPair("damp_ratio", mat_p, mat_floor, args.damp_ratio)
    sim.SetMaterialPropertyPair("mu", mat_p, mat_side, args.mu_side)
    sim.SetMaterialPropertyPair("damp_ratio", mat_p, mat_side, args.damp_ratio)
    sim.SetMaterialPropertyPair("mu", mat_floor, mat_side, 0.0)
    sim.SetMaterialPropertyPair("damp_ratio", mat_floor, mat_side, args.damp_ratio)

    # Load clump templates and add clumps BEFORE analytical walls so clump ownerIDs are 0..N-1
    templates = []
    for s in specs:
        t = sim.LoadClumpType(s["mass"], s["moi"], s["radii"], s["centers"], mat_p)
        templates.append(t)

    batch = sim.AddClumps(templates, init_pos.tolist())
    batch.SetFamily(0)
    tracker = sim.Track(batch)
    moi_arr = np.array([s["moi"] for s in specs], dtype=np.float64)
    sub_owner_idx, sub_local_idx, sub_r_loc = build_subsphere_kinematics_arrays(specs)

    # Clean any stale convergence check CSVs from earlier runs
    for p_tag in ("dep", "col"):
        for k_chk in (1, 2, 3):
            old_chk = os.path.join(args.output_dir, f"{p_tag}_conv_check_{k_chk}.csv")
            if os.path.exists(old_chk):
                os.remove(old_chk)

    # Analytical walls
    bc_floor = sim.AddBCPlane([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], mat_floor)
    bc_floor.SetFamily(10)
    bc_left = sim.AddBCPlane([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], mat_side)
    bc_left.SetFamily(11)
    bc_y0 = sim.AddBCPlane([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], mat_side)
    bc_y0.SetFamily(12)
    bc_y1 = sim.AddBCPlane([0.0, box_y, 0.0], [0.0, -1.0, 0.0], mat_side)
    bc_y1.SetFamily(12)
    bc_gate = sim.AddBCPlane([box_x, 0.0, 0.0], [-1.0, 0.0, 0.0], mat_side)
    bc_gate.SetFamily(20)
    bc_far = sim.AddBCPlane([0.45, 0.0, 0.0], [-1.0, 0.0, 0.0], mat_side)
    bc_far.SetFamily(13)

    for wall_fam in (10, 11, 12, 13, 20):
        sim.SetFamilyFixed(wall_fam)

    # Smooth two-stage velocity damping: light during free fall, quasi-static during settling & collapse
    if args.bg_damp > 0.0:
        c_fall = float(args.bg_damp_fall)
        c_qs = float(args.bg_damp)
        t_sw = float(args.t_damp_switch)
        expr = f"((t < {t_sw}f) ? -{c_fall}f : -{c_qs}f)"
        sim.AddFamilyPrescribedAcc(0, f"{expr} * vX", f"{expr} * vY", f"{expr} * vZ")
        sim.AddFamilyPrescribedAngAcc(0, f"{expr} * omgBarX", f"{expr} * omgBarY", f"{expr} * omgBarZ")

    # Inspectors for total kinetic energy (trans + rot), max sub-sphere speed, max Z
    insp_ke = sim.CreateInspector("clump_kinetic_energy")
    insp_vmax = sim.CreateInspector("clump_max_absv")
    insp_zmax = sim.CreateInspector("clump_max_z")

    z_dom = max(0.75, z_top + 0.05)
    sim.InstructBoxDomainDimension([-0.005, 0.46], [-0.005, box_y + 0.005], [-0.005, z_dom])
    sim.InstructBoxDomainBoundingBC("none", mat_side)
    all_r = np.concatenate([s["radii"] for s in specs])
    bin_size = float(np.clip(2.2 * np.median(all_r), 0.0008, 0.003))
    sim.SetInitBinSize(bin_size)

    sim.Initialize()
    sim.SetOwnerOriQ(0, init_quat.tolist())
    # Export initial clump snapshot right after orientation assignment
    sim.WriteClumpFile(os.path.join(args.output_dir, "initial_clumps.csv"))

    t_init = time.perf_counter() - t_start
    print(f"DEME initialized on GPU in {t_init:.2f}s (bin_size={bin_size*1000:.2f} mm, z_dom={z_dom*1000:.1f} mm)")

    if args.benchmark_only:
        t_b0 = time.perf_counter()
        sim.DoDynamicsThenSync(0.01)
        t_b1 = time.perf_counter() - t_b0
        kin = compute_exact_kinematics(tracker, masses, moi_arr, sub_owner_idx, sub_local_idx, sub_r_loc, args.vmax_tol)
        sim.WriteClumpFile(os.path.join(args.output_dir, "bench_clumps.csv"))
        sim.WriteContactFile(os.path.join(args.output_dir, "bench_contacts.csv"))
        print(f"BENCHMARK: 0.01s ({int(0.01/args.dt)} steps) took {t_b1:.2f}s")
        print(f"  vmax_true={kin['vmax_true_mps']*1000:.4f} mm/s (clump={kin['vmax_clump_id']}, sub={kin['vmax_subsphere_id']}), "
              f"vmax_deme={insp_vmax.GetValue()*1000:.4f} mm/s, "
              f"KE_true={kin['ke_true_J']:.6e} J, KE_deme={insp_ke.GetValue():.6e} J")
        return

    # ==========================================
    # PHASE A: Gravity Deposition to Strict Multi-Checkpoint Equilibrium
    # ==========================================
    print("\n--- Phase A: Gravity Deposition ---")
    dep_rows = []
    chunk = 0.025
    t_sim = 0.0
    t_a0 = time.perf_counter()
    dep_converged = False
    dep_consec = 0
    while t_sim < args.t_deposit - 1e-9:
        step_t = min(chunk, args.t_deposit - t_sim)
        sim.DoDynamicsThenSync(step_t)
        t_sim += step_t
        kin = compute_exact_kinematics(tracker, masses, moi_arr, sub_owner_idx, sub_local_idx, sub_r_loc, args.vmax_tol)
        vmax = kin["vmax_true_mps"]
        ke = kin["ke_true_J"]
        vmax_deme = float(insp_vmax.GetValue())
        ke_deme = float(insp_ke.GetValue())
        zmax = float(insp_zmax.GetValue())
        avg_c = float(sim.GetAvgSphContacts())
        wall_s = time.perf_counter() - t_a0

        is_quiet = (t_sim >= args.t_damp_switch + 0.10) and (vmax < args.vmax_tol) and (ke < args.ke_tol)
        dep_consec = (dep_consec + 1) if is_quiet else 0
        if is_quiet and dep_consec <= args.consec_checks:
            sim.WriteClumpFile(os.path.join(args.output_dir, f"dep_conv_check_{dep_consec}.csv"))

        dep_rows.append({
            "t_s": round(t_sim, 6),
            "wall_s": round(wall_s, 3),
            "vmax_mps": vmax,
            "vmax_clump_id": kin["vmax_clump_id"],
            "vmax_subsphere_id": kin["vmax_subsphere_id"],
            "n_subspheres_over_tol": kin["n_subspheres_over_tol"],
            "vmax_deme_buggy_mps": vmax_deme,
            "ke_J": ke,
            "ke_deme_J": ke_deme,
            "zmax_mm": zmax * 1000.0,
            "avg_sph_contacts": avg_c,
            "quiet_consec": dep_consec,
        })
        print(
            f"  [Dep] t={t_sim:5.3f}s | wall={wall_s:5.1f}s | "
            f"vmax_true={vmax*1000:6.2f} mm/s (c{kin['vmax_clump_id']}:s{kin['vmax_subsphere_id']}) | "
            f"KE={ke:.2e} J | z_max={zmax*1000:5.1f} mm | avg_cnt={avg_c:.2f} | ok={dep_consec}/{args.consec_checks}",
            flush=True,
        )
        if dep_consec >= args.consec_checks:
            dep_converged = True
            print(f"  -> Deposition CONVERGED ({args.consec_checks} consecutive checkpoints, exact kinematics) at t={t_sim:.3f}s!")
            break

    if not dep_converged:
        print(f"  -> WARNING: Deposition reached max time t={t_sim:.3f}s without meeting convergence criteria!")
        for k_chk in (1, 2, 3):
            old_chk = os.path.join(args.output_dir, f"dep_conv_check_{k_chk}.csv")
            if os.path.exists(old_chk):
                os.remove(old_chk)

    write_history_csv(
        os.path.join(args.output_dir, "deposition_history.csv"),
        dep_rows,
        ["t_s", "wall_s", "vmax_mps", "vmax_clump_id", "vmax_subsphere_id", "n_subspheres_over_tol",
         "vmax_deme_buggy_mps", "ke_J", "ke_deme_J", "zmax_mm", "avg_sph_contacts", "quiet_consec"],
    )
    dep_clump_csv = os.path.join(args.output_dir, "deposited_clumps.csv")
    dep_contact_csv = os.path.join(args.output_dir, "deposited_contacts.csv")
    sim.WriteClumpFile(dep_clump_csv)
    sim.WriteContactFile(dep_contact_csv)

    df_dep = pd.read_csv(dep_clump_csv)
    z_dep = df_dep["Z"].values
    h0_max = float(np.max(z_dep + 0.5 * d_eqs))
    h0_p98 = float(np.percentile(z_dep, 98) + 0.5 * np.mean(d_eqs))
    v_solid = float(volumes.sum())
    n0_full = 1.0 - v_solid / (box_x * box_y * h0_p98)
    print(f"Deposited column: H0_p98={h0_p98*1000:.2f} mm (H0_max={h0_max*1000:.2f} mm), n0_full_nom={n0_full:.4f}")

    # ==========================================
    # PHASE B: Instantaneous Right-Wall Removal & Collapse to Strict Equilibrium
    # ==========================================
    print("\n--- Phase B: Instantaneous Wall Removal & Granular Collapse ---")
    sim.DisableContactBetweenFamilies(0, 20)
    col_rows = []
    t_col = 0.0
    t_b0 = time.perf_counter()
    col_converged = False
    col_consec = 0
    prev_zmax_mm = None
    while t_col < args.t_collapse - 1e-9:
        step_t = min(chunk, args.t_collapse - t_col)
        sim.DoDynamicsThenSync(step_t)
        t_col += step_t
        kin = compute_exact_kinematics(tracker, masses, moi_arr, sub_owner_idx, sub_local_idx, sub_r_loc, args.vmax_tol)
        vmax = kin["vmax_true_mps"]
        ke = kin["ke_true_J"]
        vmax_deme = float(insp_vmax.GetValue())
        ke_deme = float(insp_ke.GetValue())
        zmax = float(insp_zmax.GetValue())
        zmax_mm = zmax * 1000.0
        dzmax_mm = 0.0 if prev_zmax_mm is None else abs(zmax_mm - prev_zmax_mm)
        prev_zmax_mm = zmax_mm
        avg_c = float(sim.GetAvgSphContacts())
        wall_s = time.perf_counter() - t_b0

        # Require t_col >= 0.30s, exact unified-frame vmax < tol, exact total KE < tol, dzmax < 0.05 mm
        is_quiet = (t_col >= 0.30) and (vmax < args.vmax_tol) and (ke < args.ke_tol) and (dzmax_mm < 0.05)
        col_consec = (col_consec + 1) if is_quiet else 0
        if is_quiet and col_consec <= args.consec_checks:
            sim.WriteClumpFile(os.path.join(args.output_dir, f"col_conv_check_{col_consec}.csv"))

        col_rows.append({
            "t_col_s": round(t_col, 6),
            "wall_s": round(wall_s, 3),
            "vmax_mps": vmax,
            "vmax_clump_id": kin["vmax_clump_id"],
            "vmax_subsphere_id": kin["vmax_subsphere_id"],
            "n_subspheres_over_tol": kin["n_subspheres_over_tol"],
            "vmax_deme_buggy_mps": vmax_deme,
            "ke_J": ke,
            "ke_deme_J": ke_deme,
            "zmax_mm": zmax_mm,
            "dzmax_mm": dzmax_mm,
            "avg_sph_contacts": avg_c,
            "quiet_consec": col_consec,
        })
        print(
            f"  [Col] t={t_col:5.3f}s | wall={wall_s:5.1f}s | "
            f"vmax_true={vmax*1000:6.2f} mm/s (c{kin['vmax_clump_id']}:s{kin['vmax_subsphere_id']}) | "
            f"KE={ke:.2e} J | z_max={zmax_mm:5.1f} mm | avg_cnt={avg_c:.2f} | ok={col_consec}/{args.consec_checks}",
            flush=True,
        )
        if col_consec >= args.consec_checks:
            col_converged = True
            print(f"  -> Collapse CONVERGED ({args.consec_checks} consecutive checkpoints, exact kinematics) at t_col={t_col:.3f}s!")
            break

    if not col_converged:
        print(f"  -> WARNING: Collapse reached max time t_col={t_col:.3f}s without meeting convergence criteria!")
        for k_chk in (1, 2, 3):
            old_chk = os.path.join(args.output_dir, f"col_conv_check_{k_chk}.csv")
            if os.path.exists(old_chk):
                os.remove(old_chk)

    write_history_csv(
        os.path.join(args.output_dir, "collapse_history.csv"),
        col_rows,
        ["t_col_s", "wall_s", "vmax_mps", "vmax_clump_id", "vmax_subsphere_id", "n_subspheres_over_tol",
         "vmax_deme_buggy_mps", "ke_J", "ke_deme_J", "zmax_mm", "dzmax_mm", "avg_sph_contacts", "quiet_consec"],
    )
    final_clump_csv = os.path.join(args.output_dir, "collapsed_clumps.csv")
    final_contact_csv = os.path.join(args.output_dir, "collapsed_contacts.csv")
    sim.WriteClumpFile(final_clump_csv)
    sim.WriteContactFile(final_contact_csv)

    # Save exact per-particle metadata & moi for independent KE & true-subsphere analysis
    np.savez(
        os.path.join(args.output_dir, "particle_meta.npz"),
        d_eqs=d_eqs,
        volumes=volumes,
        masses=masses,
        vol_coverages=vol_covs,
        moi=np.array([s["moi"] for s in specs], dtype=np.float64),
        r_bounds=r_bounds,
        r_bounds_place=r_bounds_place,
        n_spheres=np.array([s["n_spheres"] for s in specs], dtype=np.int32),
        template_ids=np.array([s["template_id"] for s in specs], dtype=np.int32),
        seed=np.int64(args.seed),
        quat_seed=np.int64(quat_seed),
    )

    dep_last = dep_rows[-1]
    col_last = col_rows[-1]
    summary = {
        "group": args.group,
        "seed": args.seed,
        "quat_seed": quat_seed,
        "shared_initial_placement": use_shared,
        "n_particles": args.n_particles,
        "avg_spheres_per_clump": avg_spheres,
        "total_spheres": total_spheres,
        "mean_template_vol_coverage": float(vol_covs.mean()),
        "kn": args.kn,
        "kn_wall": args.kn_wall,
        "mu": args.mu,
        "mu_side": args.mu_side,
        "damp_ratio": args.damp_ratio,
        "bg_damp_fall": args.bg_damp_fall,
        "bg_damp": args.bg_damp,
        "t_damp_switch": args.t_damp_switch,
        "dt": args.dt,
        "vmax_tol_mps": args.vmax_tol,
        "ke_tol_J": args.ke_tol,
        "consec_checks_required": args.consec_checks,
        "z0_mass_weighted_mm": z0_mass_weighted_mm,
        "z0_max_mm": z_top * 1000.0,
        "initial_clearance": clear_report,
        "t_deposit_used": t_sim,
        "t_deposit_max": args.t_deposit,
        "deposit_converged": dep_converged,
        "deposit_stop_reason": "converged" if dep_converged else "max_time_reached",
        "deposit_final_vmax_mps": dep_last["vmax_mps"],
        "deposit_final_vmax_clump_id": dep_last["vmax_clump_id"],
        "deposit_final_vmax_subsphere_id": dep_last["vmax_subsphere_id"],
        "deposit_final_ke_J": dep_last["ke_J"],
        "t_collapse_used": t_col,
        "t_collapse_max": args.t_collapse,
        "collapse_converged": col_converged,
        "collapse_stop_reason": "converged" if col_converged else "max_time_reached",
        "collapse_final_vmax_mps": col_last["vmax_mps"],
        "collapse_final_vmax_clump_id": col_last["vmax_clump_id"],
        "collapse_final_vmax_subsphere_id": col_last["vmax_subsphere_id"],
        "collapse_final_ke_J": col_last["ke_J"],
        "kinematics_formula": "v + R(omega_local x r_local) via DEME.Tracker",
        "H0_p98_mm": h0_p98 * 1000.0,
        "H0_max_mm": h0_max * 1000.0,
        "porosity_n0_full_nominal": n0_full,
        "wall_time_total_s": time.perf_counter() - t_start,
    }
    with open(os.path.join(args.output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nCompleted {args.group} (seed={args.seed}) in {summary['wall_time_total_s']:.1f}s | "
          f"dep={summary['deposit_stop_reason']} ({t_sim:.3f}s), col={summary['collapse_stop_reason']} ({t_col:.3f}s)")


if __name__ == "__main__":
    main()
