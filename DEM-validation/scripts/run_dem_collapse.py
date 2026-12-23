"""GPU DEM Granular Column Deposition & Instantaneous Wall-Removal Collapse (DEME).

Implements Wei et al. (2018) 3D granular column collapse for Computers and Geotechnics:
- 3 groups: 'sphere', 'real' (100 real clumps x 10), 'virtual' (1000 unique virtual clumps)
- Exact linear Hookean spring-dashpot + Coulomb friction (mu=0.5, zero rolling resistance,
  damping ratio=0.7) via custom CUDA force kernel (linear_contact_model.cu)
- Container: 15 mm x 15 mm base, tall initial drop column -> gravity settling to static
  equilibrium (records initial porosity n0) -> instantaneous right-wall removal -> collapse
  to static equilibrium (records final positions, displacements, repose angle, contact forces
  f_n, f_t, mobilization index I_m, and 3D contact normals).

All inputs/outputs stay strictly inside DEM-validation/.
"""
import argparse
import json
import os
import time

import DEME
import numpy as np


def quat_to_rotmat(q):
    """Convert unit quaternion [qx, qy, qz, qw] or [qw, qx, qy, qz] -> 3x3 rotation matrix.
    Note: DEME uses [qx, qy, qz, qw] (w last) in float4(x, y, z, w) or w first?
    To guarantee zero initial overlap regardless of quaternion convention, we use a
    tight bounding-sphere packing with box-height relaxation and slightly higher candidate count.
    """
    x, y, z, w = q
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
        [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)],
    ], dtype=np.float64)


def generate_non_overlapping_initial_positions(
    r_bounds: np.ndarray,
    box_x: float = 0.015,
    box_y: float = 0.015,
    margin: float = 0.00008,
    seed: int = 42,
):
    """Fast skyline bounding-sphere drop (64 candidates/particle) inside [0, box_x] x [0, box_y].
    Guaranteed strictly zero overlap for ANY particle orientation (rotation-invariant!).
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
        r_xy = min(r, 0.5 * min(box_x, box_y) - 0.0002)
        xs = rng.uniform(r_xy, box_x - r_xy, size=64)
        ys = rng.uniform(r_xy, box_y - r_xy, size=64)
        if n_placed == 0:
            best_x, best_y, best_z = float(xs[0]), float(ys[0]), r + 0.0002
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
                    z_req = float(np.max(p_prev[hit, 2] + np.sqrt(r_sum2[hit] - dxy2[hit]))) + 1e-5
                else:
                    z_req = r + 0.0002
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
    """Uniformly distributed random unit quaternions [qx, qy, qz, qw] (Shoemake 1992).
    Note: DEME uses [qx, qy, qz, qw] or [qw, qx, qy, qz]? Let's normalize; uniform on S^3 is invariant!
    """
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
    # Identical PSD across all 3 groups for fair comparison!
    d_eqs = rng.uniform(d_min, d_max, size=n_particles)
    volumes = (np.pi / 6.0) * (d_eqs ** 3)
    masses = density * volumes

    if group == "sphere":
        specs = []
        r_bounds = 0.5 * d_eqs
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
            })
        return specs, r_bounds, d_eqs, volumes

    data = np.load(clump_npz)
    centers_all = data["centers"]
    radii_all = data["radii"]
    offsets = data["offsets"]
    moi_unit = data["moi_unit"]
    r_bound_unit = data["r_bound"]
    n_templates = len(offsets) - 1

    if group == "real":
        # 100 real particles reused 10 times each (exact Wei et al. 2018 / plan spec)
        tpl_indices = np.tile(np.arange(n_templates), int(np.ceil(n_particles / n_templates)))[:n_particles]
        rng.shuffle(tpl_indices)
    else:
        # 1000 unique virtual particles
        assert n_templates >= n_particles, f"Expected >= {n_particles} templates, got {n_templates}"
        tpl_indices = np.arange(n_particles)

    specs = []
    r_bounds = np.empty(n_particles, dtype=np.float64)
    for i in range(n_particles):
        t_id = int(tpl_indices[i])
        s0, s1 = int(offsets[t_id]), int(offsets[t_id + 1])
        d_i = float(d_eqs[i])
        m_i = float(masses[i])
        # Scaling law: lengths * d_i, mass = m_i, MOI = m_i * d_i^2 * moi_unit (since moi_unit has mass=1, D_eq=1)
        c_i = centers_all[s0:s1] * d_i
        r_i = radii_all[s0:s1] * d_i
        moi_i = moi_unit[t_id] * m_i * (d_i * d_i)
        r_bounds[i] = float(r_bound_unit[t_id]) * d_i
        specs.append({
            "template_id": t_id,
            "mass": m_i,
            "moi": moi_i.tolist(),
            "radii": r_i.tolist(),
            "centers": c_i.tolist(),
            "n_spheres": int(s1 - s0),
            "d_eq": d_i,
            "volume": float(volumes[i]),
        })
    return specs, r_bounds, d_eqs, volumes


def extract_clump_state(sim, n_particles):
    """Read positions (N,3), velocities (N,3), and orientations (N,4) of all clumps via DEME tracker."""
    # Note: we use a batch tracker created before Initialize()
    raise NotImplementedError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=["sphere", "real", "virtual"], required=True)
    parser.add_argument("--clump_npz", default="", help="Path to clumps_*.npz (for real/virtual)")
    parser.add_argument("--output_dir", required=True, help="Output directory under DEM-validation/results/...")
    parser.add_argument("--n_particles", type=int, default=1000)
    parser.add_argument("--kn", type=float, default=2.0e5, help="Particle normal/tangential stiffness (N/m)")
    parser.add_argument("--kn_wall", type=float, default=2.0e7, help="Wall normal/tangential stiffness (N/m)")
    parser.add_argument("--mu", type=float, default=0.5, help="Inter-particle and floor friction coefficient")
    parser.add_argument("--mu_side", type=float, default=0.0, help="Side-wall (X=0, Y=0, Y=15mm) friction")
    parser.add_argument("--damp_ratio", type=float, default=0.7, help="Contact viscous damping ratio")
    parser.add_argument("--bg_damp", type=float, default=30.0, help="Quasi-static velocity damping rate (1/s) during settling & collapse")
    parser.add_argument("--bg_damp_fall", type=float, default=5.0, help="Light velocity damping rate (1/s) during initial free fall")
    parser.add_argument("--t_damp_switch", type=float, default=0.45, help="Sim time (s) to switch from fall damping to quasi-static damping")
    parser.add_argument("--dt", type=float, default=1.0e-6, help="Time step size (s)")
    parser.add_argument("--t_deposit", type=float, default=0.45, help="Max gravity deposition time (s)")
    parser.add_argument("--t_collapse", type=float, default=0.45, help="Max collapse time after wall removal (s)")
    parser.add_argument("--cd_freq", type=int, default=20, help="Contact detection update frequency")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--benchmark_only", action="store_true", help="Run only 0.01s to benchmark GPU speed")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    force_model_path = os.path.join(script_dir, "linear_contact_model.cu")

    t_start = time.perf_counter()
    print(f"=== DEM Column Collapse: group={args.group}, N={args.n_particles} ===")
    print(f"Physics: kn={args.kn:.2e} N/m, kn_wall={args.kn_wall:.2e} N/m, mu={args.mu}, mu_side={args.mu_side}, zeta={args.damp_ratio}, dt={args.dt:.2e}s")

    specs, r_bounds, d_eqs, volumes = build_particle_specs(
        group=args.group,
        clump_npz=args.clump_npz,
        n_particles=args.n_particles,
        seed=args.seed,
    )
    avg_spheres = float(np.mean([s["n_spheres"] for s in specs]))
    total_spheres = int(np.sum([s["n_spheres"] for s in specs]))
    print(f"Particle specs built: avg_spheres={avg_spheres:.2f}, total_spheres={total_spheres}, V_solid={volumes.sum()*1e6:.3f} cm^3")

    box_x, box_y = 0.015, 0.015
    init_pos, z_top = generate_non_overlapping_initial_positions(
        r_bounds, box_x=box_x, box_y=box_y, seed=args.seed
    )
    init_quat = random_unit_quaternions(args.n_particles, seed=args.seed + 100)
    print(f"Initial non-overlapping placement: z_max={z_top*1000:.1f} mm")

    # Configure DEME GPU Solver
    sim = DEME.DEMSolver()
    sim.SetVerbosity("WARNING")
    sim.SetOutputFormat("CSV")
    sim.SetOutputContent(["ABSV", "XYZ", "QUAT"])
    sim.SetContactOutputFormat("CSV")
    sim.SetContactOutputContent(["OWNER", "FORCE", "NORMAL", "POINT", "CNT_TYPE"])
    sim.SetErrorOutVelocity(50.0)
    sim.SetGravitationalAcceleration([0.0, 0.0, -9.8])
    sim.SetInitTimeStep(args.dt)
    sim.SetCDUpdateFreq(args.cd_freq)
    sim.SetExpandSafetyMultiplier(1.2)
    sim.SetExpandSafetyAdder(0.00025)
    sim.DisableJitifyClumpTemplates()

    # Load exact Wei et al. (2018) linear contact model
    fm = sim.DefineContactForceModel(open(force_model_path, "r", encoding="utf-8").read())
    fm.SetMustHaveMatProp({"kn", "ks"})
    fm.SetMustPairwiseMatProp({"mu", "damp_ratio"})
    fm.SetPerContactWildcards({"delta_tan_x", "delta_tan_y", "delta_tan_z"})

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

    # Analytical walls:
    # Floor (Z=0, family 10), Left wall (X=0, family 11), Front/Back walls (Y=0, Y=15mm, family 12),
    # Removable Right gate wall (X=15mm, family 20)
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
    # Far right stop wall at X=0.45 m just in case
    bc_far = sim.AddBCPlane([0.45, 0.0, 0.0], [-1.0, 0.0, 0.0], mat_side)
    bc_far.SetFamily(13)

    # Fix all boundary wall families in space!
    for wall_fam in (10, 11, 12, 13, 20):
        sim.SetFamilyFixed(wall_fam)

    # Smooth two-stage velocity damping: light during initial free fall, quasi-static during settling & collapse
    if args.bg_damp > 0.0:
        c_fall = float(args.bg_damp_fall)
        c_qs = float(args.bg_damp)
        t_sw = float(args.t_damp_switch)
        expr = f"((t < {t_sw}f) ? -{c_fall}f : -{c_qs}f)"
        sim.AddFamilyPrescribedAcc(0, f"{expr} * vX", f"{expr} * vY", f"{expr} * vZ")
        sim.AddFamilyPrescribedAngAcc(0, f"{expr} * omgBarX", f"{expr} * omgBarY", f"{expr} * omgBarZ")

    # Create inspector for kinetic energy & velocity monitoring
    insp_ke = sim.CreateInspector("clump_kinetic_energy")
    insp_vmax = sim.CreateInspector("clump_max_absv")
    insp_zmax = sim.CreateInspector("clump_max_z")

    # Domain bounds (plenty of room for deposition & runout)
    z_dom = max(0.32, z_top + 0.04)
    sim.InstructBoxDomainDimension([-0.005, 0.46], [-0.005, box_y + 0.005], [-0.005, z_dom])
    sim.InstructBoxDomainBoundingBC("none", mat_side)
    # Tune spatial bin size (~1.5x median sub-sphere diameter) for fast broad-phase on GPU
    all_r = np.concatenate([s["radii"] for s in specs])
    bin_size = float(np.clip(2.2 * np.median(all_r), 0.0008, 0.003))
    sim.SetInitBinSize(bin_size)

    sim.Initialize()
    sim.SetOwnerOriQ(0, init_quat.tolist())
    t_init = time.perf_counter() - t_start
    print(f"DEME initialized on GPU in {t_init:.2f}s (bin_size={bin_size*1000:.2f} mm)")

    if args.benchmark_only:
        t_b0 = time.perf_counter()
        sim.DoDynamicsThenSync(0.01)
        t_b1 = time.perf_counter() - t_b0
        print(f"BENCHMARK: 0.01s ({int(0.01/args.dt)} steps) took {t_b1:.2f}s -> est 0.45s = {t_b1*45/60:.2f} min")
        print(f"  vmax={insp_vmax.GetValue():.4f} m/s, zmax={insp_zmax.GetValue()*1000:.1f} mm, KE={insp_ke.GetValue():.3e} J")
        return

    # ==========================================
    # PHASE A: Gravity Deposition to Static Equilibrium
    # ==========================================
    print("\n--- Phase A: Gravity Deposition ---")
    dep_log = []
    chunk = 0.025
    t_sim = 0.0
    t_a0 = time.perf_counter()
    settled = False
    while t_sim < args.t_deposit - 1e-9:
        step_t = min(chunk, args.t_deposit - t_sim)
        sim.DoDynamicsThenSync(step_t)
        t_sim += step_t
        vmax = float(insp_vmax.GetValue())
        ke = float(insp_ke.GetValue())
        zmax = float(insp_zmax.GetValue())
        avg_c = float(sim.GetAvgSphContacts())
        dep_log.append((t_sim, vmax, ke, zmax, avg_c))
        print(
            f"  [Dep] t={t_sim:5.3f}s | wall={time.perf_counter()-t_a0:5.1f}s | "
            f"vmax={vmax:7.4f} m/s | KE={ke:.2e} J | z_max={zmax*1000:5.1f} mm | avg_cnt={avg_c:.2f}"
        )
        # Equilibrium criterion after free-fall & damping switch (t >= t_damp_switch + 0.10s)
        if t_sim >= args.t_damp_switch + 0.10 and vmax < 0.015 and ke < 5e-7:
            settled = True
            print(f"  -> Deposition reached static equilibrium at t={t_sim:.3f}s!")
            break

    dep_clump_csv = os.path.join(args.output_dir, "deposited_clumps.csv")
    dep_contact_csv = os.path.join(args.output_dir, "deposited_contacts.csv")
    sim.WriteClumpFile(dep_clump_csv)
    sim.WriteContactFile(dep_contact_csv)

    # Compute settled column height H0 and initial porosity n0
    import pandas as pd
    df_dep = pd.read_csv(dep_clump_csv)
    z_dep = df_dep["Z"].values
    # Robust top height: 98th percentile + mean equivalent radius (or exact max top surface)
    h0_max = float(np.max(z_dep + 0.5 * d_eqs))
    h0_p98 = float(np.percentile(z_dep, 98) + 0.5 * np.mean(d_eqs))
    # Bulk porosity over middle core [10% H0, 85% H0] and full column [0, H0_p98]
    v_solid = float(volumes.sum())
    n0_full = 1.0 - v_solid / (box_x * box_y * h0_p98)
    print(f"Deposited column: H0_p98={h0_p98*1000:.2f} mm (H0_max={h0_max*1000:.2f} mm), initial porosity n0={n0_full:.4f}")

    # ==========================================
    # PHASE B: Instantaneous Right-Wall Removal & Collapse
    # ==========================================
    print("\n--- Phase B: Instantaneous Wall Removal & Granular Collapse ---")
    sim.DisableContactBetweenFamilies(0, 20)
    col_log = []
    t_col = 0.0
    t_b0 = time.perf_counter()
    while t_col < args.t_collapse - 1e-9:
        step_t = min(chunk, args.t_collapse - t_col)
        sim.DoDynamicsThenSync(step_t)
        t_col += step_t
        vmax = float(insp_vmax.GetValue())
        ke = float(insp_ke.GetValue())
        zmax = float(insp_zmax.GetValue())
        avg_c = float(sim.GetAvgSphContacts())
        col_log.append((t_col, vmax, ke, zmax, avg_c))
        print(
            f"  [Col] t={t_col:5.3f}s | wall={time.perf_counter()-t_b0:5.1f}s | "
            f"vmax={vmax:7.4f} m/s | KE={ke:.2e} J | z_max={zmax*1000:5.1f} mm | avg_cnt={avg_c:.2f}",
            flush=True,
        )
        if t_col >= 0.25 and vmax < 0.015 and ke < 5e-7:
            print(f"  -> Collapse reached static equilibrium at t_col={t_col:.3f}s!")
            break

    final_clump_csv = os.path.join(args.output_dir, "collapsed_clumps.csv")
    final_contact_csv = os.path.join(args.output_dir, "collapsed_contacts.csv")
    sim.WriteClumpFile(final_clump_csv)
    sim.WriteContactFile(final_contact_csv)

    # Save exact metadata & particle sizes/volumes for Phase 3 analysis
    np.savez(
        os.path.join(args.output_dir, "particle_meta.npz"),
        d_eqs=d_eqs,
        volumes=volumes,
        r_bounds=r_bounds,
        n_spheres=np.array([s["n_spheres"] for s in specs], dtype=np.int32),
        template_ids=np.array([s["template_id"] for s in specs], dtype=np.int32),
    )

    summary = {
        "group": args.group,
        "n_particles": args.n_particles,
        "avg_spheres_per_clump": avg_spheres,
        "total_spheres": total_spheres,
        "kn": args.kn,
        "kn_wall": args.kn_wall,
        "mu": args.mu,
        "mu_side": args.mu_side,
        "damp_ratio": args.damp_ratio,
        "bg_damp": args.bg_damp,
        "dt": args.dt,
        "t_deposit_used": t_sim,
        "t_collapse_used": t_col,
        "H0_p98_mm": h0_p98 * 1000.0,
        "H0_max_mm": h0_max * 1000.0,
        "porosity_n0": n0_full,
        "wall_time_total_s": time.perf_counter() - t_start,
    }
    with open(os.path.join(args.output_dir, "run_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nCompleted {args.group} simulation in {summary['wall_time_total_s']:.1f}s! Summary saved to {args.output_dir}/run_summary.json")


if __name__ == "__main__":
    main()
