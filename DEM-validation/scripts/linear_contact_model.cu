// Exact PFC3D-Equivalent Linear Contact Model (Wei et al. 2018)
// - Series linear normal & tangential stiffness: k* = kA * kB / (kA + kB)
// - Normal elastic force f_n^e = k_n* * delta; repulsive-only normal dashpot f_n^d = -c_n * v_n
// - Tangential elastic spring f_t^e = -k_s* * delta_tan clamped strictly to Coulomb cone |f_t^e| <= mu * f_n^e
// - Zero rolling resistance (pure geometric shape interlocking)
// - Exports exact per-contact wildcards (fn_e_out, fn_d_out, ft_mag_out, is_sliding_out, overlap_out)
//   so post-processing computes exact elastic friction mobilization I_m = |f_t^e| / (mu * f_n^e)
//   without damping-induced >1 artifacts.
if (overlapDepth > 0.f) {
    const float kn_A = kn[bodyAMatType];
    const float kn_B = kn[bodyBMatType];
    const float ks_A = ks[bodyAMatType];
    const float ks_B = ks[bodyBMatType];
    const float kn_eff = (kn_A * kn_B) / fmaxf(kn_A + kn_B, 1e-12f);
    const float ks_eff = (ks_A * ks_B) / fmaxf(ks_A + ks_B, 1e-12f);

    const float mu_cnt = mu[bodyAMatType][bodyBMatType];
    const float zeta_cnt = damp_ratio[bodyAMatType][bodyBMatType];

    // Relative velocity at contact point in global frame
    float3 rotVelCPA = cross(ARotVel, locCPA);
    float3 rotVelCPB = cross(BRotVel, locCPB);
    applyOriQToVector3(rotVelCPA, AOriQ);
    applyOriQToVector3(rotVelCPB, BOriQ);

    const float3 velB2A = (ALinVel + rotVelCPA) - (BLinVel + rotVelCPB);
    const float vn = dot(velB2A, B2A);
    const float3 vrel_tan = velB2A - vn * B2A;

    // Effective mass (overflow-safe for fixed analytical walls)
    const float inv_mA = (AOwnerMass > 1e-20f) ? (1.f / AOwnerMass) : 0.f;
    const float inv_mB = (BOwnerMass > 1e-20f) ? (1.f / BOwnerMass) : 0.f;
    const float mass_eff = 1.f / fmaxf(inv_mA + inv_mB, 1e-20f);

    // Normal force: elastic + repulsive-only normal dashpot
    const float fn_e = kn_eff * overlapDepth;
    const float cn = 2.f * zeta_cnt * sqrtf(mass_eff * kn_eff);
    const float fn = fmaxf(fn_e - cn * vn, 0.f);
    force += fn * B2A;

    // Update incremental tangential displacement projected onto contact tangent plane
    float3 delta_tan = make_float3(delta_tan_x, delta_tan_y, delta_tan_z);
    delta_tan += ts * vrel_tan;
    delta_tan -= dot(delta_tan, B2A) * B2A;

    // Pure elastic tangential spring with Coulomb friction cutoff (exact PFC3D linear model)
    float ft_clamped = 0.f;
    float sliding_flag = 0.f;
    if (mu_cnt > 0.f && fn_e > 0.f) {
        float3 f_tan = -ks_eff * delta_tan;
        const float ft = length(f_tan);
        const float ft_max = mu_cnt * fn_e;
        if (ft > ft_max && ft > DEME_TINY_FLOAT) {
            f_tan *= (ft_max / ft);
            delta_tan = (-1.f / ks_eff) * f_tan;
            ft_clamped = ft_max;
            sliding_flag = 1.f;
        } else {
            ft_clamped = ft;
        }
        force += f_tan;
    } else {
        delta_tan = make_float3(0.f, 0.f, 0.f);
    }

    delta_tan_x = delta_tan.x;
    delta_tan_y = delta_tan.y;
    delta_tan_z = delta_tan.z;

    // Exact per-contact mechanical diagnostics for post-processing
    fn_e_out = fn_e;
    fn_d_out = fn - fn_e;
    ft_mag_out = ft_clamped;
    is_sliding_out = sliding_flag;
    overlap_out = overlapDepth;
} else {
    delta_tan_x = 0.f;
    delta_tan_y = 0.f;
    delta_tan_z = 0.f;
    fn_e_out = 0.f;
    fn_d_out = 0.f;
    ft_mag_out = 0.f;
    is_sliding_out = 0.f;
    overlap_out = 0.f;
}
