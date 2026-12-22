import numpy as np
import os
import jax
import jax.numpy as jnp
from jax import jit, vmap, lax
from jax.scipy.special import factorial
from scipy.special import lpmv, factorial as scipy_factorial, ndtr
from scipy.spatial import cKDTree, ConvexHull
from sklearn.decomposition import PCA

class JaxAlgorithm:
    """整合所有算法逻辑的类"""

    # --- 基础 IO 与 预处理 (NumPy) ---

    @staticmethod
    def lz_solve_single(vertices_fill: np.ndarray):
        # 1. 过滤零行
        non_zero_mask = np.any(vertices_fill != 0, axis=1)
        vertices = vertices_fill[non_zero_mask]
        
        if len(vertices) == 0:
            return np.zeros(3), np.zeros(3), 0.0

        # 2. 向量化计算特征
        dists_sq = vertices[:, 0]**2 + vertices[:, 1]**2
        is_top = vertices[:, 2] >= 0
        is_bottom = vertices[:, 2] < 0

        # 3. 处理上表面点
        if np.any(is_top):
            top_indices = np.where(is_top)[0]
            idx = top_indices[np.argmin(dists_sq[is_top])]
            z_top = vertices[idx]
        else:
            z_top = np.array([0.0, 0.0, 0.0])

        # 4. 处理下表面点
        if np.any(is_bottom):
            bottom_indices = np.where(is_bottom)[0]
            idx = bottom_indices[np.argmin(dists_sq[is_bottom])]
            z_bottom = vertices[idx]
        else:
            z_bottom = np.array([0.0, 0.0, 0.0])

        z_height = z_top[2] - z_bottom[2]
        return z_top, z_bottom, z_height

    @staticmethod
    def lz_solve(all_vertices: np.ndarray):
        results = [JaxAlgorithm.lz_solve_single(v) for v in all_vertices]
        z_tops, z_bottoms, z_heights = zip(*results)
        return np.array(z_tops), np.array(z_bottoms), np.array(z_heights)

    @staticmethod
    def read_obj_to_nparray(obj_path):
        vertices = []
        faces = []
        with open(obj_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if line.startswith('v '):
                    parts = line.split()
                    if len(parts) >= 4:
                        try:
                            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                            if not (np.isnan(x) or np.isnan(y) or np.isnan(z)):
                                vertices.append([x, y, z])
                        except ValueError: continue
                elif line.startswith('f '):
                    parts = line.split()
                    face_vertices = []
                    valid_face = True
                    for part in parts[1:]:
                        try:
                            vertex_index = int(part.split('/')[0]) - 1
                            if 0 <= vertex_index < len(vertices):
                                face_vertices.append(vertex_index)
                            else: valid_face = False; break
                        except: valid_face = False; break
                    if valid_face and len(face_vertices) >= 3:
                        for i in range(1, len(face_vertices) - 1):
                            faces.append([face_vertices[0], face_vertices[i], face_vertices[i + 1]])

        vertices = np.array(vertices, dtype=np.float32)
        faces = np.array(faces, dtype=np.int32)
        if vertices.shape[0] > 0:
            vertices = JaxAlgorithm.align_principal_axes(vertices)
        return vertices, faces

    @staticmethod
    def align_principal_axes(vertices: np.ndarray) -> np.ndarray:
        """将单个颗粒去中心化并完成三主轴规范对齐（短轴->X，中轴->Y，长轴->Z，右手系）"""
        if vertices.shape[0] < 3:
            return vertices - np.mean(vertices, axis=0)
        vc = vertices.astype(np.float64) - np.mean(vertices, axis=0, dtype=np.float64)
        _, _, vt = np.linalg.svd(vc, full_matrices=False)
        # vt[0]: 最长主轴 -> Z; vt[1]: 中间主轴 -> Y; vt[2]: 最短主轴 -> X
        R = np.stack([vt[2], vt[1], vt[0]], axis=0)
        if np.linalg.det(R) < 0:
            R[0] = -R[0]
        vr = vc @ R.T
        # 利用三阶中心矩统一 Z/Y 轴正向符号，同时保持右手系 (det = +1)
        if np.mean(vr[:, 2] ** 3) < 0:
            vr[:, 2] = -vr[:, 2]
            vr[:, 0] = -vr[:, 0]
        if np.mean(vr[:, 1] ** 3) < 0:
            vr[:, 1] = -vr[:, 1]
            vr[:, 0] = -vr[:, 0]
        return vr.astype(vertices.dtype, copy=False)

    @staticmethod
    def read_obj_folder_to_nparray(folder):
        file_list = os.listdir(folder)
        obj_files = [f for f in file_list if f.endswith('.obj')]
        num_files = len(obj_files)
        vertices_list, faces_list = [], []
        max_vertices = 0
        print(f"开始读取文件夹: {folder}, 共发现 {num_files} 个OBJ文件")
        for i in range(1, num_files + 1):
            file_path = os.path.join(folder, f'{i}.obj')
            if not os.path.exists(file_path): continue
            vertices, faces = JaxAlgorithm.read_obj_to_nparray(file_path)
            vertices_list.append(vertices)
            faces_list.append(faces)
            if vertices.shape[0] > max_vertices: max_vertices = vertices.shape[0]

        stacked_vertices = []
        for v in vertices_list:
            if v.shape[0] < max_vertices:
                pad = np.full((max_vertices - v.shape[0], 3), np.nan, dtype=v.dtype)
                v_padded = np.concatenate([v, pad], axis=0)
            else: v_padded = v
            stacked_vertices.append(v_padded)

        if stacked_vertices:
            return np.stack(stacked_vertices, axis=0), faces_list
        return np.array([]), []

    # --- 坐标转换与重采样 (NumPy & SciPy) ---

    @staticmethod
    def trans_axis(array):
        x, y, z = array[..., 0], array[..., 1], array[..., 2]
        r = np.sqrt(x**2 + y**2 + z**2)
        with np.errstate(divide='ignore', invalid='ignore'):
            theta = np.where(r > 0, np.arccos(np.clip(z / r, -1.0, 1.0)), np.nan)
        phi = np.arctan2(y, x)
        phi = np.where(phi < 0, phi + 2 * np.pi, phi)
        result = np.stack([theta, phi, r], axis=-1)
        return np.where(np.isnan(result), 999.0, result)

    @staticmethod
    def resample_kdtree_single(data, theta_grid, phi_grid, M, N):
        t_data, p_data, r_data = data[:, 0], data[:, 1], data[:, 2]
        # 过滤掉填充值（NaN / 999.0 占位符）及非正半径点，避免污染最近邻搜索
        valid = (
            np.isfinite(t_data)
            & np.isfinite(p_data)
            & np.isfinite(r_data)
            & (r_data > 0.0)
            & (r_data != 999.0)
        )
        t_data, p_data, r_data = t_data[valid], p_data[valid], r_data[valid]
        points_3d = np.stack([np.sin(t_data)*np.cos(p_data), np.sin(t_data)*np.sin(p_data), np.cos(t_data)], axis=1)
        tree = cKDTree(points_3d)
        theta_mesh, phi_mesh = np.meshgrid(theta_grid, phi_grid, indexing='ij')
        tm_flat, pm_flat = theta_mesh.ravel(), phi_mesh.ravel()
        grid_3d = np.stack([np.sin(tm_flat)*np.cos(pm_flat), np.sin(tm_flat)*np.sin(pm_flat), np.cos(tm_flat)], axis=1)
        distances, indices = tree.query(grid_3d, k=1, workers=-1)
        return r_data[indices].reshape(M, N)

    @staticmethod
    def resample_kdtree(data_batch, theta_grid, phi_grid, M, N):
        results = [JaxAlgorithm.resample_kdtree_single(data_batch[i], theta_grid, phi_grid, M, N) for i in range(data_batch.shape[0])]
        return np.stack(results, axis=0)

    # --- 球谐系数计算 (JAX) ---

    @staticmethod
    @jit
    def compute_spherical_harmonics_single(pairs, legendre, phi_single, r_single):
        @jit
        def single_nm(nm):
            n, m = nm[0], nm[1]
            def m_not_zero(_):
                norm = jnp.sqrt((2*n+1)/(4*jnp.pi) * factorial(n-jnp.abs(m)) / factorial(n+jnp.abs(m)))
                sign = jnp.where(m % 2 == 0, 1.0, -1.0)
                trig = jax.lax.cond(m > 0, lambda _: jnp.cos(jnp.abs(m)*phi_single), lambda _: jnp.sin(jnp.abs(m)*phi_single), None)
                return sign * jnp.sqrt(2.0) * norm * trig
            def m_zero(_): return jnp.sqrt((2*n+1)/(4*jnp.pi)) * jnp.ones_like(phi_single)
            knm = jax.lax.cond(m==0, m_zero, m_not_zero, operand=None)
            Y_nm = knm[None, :] * legendre[n, jnp.abs(m)][:, None]
            return 4 * jnp.pi * jnp.mean(r_single * Y_nm)
        return jax.vmap(single_nm)(pairs)

    @staticmethod
    def compute_spherical_harmonics(pairs, legendre, phi_grid, r_grid):
        return vmap(JaxAlgorithm.compute_spherical_harmonics_single, in_axes=(None, None, None, 0))(pairs, legendre, phi_grid, r_grid)

    # --- 截断与优化 (JAX) ---

    @staticmethod
    @jit
    def find_n_exceed_single(pairs, a_nm_single, qiuxieji, lz_single):
        n_all, m_all = pairs[:, 0], pairs[:, 1]
        valid_mask = (m_all == 0) & (n_all % 2 == 0)
        contrib = 2.0 * a_nm_single * qiuxieji[n_all.astype(jnp.int32)]
        contrib_filtered = jnp.where(valid_mask, contrib, 0.0)
        cumulative = jnp.cumsum(contrib_filtered)
        exceed_mask = (cumulative > lz_single) & valid_mask
        idx_first = jnp.argmax(exceed_mask)
        return jnp.where(jnp.any(exceed_mask), n_all[idx_first] + 1, -1.0).astype(jnp.int32)

    @staticmethod
    def find_n_exceed(pairs, a_nm_values, qiuxieji, lz):
        return vmap(JaxAlgorithm.find_n_exceed_single, in_axes=(None, 0, None, 0))(pairs, a_nm_values, qiuxieji, lz)

    @staticmethod
    @jit
    def sh_coeffs_opt(a_nm_values, n_exceed):
        coeff_idx = jnp.arange(a_nm_values.shape[1]) 
        L = ((n_exceed + 1) ** 2)[:, jnp.newaxis]
        return jnp.where(coeff_idx < L, a_nm_values, 0.0)

    # --- 勒让德多项式 (JAX) ---

    @staticmethod
    @jit(static_argnums=(1,))
    def legendre_compute_core(x, n_max):
        m_range = jnp.arange(n_max + 1)
        df_list = [1.0]
        for i in range(1, n_max + 1): df_list.append(df_list[-1] * (2 * i - 1))
        df = jnp.array(df_list, dtype=jnp.float32)
        somx2 = jnp.sqrt(jnp.maximum(0.0, 1.0 - x * x))
        P_mm = ((-1.0)**m_range[:, None]) * df[:, None] * (somx2[None, :]**m_range[:, None])
        all_layers = [jnp.where(m_range[:, None] == 0, 1.0, 0.0) * jnp.ones_like(x)]
        if n_max >= 1:
            all_layers.append(jnp.zeros((n_max+1, x.shape[0])).at[0].set(x).at[1].set(P_mm[1]))
        for n in range(2, n_max + 1):
            prev2, prev1 = all_layers[n-2], all_layers[n-1]
            denom = jnp.maximum(1.0, n - m_range[:, None])
            curr = ((2 * n - 1) * x * prev1 - (n + m_range[:, None] - 1) * prev2) / denom
            curr = jnp.where(m_range[:, None] == n, P_mm[n], jnp.where(m_range[:, None] > n, 0.0, curr))
            all_layers.append(curr)
        return jnp.stack(all_layers)

    @staticmethod
    @jit(static_argnums=(1,))
    def legendre_jax(theta, n_max):
        x = jnp.cos(theta)
        if x.ndim == 1: return JaxAlgorithm.legendre_compute_core(x, n_max)
        return jax.vmap(lambda _x: JaxAlgorithm.legendre_compute_core(_x, n_max))(x)

    # --- 坐标重构 (JAX) ---

    @staticmethod
    @jit
    def reshape_coordinates_single_fibonacci_sampling(theta_ver, phi_ver, Pnm_re_coor, a_nm, pairs):
        @jit
        def reshape_Y_nm(nm):
            n, m = nm[0], nm[1]
            def m_not_zero(_):
                norm = jnp.sqrt((2*n+1)/(4*jnp.pi) * factorial(n-jnp.abs(m))/factorial(n+jnp.abs(m)))
                sign = jnp.where(m % 2 == 0, 1.0, -1.0)
                trig = jax.lax.cond(m > 0, lambda _: jnp.cos(jnp.abs(m)*phi_ver), lambda _: jnp.sin(jnp.abs(m)*phi_ver), None)
                return sign * jnp.sqrt(2.0) * norm * trig
            def m_zero(_): return jnp.sqrt((2*n+1)/(4*jnp.pi)) * jnp.ones_like(phi_ver)
            knm = jax.lax.cond(m==0, m_zero, m_not_zero, operand=None)
            return knm * Pnm_re_coor[n, jnp.abs(m), :]
        
        r_re_coor = vmap(reshape_Y_nm)(pairs).T @ a_nm
        return jnp.stack([r_re_coor*jnp.sin(theta_ver)*jnp.cos(phi_ver), 
                          r_re_coor*jnp.sin(theta_ver)*jnp.sin(phi_ver), 
                          r_re_coor*jnp.cos(theta_ver), r_re_coor], axis=1)

    @staticmethod
    def reshape_coordinates_fibonacci_sampling(theta, phi, P_real, a_nm_values, pairs_new):
        return vmap(JaxAlgorithm.reshape_coordinates_single_fibonacci_sampling, in_axes=(None, None, None, 0, None))(theta, phi, P_real, a_nm_values, pairs_new)

    # --- 显存优化采样重构 (JAX Scan) ---

    @staticmethod
    @jit
    def reshape_coordinates_single_normal_sampling(theta_single, phi_single, legendre_re_coor, a_nm, pairs):
        @jit
        def reshape_Y_nm(nm):
            n, m = nm[0], nm[1]
            def m_not_zero(_):
                norm = jnp.sqrt((2*n+1)/(4*jnp.pi) * factorial(n-jnp.abs(m))/factorial(n+jnp.abs(m)))
                sign = jnp.where(m % 2 == 0, 1.0, -1.0)
                trig = jax.lax.cond(m > 0, lambda _: jnp.cos(jnp.abs(m)*phi_single), lambda _: jnp.sin(jnp.abs(m)*phi_single), None)
                return sign * jnp.sqrt(2.0) * norm * trig
            def m_zero(_): return jnp.sqrt((2*n+1)/(4*jnp.pi)) * jnp.ones_like(phi_single)
            knm = jax.lax.cond(m==0, m_zero, m_not_zero, operand=None)
            return knm[None, :] * legendre_re_coor[n, jnp.abs(m)][:, None]

        def scan_body(carry, x):
            current_nm, current_a = x
            new_carry = carry + reshape_Y_nm(current_nm) * current_a
            return new_carry, None

        init_r = jnp.zeros((legendre_re_coor.shape[2], phi_single.shape[0]))
        r_re_coor, _ = jax.lax.scan(scan_body, init_r, (pairs, a_nm))

        sin_theta = jnp.sin(theta_single)[:, None]
        cos_theta = jnp.cos(theta_single)[:, None]
        sin_phi = jnp.sin(phi_single)[None, :]
        cos_phi = jnp.cos(phi_single)[None, :]

        # 核心转换公式
        X = r_re_coor * sin_theta * cos_phi
        Y = r_re_coor * sin_theta * sin_phi
        Z = r_re_coor * cos_theta

        # xyzr = jnp.stack([
        #     X, Y, Z, r_re_coor
        # ], axis=-1)
        xyzr = jnp.stack([
            X.ravel(), 
            Y.ravel(), 
            Z.ravel(), 
            r_re_coor.ravel()
        ], axis=1)


        return xyzr

    @staticmethod
    def reshape_coordinates_normal_sampling(theta_single, phi_single, legendre_re_coor, a_nm, pairs):
        return vmap(JaxAlgorithm.reshape_coordinates_single_normal_sampling, in_axes=(None, None, None, 0, None))(theta_single, phi_single, legendre_re_coor, a_nm, pairs)
    

    ########### PCA分析
    @staticmethod
    def _build_sh_probe_basis(l_max, n_probe=512):
        """构造粗斐波那契球面上的实球谐评估矩阵、单位球点与外法向三角面，用于快速几何与凸度校验"""
        indices = np.arange(n_probe, dtype=np.float64)
        phi_inv = (np.sqrt(5.0) - 1.0) / 2.0
        cos_theta = 1.0 - 2.0 * (indices + 0.5) / n_probe
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
        phi = 2.0 * np.pi * ((phi_inv * indices) % 1.0)
        unit_pts = np.stack([sin_theta * np.cos(phi), sin_theta * np.sin(phi), cos_theta], axis=1)
        hull = ConvexHull(unit_pts)
        probe_faces = hull.simplices.copy()
        p0, p1, p2 = unit_pts[probe_faces[:, 0]], unit_pts[probe_faces[:, 1]], unit_pts[probe_faces[:, 2]]
        inward = np.sum(np.cross(p1 - p0, p2 - p0) * ((p0 + p1 + p2) / 3.0), axis=1) < 0
        probe_faces[inward] = probe_faces[inward][:, [0, 2, 1]]

        basis = []
        for n in range(l_max + 1):
            for m in range(-n, n + 1):
                abs_m = abs(m)
                P = lpmv(abs_m, n, cos_theta)
                if m == 0:
                    Y = np.sqrt((2 * n + 1) / (4.0 * np.pi)) * P
                else:
                    norm = np.sqrt(
                        (2 * n + 1) / (4.0 * np.pi)
                        * scipy_factorial(n - abs_m) / scipy_factorial(n + abs_m)
                    )
                    sign = 1.0 if (m % 2 == 0) else -1.0
                    trig = np.cos(abs_m * phi) if m > 0 else np.sin(abs_m * phi)
                    Y = sign * np.sqrt(2.0) * norm * trig * P
                basis.append(Y)
        return np.stack(basis, axis=0), unit_pts, probe_faces

    @staticmethod
    def _eval_probe_geometry(sh_arr, Y_probe, unit_pts, probe_faces):
        """在 512 点探针球面上快速评估径向分布与近似凹凸度 CI"""
        r = sh_arr @ Y_probe  # (B, n_probe)
        coords = r[:, :, None] * unit_pts[None, :, :]
        ci = np.zeros(sh_arr.shape[0], dtype=np.float64)
        for i in range(sh_arr.shape[0]):
            if r[i].min() <= 0.0:
                ci[i] = 0.0
                continue
            vc = coords[i]
            p0, p1, p2 = vc[probe_faces[:, 0]], vc[probe_faces[:, 1]], vc[probe_faces[:, 2]]
            vol = abs(np.sum(np.einsum('ij,ij->i', p0, np.cross(p1, p2))) / 6.0)
            try:
                ci[i] = vol / max(ConvexHull(vc).volume, 1e-12)
            except Exception:
                ci[i] = 0.0
        return r, ci

    @staticmethod
    def build_pca_model_refined(sh_data, n_components=60):
        """
        拟合主成分模型，自动适配样本数与特征维度。
        """
        k = int(min(n_components, sh_data.shape[0] - 1, sh_data.shape[1]))
        pca = PCA(n_components=k, svd_solver='full')
        scores_real = pca.fit_transform(sh_data)
        
        mean_sh = pca.mean_
        components = pca.components_
        eigenvalues = pca.explained_variance_
        
        print(f"--- PCA 模型已构建 ---")
        print(f"主成分数量 (K): {k}")
        print(f"解释方差总和: {np.sum(pca.explained_variance_ratio_)*100:.2f}%")
        
        return mean_sh, components, eigenvalues, scores_real

    @staticmethod
    def _prepare_local_kde_stats(scores_real, eigenvalues, n_neighbors=12, bandwidth=0.80):
        """预计算 PCA 得分空间中每个实测样本的局部近邻中心化切空间与 Silverman 保方差收缩因子"""
        n_real = scores_real.shape[0]
        m = int(min(max(2, n_neighbors), n_real - 1))
        dmat = np.linalg.norm(scores_real[:, None, :] - scores_real[None, :, :], axis=2)
        nn_idx = np.argsort(dmat, axis=1)[:, 1:m + 1]
        local_neighbors = scores_real[nn_idx]
        local_centered = local_neighbors - np.mean(local_neighbors, axis=1, keepdims=True)
        local_var_mean = np.mean(np.sum(local_centered ** 2, axis=1) / max(m - 1, 1), axis=0)
        shrink = np.sqrt(eigenvalues / np.maximum(eigenvalues + (bandwidth ** 2) * local_var_mean, 1e-12))
        return local_centered, shrink, m

    @staticmethod
    def _sample_local_kde_pca_sh(
        rng, scores_real, mean_sh, components, local_centered, shrink, m, num_samples, bandwidth=0.80
    ):
        """
        局部协方差保方差核密度 PCA 采样（Local-Covariance Shrinkage KDE in PCA space）：
        - 在局部近邻切空间中按样本协方差扰动，保留低高阶球谐模态间的非线性相位耦合与局部凸度结构；
        - 通过解析收缩因子严格保持全局零均值与主成分方差；
        - 避免传统独立高斯采样破坏相位耦合导致的 CI 塌缩，也避免过严截断造成的 SI/RI 右移。
        """
        n_real = scores_real.shape[0]
        idx = rng.integers(0, n_real, size=num_samples)
        weights = rng.normal(size=(num_samples, m)) / np.sqrt(max(m - 1, 1))
        delta = np.einsum('bm,bmk->bk', weights, local_centered[idx])
        sampled_scores = (scores_real[idx] + bandwidth * delta) * shrink[None, :]

        generated_sh = sampled_scores @ components + mean_sh
        norms = np.linalg.norm(generated_sh, axis=1, keepdims=True)
        return generated_sh / np.maximum(norms, 1e-12)

    @staticmethod
    def pca_analysis(data, l_generation, num_generation_particles, n_components=60, n_neighbors=12, bandwidth=0.80):
        data_np = np.asarray(data, dtype=np.float64)
        max_degree = int((l_generation + 1) ** 2)
        shc = data_np[:, 0:max_degree]
        energy = np.sum(shc ** 2, axis=1)
        shc_normalized = shc / np.sqrt(energy[:, np.newaxis])

        # 1. 建立 PCA 模型并预计算局部协方差核密度结构
        mean_sh, components, eigenvalues, scores_real = JaxAlgorithm.build_pca_model_refined(
            shc_normalized, n_components=n_components
        )
        local_centered, shrink, m = JaxAlgorithm._prepare_local_kde_stats(
            scores_real, eigenvalues, n_neighbors=n_neighbors, bandwidth=bandwidth
        )

        # 2. 依据实测骨料极值设定轻量级物理防畸变护栏（仅过滤极端异常样本，不裁切真实分布尾部）
        Y_probe, unit_pts, probe_faces = JaxAlgorithm._build_sh_probe_basis(l_generation, n_probe=512)
        r_real, ci_real = JaxAlgorithm._eval_probe_geometry(shc_normalized, Y_probe, unit_pts, probe_faces)
        real_min_over_mean = r_real.min(axis=1) / np.maximum(r_real.mean(axis=1), 1e-8)
        real_ratio = r_real.max(axis=1) / np.maximum(r_real.min(axis=1), 1e-8)
        min_over_mean_floor = float(np.min(real_min_over_mean) * 0.95)
        ratio_ceil = float(np.max(real_ratio) * 1.05)
        ci_floor = float(np.min(ci_real) * 0.98)

        # 3. 局部协方差保方差核密度采样 + 物理护栏校验
        rng = np.random.default_rng(42)
        accepted = []
        total_drawn = 0
        batch_draw = max(int(num_generation_particles * 1.2), 128)
        for _ in range(20):
            cand = JaxAlgorithm._sample_local_kde_pca_sh(
                rng, scores_real, mean_sh, components, local_centered, shrink, m, batch_draw, bandwidth=bandwidth
            )
            total_drawn += batch_draw
            r_cand, ci_cand = JaxAlgorithm._eval_probe_geometry(cand, Y_probe, unit_pts, probe_faces)
            r_min = r_cand.min(axis=1)
            r_max = r_cand.max(axis=1)
            r_mean = r_cand.mean(axis=1)
            valid = (
                (r_min > 0.0)
                & ((r_min / np.maximum(r_mean, 1e-8)) >= min_over_mean_floor)
                & ((r_max / np.maximum(r_min, 1e-8)) <= ratio_ceil)
                & (ci_cand >= ci_floor)
            )
            if np.any(valid):
                accepted.append(cand[valid])
                if sum(a.shape[0] for a in accepted) >= num_generation_particles:
                    break

        if accepted and sum(a.shape[0] for a in accepted) >= num_generation_particles:
            virtual_sh_np = np.concatenate(accepted, axis=0)[:num_generation_particles]
        else:
            pool = np.concatenate(accepted, axis=0) if accepted else np.empty((0, max_degree))
            extra = JaxAlgorithm._sample_local_kde_pca_sh(
                rng, scores_real, mean_sh, components, local_centered, shrink, m, num_generation_particles * 2, bandwidth=bandwidth
            )
            _, ci_ex = JaxAlgorithm._eval_probe_geometry(extra, Y_probe, unit_pts, probe_faces)
            order = np.argsort(ci_ex)[::-1]
            virtual_sh_np = np.concatenate([pool, extra[order]], axis=0)[:num_generation_particles]

        virtual_sh_coefficients = jnp.array(virtual_sh_np, dtype=jnp.float32)
        accept_rate = min(100.0, sum(a.shape[0] for a in accepted) / max(total_drawn, 1) * 100.0)
        print(
            f"局部协方差核密度 PCA 生成完毕，形状: {virtual_sh_coefficients.shape} "
            f"(K={scores_real.shape[1]}, m={m}, h={bandwidth:.2f}, 物理护栏通过率 {accept_rate:.1f}%)"
        )

        return virtual_sh_coefficients