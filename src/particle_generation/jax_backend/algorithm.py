import numpy as np
import os
import jax
import jax.numpy as jnp
from jax import jit, vmap, lax
from jax.scipy.special import factorial
from scipy.spatial import cKDTree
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
            vertices = vertices - np.mean(vertices, axis=0)
        return vertices, faces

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
    def build_pca_model_refined(sh_data, n_components=28):
        """
        直接拟合固定数量的主成分。
        25-30个组件通常能过滤掉导致 Convexity 降低的高频噪声。
        """
        pca = PCA(n_components=n_components, svd_solver='full')
        pca.fit(sh_data)
        
        mean_sh = pca.mean_
        components = pca.components_
        eigenvalues = pca.explained_variance_
        
        print(f"--- PCA 模型已精简 ---")
        print(f"主成分数量 (K): {n_components}")
        print(f"解释方差总和: {np.sum(pca.explained_variance_ratio_)*100:.2f}%")
        
        return mean_sh, components, eigenvalues
    
    @staticmethod
    @jax.jit
    def _generate_virtual_sh_staged(latent_z, mean_sh, components, eigenvalues):
        K = eigenvalues.shape[0]
        indices = jnp.arange(K)
        
        # --- 1. 保持之前为了 S 做的强化 ---
        shape_booster = jnp.where(indices < 3, 1.35, 1.0) 
        thresholds = jnp.linspace(5.5, 1.2, K)
        latent_z_truncated = jnp.clip(latent_z, -thresholds, thresholds)
        
        # --- 2. 保持平滑策略 ---
        smoothing = jnp.where(indices < 8, 1.0, jnp.where(indices < 18, 0.85, 0.60))
        
        # 执行基础生成
        scaled_z = latent_z_truncated * jnp.sqrt(eigenvalues) * shape_booster * smoothing
        generated_sh = jnp.dot(scaled_z, components) + mean_sh
        
        # --- 3. 核心改进：体积修正因子 (Volume Correction) ---
        # 由于放开了 S 导致颗粒在长轴方向伸展，总体积会增加。
        # 我们引入一个 0.92 - 0.96 左右的系数来收缩体积。
        # 这个系数直接作用于生成的全部系数，相当于对形状进行等比例缩放。
        volume_shrink_factor = 0.99  # 建议在 0.92-0.96 之间尝试
        final_sh = generated_sh * volume_shrink_factor
        
        return final_sh
    
    @staticmethod
    def generate_virtual_sh_staged(key, mean_sh, components, eigenvalues, num_samples=200):
        K = eigenvalues.shape[0]
        latent_z = jax.random.normal(key, shape=(num_samples, K))
        return JaxAlgorithm._generate_virtual_sh_staged(latent_z, mean_sh, components, eigenvalues)

    @staticmethod
    def pca_analysis(data, l_generation, num_generation_particles, n_components=28):
        max_degree = int((l_generation+1)**2)
        shc = data[:,0:max_degree]
        energy = np.sum(shc**2, axis=1)
        shc_normalized = shc / np.sqrt(energy[:, np.newaxis])

        # 1. 建立模型：建议设为 32，给“阶段 2”留出足够的细节调整空间
        mean_sh, components, eigenvalues = JaxAlgorithm.build_pca_model_refined(shc_normalized, n_components=n_components)

        # 2. 准备 JAX 数据
        key = jax.random.PRNGKey(42)
        j_mean = jnp.array(mean_sh)
        j_components = jnp.array(components)
        j_eigenvalues = jnp.array(eigenvalues)

        # 3. 生成虚拟球谐系数
        virtual_sh_coefficients = JaxAlgorithm.generate_virtual_sh_staged(
            key, j_mean, j_components, j_eigenvalues, num_samples=num_generation_particles
        )

        print(f"分阶段生成完毕，形状: {virtual_sh_coefficients.shape}")

        return virtual_sh_coefficients