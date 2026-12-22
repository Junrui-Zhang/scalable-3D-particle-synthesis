import numpy as np
import os
from scipy.special import factorial, lpmv, ndtr
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree, ConvexHull

class NumPyAlgorithm:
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
        results = [NumPyAlgorithm.lz_solve_single(v) for v in all_vertices]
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
            vertices = NumPyAlgorithm.align_principal_axes(vertices)
        return vertices, faces

    @staticmethod
    def align_principal_axes(vertices: np.ndarray) -> np.ndarray:
        """将单个颗粒去中心化并完成三主轴规范对齐（短轴->X，中轴->Y，长轴->Z，右手系）"""
        if vertices.shape[0] < 3:
            return vertices - np.mean(vertices, axis=0)
        vc = vertices.astype(np.float64) - np.mean(vertices, axis=0, dtype=np.float64)
        _, _, vt = np.linalg.svd(vc, full_matrices=False)
        R = np.stack([vt[2], vt[1], vt[0]], axis=0)
        if np.linalg.det(R) < 0:
            R[0] = -R[0]
        vr = vc @ R.T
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
            vertices, faces = NumPyAlgorithm.read_obj_to_nparray(file_path)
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
        results = [NumPyAlgorithm.resample_kdtree_single(data_batch[i], theta_grid, phi_grid, M, N) for i in range(data_batch.shape[0])]
        return np.stack(results, axis=0)

    # --- 球谐系数计算 (NumPy) ---


    @staticmethod
    def compute_spherical_harmonics_numpy(pairs, legendre, phi_grid, r_grid):

        batch_size = r_grid.shape[0]
        M = pairs.shape[0]

        # 提取 n 和 m (形状均为 M,)
        n = pairs[:, 0]
        m = pairs[:, 1]
        abs_m = np.abs(m)

        # 1. 计算归一化常数 norm 和符号 sign (形状 M,)
        norm = np.sqrt(
            (2 * n + 1) / (4 * np.pi) * factorial(n - abs_m) / factorial(n + abs_m)
        )
        sign = np.where(m % 2 == 0, 1.0, -1.0)

        # 2. 计算 phi 方向的三角函数部分 knm -> 形状 (M, num_phi)
        num_phi = phi_grid.shape[0]
        knm = np.zeros((M, num_phi), dtype=np.float64)

        mask_zero = (m == 0)
        mask_pos = (m > 0)
        mask_neg = (m < 0)

        # 当 m == 0 时
        knm[mask_zero] = np.sqrt((2 * n[mask_zero] + 1) / (4 * np.pi))[:, None]

        # 当 m > 0 时
        if np.any(mask_pos):
            trig_pos = np.cos(abs_m[mask_pos, None] * phi_grid[None, :])
            knm[mask_pos] = sign[mask_pos, None] * np.sqrt(2.0) * norm[mask_pos, None] * trig_pos

        # 当 m < 0 时
        if np.any(mask_neg):
            trig_neg = np.sin(abs_m[mask_neg, None] * phi_grid[None, :])
            knm[mask_neg] = sign[mask_neg, None] * np.sqrt(2.0) * norm[mask_neg, None] * trig_neg

        # 3. 获取 theta 方向的勒让德部分 P_nm -> 形状 (M, num_theta)
        # JAX 里的 legendre[n, jnp.abs(m)] 对应 NumPy 的高维切片
        P_nm = legendre[n, abs_m]

        # 4. 广播合成 Y_nm (球谐函数基底) -> 形状 (M, num_theta, num_phi)
        # 将 P_nm (M, num_theta, 1) 和 knm (M, 1, num_phi) 广播相乘
        Y_nm = P_nm[:, :, None] * knm[:, None, :]

        # 5. 数值积分求系数 a_nm
        a_nm_values = np.zeros((batch_size, M), dtype=np.float64)
        
        # 【性能立论点】为了避免 (Batch, M, Theta, Phi) 广播带来的内存 OOM
        # 这里必须显式对 batch 写一层 for 循环
        for i in range(batch_size):
            # r_grid[i] 形状是 (num_theta, num_phi)
            # 通过 [None, :, :] 提升维度与 Y_nm 匹配，然后在后两个维度求均值
            a_nm_values[i] = 4 * np.pi * np.mean(r_grid[i][None, :, :] * Y_nm, axis=(1, 2))

        return a_nm_values

    # --- 截断与优化 (NumPy) ---

    @staticmethod
    def find_n_exceed_single_numpy(pairs, a_nm_single, qiuxieji, lz):

        # 1. 筛选 m=0 的项
        mask_m0 = pairs[:, 1] == 0
        n_m0 = pairs[mask_m0, 0]
        a_m0 = a_nm_single[mask_m0]

        # 2. 筛选偶数 n (n%2==0)
        mask_even = (n_m0 % 2) == 0
        n_sel = n_m0[mask_even]
        a_sel = a_m0[mask_even]

        # 3. 排序
        idx = np.argsort(n_sel)
        n_sel = n_sel[idx]
        a_sel = a_sel[idx]

        # 4. 计算累积贡献
        # 注意：JAX 原代码中 n_sel[idx_first]+1 的逻辑，此处保持一致
        contrib = 2.0 * a_sel * qiuxieji[n_sel]
        cumulative = np.cumsum(contrib)

        # 5. 查找第一个超过阈值的索引
        exceed = cumulative > lz
        
        if np.any(exceed):
            idx_first = np.argmax(exceed)
            return int(n_sel[idx_first] + 1)
        else:
            return -1

    def find_n_exceed_numpy(pairs, a_nm_values, qiuxieji, lz):
        """
        通过循环模拟 vmap
        """
        batch_size = a_nm_values.shape[0]
        n_exceed_results = np.zeros(batch_size, dtype=np.int32)
        
        for i in range(batch_size):
            n_exceed_results[i] = NumPyAlgorithm.find_n_exceed_single_numpy(
                pairs, a_nm_values[i], qiuxieji, lz[i]
            )
        return n_exceed_results

    def sh_coeffs_opt_numpy(a_nm_values, n_exceed):
        """
        利用 NumPy 广播机制实现系数截断
        """
        batch_size, num_coeffs = a_nm_values.shape
        
        # 构造系数索引 [0, 1, 2, ..., M-1]
        idx = np.arange(num_coeffs)
        
        # 计算每个颗粒的截断长度 L = (n+1)^2
        # 形状 (B, 1) 用于广播对比
        L = ((n_exceed + 1) ** 2)[:, np.newaxis]
        
        # 生成掩码 (B, M)
        mask = idx < L
        
        # 返回截断后的副本 (不修改原数据)
        return np.where(mask, a_nm_values, 0.0)

    # --- 勒让德多项式 (NumPy) ---

    @staticmethod
    def precompute_double_factorial_numpy(n_max):
        """
        df[m] = (2m-1)!! 的 NumPy 实现
        使用简单循环，因为 n_max 通常很小，CPU 循环开销可接受
        """
        df = np.ones(n_max + 1, dtype=np.float64)
        for m in range(1, n_max + 1):
            df[m] = df[m - 1] * (2 * m - 1)
        return df

    def legendre_numpy(x, n_max):
        """
        计算关联勒让德函数 P_n^m(x) 的 NumPy 广播版
        
        参数
        ----
        x : (batch, N) 或 (N,)
        n_max : int
        
        返回
        ----
        P : (batch, n_max+1, n_max+1, N)
        """
        # 统一处理维度，支持单颗粒或多颗粒
        if x.ndim == 1:
            x = x[np.newaxis, :]
        
        batch_size, N = x.shape
        P = np.zeros((batch_size, n_max + 1, n_max + 1, N), dtype=np.float64)
        
        # P_0^0
        P[:, 0, 0, :] = 1.0
        
        df = NumPyAlgorithm.precompute_double_factorial_numpy(n_max)
        
        # 计算 (1-x^2)^(1/2)
        somx2 = np.sqrt(np.maximum(0.0, 1.0 - x * x)) 

        # 在 NumPy 中，m 方向必须循环，但 n 方向可以利用广播加速
        for m in range(n_max + 1):
            # ---- P_m^m
            # 用指数运算代替循环乘法
            P_mm = ((-1.0) ** m) * df[m] * (somx2 ** m)
            P[:, m, m, :] = P_mm
            
            if m < n_max:
                # ---- P_{m+1}^m
                P[:, m+1, m, :] = (2 * m + 1) * x * P_mm
                
                # ---- n 方向递推
                # 这一步是 NumPy 性能的关键：直接对 n 维度进行操作
                for n in range(m + 2, n_max + 1):
                    P[:, n, m, :] = (
                        (2 * n - 1) * x * P[:, n - 1, m, :] 
                        - (n + m - 1) * P[:, n - 2, m, :]
                    ) / (n - m)
                    
        return P

    def legendre_numpy_batch(theta, n_max):
        """
        NumPy 版本不再需要显式 batch_size 循环，直接利用多维数组广播
        """
        # 提取 x 值 (batch, N)
        x = np.cos(theta)
        
        # 直接计算所有颗粒
        return NumPyAlgorithm.legendre_numpy(x, n_max)

    # --- 坐标重构 (NumPy) ---

    @staticmethod
    def reshape_coordinates_numpy_fibonacci_sampling(theta, phi, a_nm_values, pairs_new, P_real):
        """
        仿照球谐系数计算风格的 NumPy 实现：
        - 外层 for 循环处理 batch (骨料)，节省内存。
        - 内层利用广播处理 M (系数) 和 N (采样点)。
        """
        batch_size = a_nm_values.shape[0]
        num_coeffs = a_nm_values.shape[1]
        num_points = theta.shape[0]

        # 初始化结果数组 (B, N, 4) -> 存储 X, Y, Z, R
        results = np.zeros((batch_size, num_points, 4), dtype=np.float64)

        # --- 开始 Batch 循环 ---
        for i in range(batch_size):
            # 1. 提取当前骨料的数据
            a_nm = a_nm_values[i]            # (M,)
            pairs = pairs_new             # (M, 2) -> n, m
            Pnm_re_coor = P_real[0]          # (n_max+1, n_max+1, N)

            n = pairs[:, 0].astype(int)
            m = pairs[:, 1].astype(int)
            abs_m = np.abs(m)     

            # 2. 计算归一化系数和符号 (形状: M)
            norm = np.sqrt(
                (2 * n + 1) / (4 * np.pi) * factorial(n - abs_m) / factorial(n + abs_m)
            )
            sign = np.where(m % 2 == 0, 1.0, -1.0)

            # 3. 计算 phi 方向的三角函数 knm (形状: M, N)
            # 利用广播: abs_m (M, 1) * phi (1, N)
            m_phi = abs_m[:, np.newaxis] * phi[np.newaxis, :]
            knm = np.zeros((num_coeffs, num_points), dtype=np.float64)

            mask_zero = (m == 0)
            mask_pos = (m > 0)
            mask_neg = (m < 0)

            # m == 0
            knm[mask_zero] = np.sqrt((2 * n[mask_zero] + 1) / (4 * np.pi))[:, np.newaxis]
            # m > 0
            if np.any(mask_pos):
                knm[mask_pos] = (sign[mask_pos] * np.sqrt(2.0) * norm[mask_pos])[:, np.newaxis] * np.cos(m_phi[mask_pos])
            # m < 0
            if np.any(mask_neg):
                knm[mask_neg] = (sign[mask_neg] * np.sqrt(2.0) * norm[mask_neg])[:, np.newaxis] * np.sin(m_phi[mask_neg])

            # 4. 结合勒让德函数生成 Y_nm 基函数 (形状: M, N)
            # Pnm_re_coor[n, abs_m] 提取后形状为 (M, N)
            P_nm = Pnm_re_coor[n, abs_m]
            Y_nm_all = knm * P_nm

            # 5. 重构半径 r (形状: N)
            # Y_nm_all.T 是 (N, M), a_nm 是 (M,) -> 矩阵乘法得到 (N,)
            r_re_coor = Y_nm_all.T @ a_nm

            # 6. 坐标转换 (形状: N)
            coor_x = r_re_coor * np.sin(theta) * np.cos(phi)
            coor_y = r_re_coor * np.sin(theta) * np.sin(phi)
            coor_z = r_re_coor * np.cos(theta)

            # 7. 写入结果
            results[i, :, 0] = coor_x
            results[i, :, 1] = coor_y
            results[i, :, 2] = coor_z
            results[i, :, 3] = r_re_coor

        return results

    # --- 显存优化采样重构 (JAX Scan) ---

    @staticmethod
    def reshape_coordinates_numpy_normal_sampling(theta, phi, a_nm_values, pairs_new, P_real):


        """
        针对网格化采样的 NumPy 实现：
        theta: (1002,) -> 对应 P_real 的最后一个维度
        phi: (1000,)   -> 对应旋转角
        a_nm_values: (B, M)
        pairs_new: (M, 2)
        P_real: (n_max+1, n_max+1, 1002)
        """
        
        batch_size = a_nm_values.shape[0]
        num_coeffs = a_nm_values.shape[1]
        N_theta = theta.shape[0] # 1002
        N_phi = phi.shape[0]     # 1000

        # 1. 预准备系数索引
        n = pairs_new[:, 0].astype(int)
        m = pairs_new[:, 1].astype(int)
        abs_m = np.abs(m)

        # 2. 计算归一化系数 (M,)
        norm = np.sqrt(
            (2 * n + 1) / (4 * np.pi) * factorial(n - abs_m) / factorial(n + abs_m)
        )

        sign = np.where(m % 2 == 0, 1.0, -1.0)


        # 3. 计算 phi 方向的三角函数 knm
        # 我们希望得到 (M, N_phi) 的矩阵
        m_phi = abs_m[:, np.newaxis] * phi[np.newaxis, :] # (M, 1000)
        knm = np.zeros((num_coeffs, N_phi), dtype=np.float64)
        mask_zero = (m == 0)
        mask_pos = (m > 0)
        mask_neg = (m < 0)

        knm[mask_zero] = np.sqrt((2 * n[mask_zero] + 1) / (4 * np.pi))[:, np.newaxis]
        if np.any(mask_pos):
            knm[mask_pos] = (sign[mask_pos] * np.sqrt(2.0) * norm[mask_pos])[:, np.newaxis] * np.cos(m_phi[mask_pos])
        if np.any(mask_neg):
            knm[mask_neg] = (sign[mask_neg] * np.sqrt(2.0) * norm[mask_neg])[:, np.newaxis] * np.sin(m_phi[mask_neg])

        # 4. 提取勒让德函数 (M, N_theta)
        # P_real: (21, 21, 1002) -> P_nm: (441, 1002)
        P_nm = P_real[n, abs_m] 

        # 5. 计算基函数 Y_nm
        # knm 是 (M, N_phi), P_nm 是 (M, N_theta)
        # 我们需要通过广播得到 (M, N_phi, N_theta)
        # 这样 Y_nm_all[m, i, j] = knm[m, i] * P_nm[m, j]

        Y_nm_all = knm[:, :, np.newaxis] * P_nm[:, np.newaxis, :] # (M, 1000, 1002)

        # 6. 初始化结果 (B, N_phi, N_theta)
        r_results = np.zeros((batch_size, N_phi, N_theta))

        # --- 开始 Batch 循环 ---
        for i in range(batch_size):
            a_nm = a_nm_values[i] # (M,)
            # 使用 einsum 进行收缩：将 (M,) 与 (M, 1000, 1002) 在 M 维度上相乘并求和
            # 结果形状为 (1000, 1002)
            r_results[i] = np.einsum('m,mpt->pt', a_nm, Y_nm_all)

        r_results_batch = np.transpose(r_results, (0, 2, 1))

        # 8. 严格参考 JAX 核心转换公式的广播写法
        sin_theta = np.sin(theta)[:, np.newaxis] # (N_theta, 1)
        cos_theta = np.cos(theta)[:, np.newaxis] # (N_theta, 1)
        sin_phi = np.sin(phi)[np.newaxis, :]     # (1, N_phi)
        cos_phi = np.cos(phi)[np.newaxis, :]     # (1, N_phi)

        # 初始化最终返回的数组 (B, N_theta * N_phi, 4)
        results = np.zeros((batch_size, N_theta * N_phi, 4), dtype=np.float64)

        # 对 Batch 进行遍历，并采用 JAX 风格的 .ravel() 将坐标与半径展平拼接
        for i in range(batch_size):
            r_re_coor = r_results_batch[i] # 当前颗粒的半径，形状 (N_theta, N_phi)
            
            # 核心转换公式
            X = r_re_coor * sin_theta * cos_phi
            Y = r_re_coor * sin_theta * sin_phi
            Z = r_re_coor * cos_theta  # 自动广播到 (N_theta, N_phi)

            # 对应 JAX: xyzr = jnp.stack([X.ravel(), Y.ravel(), Z.ravel(), r_re_coor.ravel()], axis=1)
            results[i, :, 0] = X.ravel()
            results[i, :, 1] = Y.ravel()
            results[i, :, 2] = Z.ravel()
            results[i, :, 3] = r_re_coor.ravel()

        return results
    


#####################PCA 相关算法 (NumPy) #####################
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
                        * factorial(n - abs_m) / factorial(n + abs_m)
                    )
                    sign = 1.0 if (m % 2 == 0) else -1.0
                    trig = np.cos(abs_m * phi) if m > 0 else np.sin(abs_m * phi)
                    Y = sign * np.sqrt(2.0) * norm * trig * P
                basis.append(Y)
        return np.stack(basis, axis=0), unit_pts, probe_faces

    @staticmethod
    def _eval_probe_geometry(sh_arr, Y_probe, unit_pts, probe_faces):
        """在 512 点探针球面上快速评估径向分布与近似凹凸度 CI"""
        r = sh_arr @ Y_probe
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
        """局部协方差保方差核密度 PCA 采样（Local-Covariance Shrinkage KDE in PCA space）"""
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
        """
        纯 NumPy 实现的局部协方差保方差核密度 PCA 虚拟球谐系数生成
        """
        data_np = np.asarray(data, dtype=np.float64)
        max_degree = int((l_generation + 1) ** 2)
        shc = data_np[:, 0:max_degree]
        energy = np.sum(shc ** 2, axis=1)
        shc_normalized = shc / np.sqrt(energy[:, np.newaxis])

        mean_sh, components, eigenvalues, scores_real = NumPyAlgorithm.build_pca_model_refined(
            shc_normalized, n_components=n_components
        )
        local_centered, shrink, m = NumPyAlgorithm._prepare_local_kde_stats(
            scores_real, eigenvalues, n_neighbors=n_neighbors, bandwidth=bandwidth
        )

        Y_probe, unit_pts, probe_faces = NumPyAlgorithm._build_sh_probe_basis(l_generation, n_probe=512)
        r_real, ci_real = NumPyAlgorithm._eval_probe_geometry(shc_normalized, Y_probe, unit_pts, probe_faces)
        real_min_over_mean = r_real.min(axis=1) / np.maximum(r_real.mean(axis=1), 1e-8)
        real_ratio = r_real.max(axis=1) / np.maximum(r_real.min(axis=1), 1e-8)
        min_over_mean_floor = float(np.min(real_min_over_mean) * 0.95)
        ratio_ceil = float(np.max(real_ratio) * 1.05)
        ci_floor = float(np.min(ci_real) * 0.98)

        rng = np.random.default_rng(42)
        accepted = []
        total_drawn = 0
        batch_draw = max(int(num_generation_particles * 1.2), 128)
        for _ in range(20):
            cand = NumPyAlgorithm._sample_local_kde_pca_sh(
                rng, scores_real, mean_sh, components, local_centered, shrink, m, batch_draw, bandwidth=bandwidth
            )
            total_drawn += batch_draw
            r_cand, ci_cand = NumPyAlgorithm._eval_probe_geometry(cand, Y_probe, unit_pts, probe_faces)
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
            virtual_sh_coefficients = np.concatenate(accepted, axis=0)[:num_generation_particles]
        else:
            pool = np.concatenate(accepted, axis=0) if accepted else np.empty((0, max_degree))
            extra = NumPyAlgorithm._sample_local_kde_pca_sh(
                rng, scores_real, mean_sh, components, local_centered, shrink, m, num_generation_particles * 2, bandwidth=bandwidth
            )
            _, ci_ex = NumPyAlgorithm._eval_probe_geometry(extra, Y_probe, unit_pts, probe_faces)
            order = np.argsort(ci_ex)[::-1]
            virtual_sh_coefficients = np.concatenate([pool, extra[order]], axis=0)[:num_generation_particles]

        accept_rate = min(100.0, sum(a.shape[0] for a in accepted) / max(total_drawn, 1) * 100.0)
        print(
            f"局部协方差核密度 PCA 生成完毕 (NumPy)，形状: {virtual_sh_coefficients.shape} "
            f"(K={scores_real.shape[1]}, m={m}, h={bandwidth:.2f}, 物理护栏通过率 {accept_rate:.1f}%)"
        )

        return virtual_sh_coefficients