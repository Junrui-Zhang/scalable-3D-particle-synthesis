import argparse
import time
import os
import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import lpmv
from .algorithm import JaxAlgorithm

class JaxParticleModeler:
    """
    颗粒球谐变换模拟器
    整合了数据读取、KDTree重采样、SH系数计算、自动阶数截断及坐标重构
    """

    def __init__(self, resampling_num=500, max_degree=39, sampling_num=500, folder="data_obj", output_dir="results"):
        self.N = resampling_num
        self.l = max_degree
        self.Nc = sampling_num
        self.folder = folder
        self.output_dir = output_dir
        
        # 网格参数
        self.M = self.N + 2
        self.d = self.M - 1
        self.Mc = self.Nc + 2
        self.dc = self.Mc - 1

        # 预设的球谐基准向量（用于自动截断逻辑）
        self.qiuxieji = jnp.array([
            0.282094792, 0.488602512, 0.630783131, 0.746352665, 0.846284375,
            0.93560258, 1.017107236, 1.092548431, 1.163106623, 1.22962269,
            1.292720736, 1.352879095, 1.410473959, 1.465807536, 1.519126945,
            1.570637329, 1.620511204, 1.668895295, 1.715915629, 1.76168141,
            1.806287998, 1.849819255, 1.892349392, 1.933944457, 1.974663542,
            2.014559766, 2.053681083, 2.092070968, 2.129768973, 2.16681121,
            2.203230756, 2.239057996, 2.274320921, 2.309045386, 2.343255329,
            2.376972966, 2.410218957, 2.44301256, 2.475371752, 2.507313353
        ])
        
        # 确保输出目录存在
        os.makedirs(os.path.join(self.output_dir, "re_coor"), exist_ok=True)

    def build_theta_phi_grid(self):
        """生成采样网格"""
        p = np.arange(0, self.M)
        cos_theta = ((self.d / 2) - p) / (self.d / 2)
        theta_grid = jnp.arccos(cos_theta)

        pp = np.arange(1, self.N + 1)
        phi_grid = 2 * jnp.pi * pp / self.N
        return theta_grid, phi_grid
    
    def sampling_theta_phi_grid(self):
        """生成采样网格"""
        p = np.arange(0, self.Mc)
        cos_theta = ((self.dc / 2) - p) / (self.dc / 2)
        theta_grid = jnp.arccos(cos_theta)

        pp = np.arange(1, self.Nc + 1)
        phi_grid = 2 * jnp.pi * pp / self.Nc
        return theta_grid, phi_grid

    def precompute_legendre_scipy(self, theta_grid):
        """使用 SciPy 预计算初始网格的勒让德多项式"""
        legendre = np.zeros((self.l + 1, self.l + 1, self.M), dtype=np.float64)
        cos_theta = np.cos(theta_grid)
        for n in range(self.l + 1):
            for m in range(n + 1):
                legendre[n, m, :] = lpmv(m, n, cos_theta)
        return jnp.array(legendre)

    def run(self):
        # 1. 数据读取
        vertices, faces = JaxAlgorithm.read_obj_folder_to_nparray(self.folder)
        if vertices.size == 0:
            print("Error: No data loaded.")
            return

        start_time_all = time.time()

        # 2. 几何特征与坐标转换
        # lz 包含 (z_tops, z_bottoms, z_heights)
        lz = JaxAlgorithm.lz_solve(vertices)
        vertices_ball = JaxAlgorithm.trans_axis(vertices)

        # 3. 网格重采样
        theta_grid, phi_grid = self.build_theta_phi_grid()
        r_resampled = JaxAlgorithm.resample_kdtree(
            vertices_ball, theta_grid, phi_grid, self.M, self.N
        )
        
        # 4. 预计算勒让德 (用于系数计算)
        legendre_init = self.precompute_legendre_scipy(theta_grid)
        pairs_init = jnp.array([[n, m] for n in range(self.l + 1) for m in range(-n, n + 1)])
        
        t_prep = time.time() - start_time_all
        print(f"Initial preparation time: {t_prep:.2f}s")

        # 5. 计算球谐系数 (Batch 处理以防显存溢出)
        Np = r_resampled.shape[0]
        batch_size_sh = 10
        sh_coeffs_list = []
        
        t_sh_start = time.time()
        for i in range(0, Np, batch_size_sh):
            vb_batch = r_resampled[i:i + batch_size_sh]
            sh_batch = JaxAlgorithm.compute_spherical_harmonics(
                pairs_init, legendre_init, phi_grid, vb_batch
            ).block_until_ready()
            sh_coeffs_list.append(sh_batch)
        
        sh_coeffs_all = jnp.concatenate(sh_coeffs_list, axis=0)
        print(f"SH coefficients computed. Time: {time.time() - t_sh_start:.2f}s")

        # 6. 自动阶数截断
        # 使用 lz[2] 即 z_heights
        n_exceed = JaxAlgorithm.find_n_exceed(
            pairs_init, sh_coeffs_all, self.qiuxieji, lz=lz[2] * 1.05
        )
        print(n_exceed)
        n_max = int(jnp.max(n_exceed))
        print(f"Max degree determined by truncation: {n_max}")

        # 7. 根据新阶数重构 (JAX 勒让德计算)
        batch_size_lg = 10
        legendre_new_list = []
        for i in range(0, Np, batch_size_lg):
            lg_batch = JaxAlgorithm.legendre_jax(
                vertices_ball[i:i + batch_size_lg, :, 0], n_max
            ).block_until_ready()
            legendre_new_list.append(lg_batch)
        
        legendre_new = jnp.concatenate(legendre_new_list, axis=0)
        print(legendre_new.shape)
        sh_coeffs_opted = JaxAlgorithm.sh_coeffs_opt(sh_coeffs_all, n_exceed)
        
        # 8. 坐标重构
        pairs_new = jnp.array([[n, m] for n in range(n_max + 1) for m in range(-n, n + 1)])
        batch_size_re = 10
        reconstructed_list = []
        
        for i in range(0, Np, batch_size_re):
            theta_s = vertices_ball[i:i + batch_size_re, :, 0]
            phi_s = vertices_ball[i:i + batch_size_re, :, 1]
            lg_s = legendre_new[i:i + batch_size_re]
            sh_s = sh_coeffs_opted[i:i + batch_size_re, :(n_max + 1)**2]
            
            coords_batch = JaxAlgorithm.reshape_coordinates(
                theta_s, phi_s, lg_s, sh_s, pairs_new
            )
            reconstructed_list.append(coords_batch)
            
        reconstructed_all = jnp.concatenate(reconstructed_list, axis=0).block_until_ready()

        # 9. 保存结果
        save_path = os.path.join(self.output_dir, "re_coor")
        np.save(f"{save_path}/re_coor.npy", np.array(reconstructed_all))
        for idx, f in enumerate(faces):
            np.save(f"{save_path}/faces_{idx + 1}.npy", np.array(f))
        
        print(f"Total time: {time.time() - start_time_all:.2f}s")
        print(f"Total processing completed. Results saved in {save_path}")
