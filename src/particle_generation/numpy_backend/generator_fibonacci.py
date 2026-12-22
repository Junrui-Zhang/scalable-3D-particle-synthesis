import argparse
import time
import numpy as np
import os
from scipy.special import lpmv
from scipy.spatial import ConvexHull
from .algorithm import NumPyAlgorithm


class NumPyParticleGeneratorFibonacci:
    """
    spherical harmonics processing pipeline with timing
    """

    def __init__(self, resampling_num=500, max_degree=39, sampling_num=500, l_generation=11, num_generation_particles=100, folder="data_obj", output_dir="results"):
        self.N = resampling_num
        self.l = max_degree
        self.Nc = sampling_num
        self.inputdir = folder
        self.output_dir = output_dir
        self.l_generation = l_generation
        self.num_generation_particles = num_generation_particles

        self.M = self.N + 2
        self.d = self.M - 1
        self.Mc = self.Nc + 2
        self.dc = self.Mc - 1

        self.qiuxieji = np.array([
            0.282094792, 0.488602512, 0.630783131, 0.746352665, 0.846284375,
            0.93560258, 1.017107236, 1.092548431, 1.163106623, 1.22962269,
            1.292720736, 1.352879095, 1.410473959, 1.465807536, 1.519126945,
            1.570637329, 1.620511204, 1.668895295, 1.715915629, 1.76168141,
            1.806287998, 1.849819255, 1.892349392, 1.933944457, 1.974663542,
            2.014559766, 2.053681083, 2.092070968, 2.129768973, 2.16681121,
            2.203230756, 2.239057996, 2.274320921, 2.309045386, 2.343255329,
            2.376972966, 2.410218957, 2.44301256, 2.475371752, 2.507313353
        ])

        os.makedirs(os.path.join(self.output_dir, "re_coor_fibonacci_sampling"), exist_ok=True)
    # =========================
    # grid
    # =========================
    def build_theta_phi_grid(self):
        p = np.arange(0, self.M, dtype=np.float64)
        cos_theta = 1.0 - 2.0 * (p + 0.5) / self.M
        theta_grid = np.arccos(np.clip(cos_theta, -1.0, 1.0))

        pp = np.arange(0, self.N, dtype=np.float64)
        phi_grid = 2.0 * np.pi * (pp + 0.5) / self.N

        return theta_grid, phi_grid
    
    def sampling_fibonacci_grid(self) -> np.ndarray:
        """使用斐波那契螺旋算法生成均匀分布的球坐标网格 (模板)"""
        Nc_real = self.Nc**2 # 斐波那契采样通常需要更多点以确保覆盖度
        indices = np.arange(Nc_real)
        phi_inv = (np.sqrt(5.0) - 1.0) / 2.0
        
        cos_theta = 1.0 - 2.0 * indices / (Nc_real - 1)
        theta = np.arccos(np.clip(cos_theta, -1.0, 1.0))
        phi = 2.0 * np.pi * (phi_inv * indices % 1.0)
        
        # 组合成 (num_points, 2) 并扩展出 batch 维度 (1, num_points, 2) 供外层函数使用
        return theta, phi

    def _generate_fibonacci_triangulation_faces(self, theta, phi) -> np.ndarray:
        """基于网格点生成外法向一致的标准球面三角剖分面 (凸包算法)"""
        print(">> Computing spherical triangulation faces...")
        # 取出单层网格数据计算拓扑
        x = np.sin(theta) * np.cos(phi)
        y = np.sin(theta) * np.sin(phi)
        z = np.cos(theta)
        unit_pts = np.stack([x, y, z], axis=1)

        # 凸包面即为表面三角网格，并统一法向朝外
        hull = ConvexHull(unit_pts)
        faces = hull.simplices.copy()
        p0 = unit_pts[faces[:, 0]]
        p1 = unit_pts[faces[:, 1]]
        p2 = unit_pts[faces[:, 2]]
        normals = np.cross(p1 - p0, p2 - p0)
        centers = (p0 + p1 + p2) / 3.0
        inward = np.sum(normals * centers, axis=1) < 0
        faces[inward] = faces[inward][:, [0, 2, 1]]
        return faces  # Shape: (num_faces, 3)

    def choose_chunk_size(self):
        MN = self.M * self.N
        if 1000 <= self.N < 2000:
            return int(MN / 10)
        elif 2000 <= self.N < 3000:
            return int(MN / 50)
        elif 3000 <= self.N < 5000:
            return int(MN / 100)
        else:
            return int(MN / 5)

    # =========================
    # legendre
    # =========================
    def precompute_legendre(self, theta_grid):
        legendre = np.zeros((self.l + 1, self.l + 1, self.M), dtype=np.float64)
        cos_theta = np.cos(theta_grid)

        for n in range(self.l + 1):
            for m in range(n + 1):
                legendre[n, m, :] = lpmv(m, n, cos_theta)

        return np.array(legendre)

    # =========================
    # main pipeline
    # =========================
    def run(self):

        vertices, faces = NumPyAlgorithm.read_obj_folder_to_nparray(self.inputdir)

        start_time_1 = time.time()

        vertices_ball = NumPyAlgorithm.trans_axis(vertices)

        theta_grid, phi_grid = self.build_theta_phi_grid()

        r_resampled = NumPyAlgorithm.resample_kdtree(
            vertices_ball,
            theta_grid,
            phi_grid,
            self.M,
            self.N
        )

        legendre = self.precompute_legendre(theta_grid)

        pairs = np.array([[n, m] for n in range(self.l + 1) for m in range(-n, n + 1)])

        t1 = time.time()
        sh_coeffs = NumPyAlgorithm.compute_spherical_harmonics_numpy(pairs, legendre, phi_grid, r_resampled)

        t_SH = time.time() - t1
        print(f"SH coefficients computed. Time: {t_SH:.2f}s")

        t_SH_total = time.time() - start_time_1
        print(f"SH coefficients computed total time: {t_SH_total:.2f}s")


        sh_coeffs_new = NumPyAlgorithm.pca_analysis(sh_coeffs, self.l_generation, self.num_generation_particles, n_components=60)

        start_time_2 = time.time()

        theta_s, phi_s = self.sampling_fibonacci_grid()

        n_max = self.l_generation

        legendre_new = NumPyAlgorithm.legendre_numpy_batch(
            theta_s,
            n_max
        )

        t_new_L = time.time() - start_time_2
        print(f"New Legendre precomputed. Time: {t_new_L:.2f}s")



        reconstructed_coords = []
        pairs_new = np.array([[n, m] for n in range(n_max + 1) for m in range(-n, n + 1)])

        t2 = time.time()
        for i in range(self.num_generation_particles):

            coords_i = NumPyAlgorithm.reshape_coordinates_numpy_fibonacci_sampling(
                theta_s,
                phi_s,
                sh_coeffs_new[i:i + 1, : (n_max + 1) ** 2],
                pairs_new,
                legendre_new
            ).reshape(-1, 4)
            reconstructed_coords.append(coords_i)
        reconstructed_coords = np.array(reconstructed_coords)

        sampling_faces = self._generate_fibonacci_triangulation_faces(theta_s, phi_s)

        t_re_coor = time.time() - t2
        print(f"Coordinates reconstructed. Time: {t_re_coor:.2f}s")

        t_re_coor_total = time.time() - start_time_2
        print(f"Coordinates reconstructed total time: {t_re_coor_total:.2f}s")

        print(f"Total time: {t_SH_total + t_re_coor_total:.2f}s")

        save_path = os.path.join(self.output_dir, "re_coor_fibonacci_sampling")
        np.save(f"{save_path}/re_coor.npy", np.array(reconstructed_coords))
        np.save(f"{save_path}/faces.npy", np.array(sampling_faces))
