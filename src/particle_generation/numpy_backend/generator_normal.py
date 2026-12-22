import argparse
import time
import numpy as np
import os
from scipy.special import lpmv
from .algorithm import NumPyAlgorithm


class NumPyParticleGeneratorNormal:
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

        os.makedirs(os.path.join(self.output_dir, "re_coor_normal_sampling"), exist_ok=True)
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
    
    def sampling_normal_grid(self):
        """
        生成角度均分采样网格 (Equirectangular Grid)
        theta: 从 0 到 pi 均匀分布
        phi: 从 0 到 2pi 均匀分布
        """
        # theta 在 [0, pi] 之间均匀取 Mc 个点
        # 使用 endpoint=True 包含 0 和 pi 两个极点
        theta_grid = np.linspace(0, np.pi, self.Mc)

        # phi 在 [0, 2pi] 之间均匀取 Nc 个点
        # 通常建议使用 endpoint=False，因为 0 和 2pi 在球面上是重合的
        phi_grid = np.linspace(0, 2 * np.pi, self.Nc, endpoint=False)
        
        return theta_grid, phi_grid

    def _generate_triangulation_faces(self) -> np.ndarray:
        """基于规则 theta-phi 网格生成三角面"""

        print(">> Computing structured spherical triangulation faces...")

        M = self.Mc
        N = self.Nc

        faces = []

        for i in range(M - 1):

            for j in range(N):

                # phi方向周期边界
                j_next = (j + 1) % N

                # 四个角点
                v0 = i * N + j
                v1 = i * N + j_next
                v2 = (i + 1) * N + j
                v3 = (i + 1) * N + j_next

                # 两个三角形
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])

        return np.asarray(faces, dtype=np.int32)
    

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
    
    def sampling_precompute_legendre(self, theta_grid):
        legendre = np.zeros((self.l + 1, self.l + 1, self.Mc), dtype=np.float64)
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

        n_max = self.l_generation

        start_time_2 = time.time()
        
        theta_s, phi_s = self.sampling_normal_grid()

        legendre_new = self.sampling_precompute_legendre(theta_s)

        t_new_L = time.time() - start_time_2
        print(f"New Legendre precomputed. Time: {t_new_L:.2f}s")


        reconstructed_coords = []
        pairs_new = np.array(
            [[n, m] for n in range(n_max + 1) for m in range(-n, n + 1)])

        t2 = time.time()
        for i in range(self.num_generation_particles):
            coords_i = NumPyAlgorithm.reshape_coordinates_numpy_normal_sampling(
                theta_s,
                phi_s,
                sh_coeffs_new[i:i + 1, : (n_max + 1) ** 2],
                pairs_new,
                legendre_new
            )
            reconstructed_coords.append(coords_i)
        reconstructed_coords = np.concatenate(reconstructed_coords, axis=0)
        sampling_faces = self._generate_triangulation_faces()

        t_re_coor = time.time() - t2
        print(f"Coordinates reconstructed. Time: {t_re_coor:.2f}s")

        t_re_coor_total = time.time() - start_time_2
        print(f"Coordinates reconstructed total time: {t_re_coor_total:.2f}s")

        print(f"Total time: {t_SH_total + t_re_coor_total:.2f}s")

        save_path = os.path.join(self.output_dir, "re_coor_normal_sampling")
        np.save(f"{save_path}/re_coor.npy", np.array(reconstructed_coords))
        np.save(f"{save_path}/faces.npy", np.array(sampling_faces))
