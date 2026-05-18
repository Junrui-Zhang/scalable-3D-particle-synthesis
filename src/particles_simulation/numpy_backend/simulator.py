import argparse
import time
import numpy as np
import os
from scipy.special import lpmv
from .algorithm import NumPyAlgorithm


class NumPyParticlesSimulator:
    """
    spherical harmonics processing pipeline with timing
    """

    def __init__(self, resampling_num=500, max_degree=39, sampling_num=500, folder="data_obj", output_dir="results"):
        self.N = resampling_num
        self.l = max_degree
        self.Nc = sampling_num
        self.inputdir = folder
        self.output_dir = output_dir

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

        os.makedirs(os.path.join(self.output_dir, "re_coor"), exist_ok=True)
    # =========================
    # grid
    # =========================
    def build_theta_phi_grid(self):
        p = np.arange(0, self.M)
        cos_theta = ((self.d / 2) - p) / (self.d / 2)
        theta_grid = np.arccos(cos_theta)

        pp = np.arange(1, self.N + 1)
        phi_grid = 2 * np.pi * pp / self.N

        return theta_grid, phi_grid
    
    def sampling_theta_phi_grid(self):
        p = np.arange(0, self.Mc)
        cos_theta = ((self.dc / 2) - p) / (self.dc / 2)
        theta_grid = np.arccos(cos_theta)

        pp = np.arange(1, self.Nc + 1)
        phi_grid = 2 * np.pi * pp / self.Nc

        return theta_grid, phi_grid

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
        lz = NumPyAlgorithm.lz_solve(vertices)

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


        n_exceed = NumPyAlgorithm.find_n_exceed_numpy(pairs, sh_coeffs, self.qiuxieji, lz=lz[2] * 1.1)
        print(n_exceed)
        sh_coeffs = NumPyAlgorithm.sh_coeffs_opt_numpy(sh_coeffs, n_exceed)

        n_max = int(np.max(n_exceed))

        start_time_2 = time.time()

        legendre_new = NumPyAlgorithm.legendre_numpy_batch(
            vertices_ball,
            n_max
        )

        t_new_L = time.time() - start_time_2
        print(f"New Legendre precomputed. Time: {t_new_L:.2f}s")



        reconstructed_coords = []
        pairs_new = np.array([
            [[n, m] for n in range(n_max + 1) for m in range(-n, n + 1)]
            for _ in range(len(vertices_ball))
        ])

        t2 = time.time()
        for i in range(10):
            coords_i = NumPyAlgorithm.reshape_coordinates_numpy(
                vertices_ball[i:i + 1],
                sh_coeffs[i:i + 1, : (n_max + 1) ** 2],
                pairs_new[i:i + 1],
                legendre_new[i:i + 1]
            ).reshape(-1, 4)
            reconstructed_coords.append(coords_i)
        reconstructed_coords = np.array(reconstructed_coords)


        t_re_coor = time.time() - t2
        print(f"Coordinates reconstructed. Time: {t_re_coor:.2f}s")

        t_re_coor_total = time.time() - start_time_2
        print(f"Coordinates reconstructed total time: {t_re_coor_total:.2f}s")

        print(f"Total time: {t_SH_total + t_re_coor_total:.2f}s")

        save_path = os.path.join(self.output_dir, "re_coor")
        np.save(f"{save_path}/re_coor.npy", np.array(reconstructed_coords))
        for i in range(len(faces)):
            np.save(f"{save_path}/faces_{i + 1}.npy", np.array(faces[i]))
