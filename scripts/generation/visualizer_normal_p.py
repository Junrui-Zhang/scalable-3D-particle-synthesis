import argparse
import numpy as np
import pyvista as pv


class AggregateVisualizer:
    """
    Visualize reconstructed aggregate vs raw mesh with shadows and lighting.
    Supports keyboard interaction to switch index and display mode.
    Display modes:
      1 - Align by centroid
      2 - Offset along y-axis
    """

    def __init__(
        self,
        index=1,
        display_mode=1,
        reconstructed_path="results/generation/re_coor_normal_sampling/re_coor.npy",
        faces_dir="results/generation/re_coor_normal_sampling",
        y_offset=20.0,
        smooth_subdivisions=1,
        smooth_iterations=18,
        smooth_relaxation=0.02
    ):
        self.i = index
        self.display_mode = display_mode
        self.reconstructed_path = reconstructed_path
        self.faces_dir = faces_dir
        self.y_offset = y_offset
        self.smooth_subdivisions = smooth_subdivisions
        self.smooth_iterations = smooth_iterations
        self.smooth_relaxation = smooth_relaxation

        self.re_coor = None
        self.faces_flat = None  
        self.num_aggregates = None
        
        # 初始化 Plotter
        self.plotter = pv.Plotter(window_size=(1024, 768))
        self.text_actor = None  

    # =========================
    # Data loading
    # =========================
    def load_all_reconstructed(self):
        if self.re_coor is None:
            self.re_coor = np.load(self.reconstructed_path)
            self.num_aggregates = self.re_coor.shape[0]
            
            faces = np.load(f"{self.faces_dir}/faces.npy")
            padding = np.full((faces.shape[0], 1), 3, dtype=faces.dtype)
            self.faces_flat = np.hstack((padding, faces)).ravel()

    def load_reconstructed_mesh(self):
        vertices = self.re_coor[self.i, :, :3].copy()
        r = self.re_coor[self.i, :, 3].copy()

        mesh = pv.PolyData(vertices, self.faces_flat)
        mesh.point_data["r"] = r

        if self.display_mode == 2:
            mesh.points[:, 1] += self.y_offset

        return mesh, r

    def build_display_mesh(self, mesh_re):
        display_mesh = mesh_re.copy(deep=True)
        display_mesh = display_mesh.clean()

        # -------------------------------------------------------------
        # 【全新升级：质心距离局部平滑滤波（安全、不削减身体）】
        # -------------------------------------------------------------
        # 1. 计算每个顶点到网格中心（质心）的欧式距离
        center = np.mean(display_mesh.points, axis=0)
        distances = np.linalg.norm(display_mesh.points - center, axis=1)
        
        # 2. 找出最远的 0.5% 的顶点（这些由于规则化采样产生的突变尖刺顶点，距离中心明显异常偏远）
        threshold_dist = np.percentile(distances, 99.99)
        spike_indices = np.where(distances > threshold_dist)[0]
        
        # 3. 将这些异常突出的尖刺顶点，向内收缩移动到正常顶点的边界位置（抹平尖刺）
        if len(spike_indices) > 0:
            for idx in spike_indices:
                # 让尖端顶点顺着方向向量往回缩
                direction = display_mesh.points[idx] - center
                direction_norm = direction / (np.linalg.norm(direction) + 1e-8)
                display_mesh.points[idx] = center + direction_norm * threshold_dist
        # -------------------------------------------------------------

        # 细分网格，此时尖尖已经被抹平，细分不会再放大伪影
        if self.smooth_subdivisions > 0 and display_mesh.is_all_triangles:
            display_mesh = display_mesh.triangulate().subdivide(
                self.smooth_subdivisions,
                subfilter="loop",
            )

        # 全局 Taubin 低通平滑，让原尖刺处的接缝完美融合
        display_mesh = display_mesh.smooth_taubin(
            n_iter=30,            
            pass_band=0.05,       
            normalize_coordinates=True,
        )
        
        display_mesh = display_mesh.compute_normals(
            point_normals=True,
            cell_normals=False,
            split_vertices=False,
            consistent_normals=True,
            auto_orient_normals=True,
        )

        return display_mesh

    # =========================
    # Rendering
    # =========================
    def render_scene(self):
        mesh_re, r = self.load_reconstructed_mesh()
        mesh_display = self.build_display_mesh(mesh_re)

        sbar_args = {
            "title": "Mesh Scalar (r)", 
            "height": 0.08,        
            "width": 0.6,         
            "position_x": 0.2,    
            "position_y": 0.05,    
            "vertical": False,     
            "n_labels": 2,         
            "title_font_size": 16,
            "label_font_size": 24, 
            "font_family": "times",
            "fmt": "%.2f",         
        }


        self.plotter.add_mesh(
            mesh_display,
            scalars="r",
            cmap="coolwarm",
            clim=(r.min(), r.max()),
            smooth_shading=True,
            label="Reconstructed aggregate",
            lighting=True,
            specular=0.6,
            specular_power=20,
            scalar_bar_args=sbar_args,  # 使用自定义参数
            show_scalar_bar=True 
        )

        hud_text = f"Aggregate index: {self.i} | Display mode: {self.display_mode}"
        if self.text_actor is not None:
            self.text_actor.set_text(hud_text)
        else:
            self.text_actor = self.plotter.add_text(
                hud_text,
                position="upper_left",
                font_size=12,
                shadow=False
            )

        self.plotter.render()
        print(f"Current aggregate index: {self.i}, display mode: {self.display_mode}")

    # =========================
    # Key callbacks
    # =========================
    def next_aggregate(self):
        if self.i < self.num_aggregates - 1:
            self.i += 1
            self.render_scene()

    def prev_aggregate(self):
        if self.i > 0:
            self.i -= 1
            self.render_scene()

    def toggle_mode(self):
        self.display_mode = 2 if self.display_mode == 1 else 1
        self.render_scene()

    # =========================
    # Start visualization
    # =========================
    def start(self):
        self.load_all_reconstructed()
        self.i = max(0, min(self.i, self.num_aggregates - 1))

        print(
            "Controls:\n"
            "  → / D : next aggregate\n"
            "  ← / A : previous aggregate\n"
            "  ↑ / ↓ : toggle display mode (1=centroid, 2=offset)\n"
            "  R     : reset camera\n"
        )

        self.plotter.set_background("white")
        self.plotter.enable_anti_aliasing("ssaa")
        self.plotter.add_axes()
        self.plotter.show_grid()

        self.render_scene()

        self.plotter.add_key_event("Right", self.next_aggregate)
        self.plotter.add_key_event("d", self.next_aggregate)

        self.plotter.add_key_event("Left", self.prev_aggregate)
        self.plotter.add_key_event("a", self.prev_aggregate)

        self.plotter.add_key_event("Up", self.toggle_mode)
        self.plotter.add_key_event("Down", self.toggle_mode)

        self.plotter.add_key_event("r", self.plotter.reset_camera)

        self.plotter.show()


def main():
    parser = argparse.ArgumentParser(
        description="Visualize reconstructed vs raw aggregate (interactive)"
    )
    parser.add_argument(
        "--i",
        type=int,
        default=1,
        help="Initial aggregate index (0-based, default: 1)"
    )

    args = parser.parse_args()

    if args.i == 1:
        print("No index provided, using default i = 1")

    visualizer = AggregateVisualizer(index=args.i)
    visualizer.start()


if __name__ == "__main__":
    main()