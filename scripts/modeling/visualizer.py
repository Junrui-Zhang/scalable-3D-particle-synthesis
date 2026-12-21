import argparse
import json
from pathlib import Path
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
        reconstructed_path="results/modeling/re_coor/re_coor.npy",
        faces_dir="results/modeling/re_coor",
        obj_dir="data/modeling",
        y_offset=20.0
    ):
        self.i = index
        self.display_mode = display_mode
        self.reconstructed_path = reconstructed_path
        self.faces_dir = faces_dir
        self.obj_dir = obj_dir
        self.y_offset = y_offset

        self.re_coor = None
        self.num_aggregates = None
        self.plotter = pv.Plotter(window_size=(1024, 768))

    # =========================
    # Data loading
    # =========================
    def load_all_reconstructed(self):
        if self.re_coor is None:
            self.re_coor = np.load(self.reconstructed_path, mmap_mode="r")
            manifest = Path(self.faces_dir) / "sources.json"
            self.sources = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else None
            self.num_aggregates = self.re_coor.shape[0]

    def load_reconstructed_mesh(self):
        counts = Path(self.faces_dir) / "vertex_counts.npy"
        count = np.load(counts)[self.i] if counts.exists() else self.re_coor.shape[1]
        vertices = self.re_coor[self.i, :count, :3].copy()
        r = self.re_coor[self.i, :count, 3].copy()
        faces = np.load(f"{self.faces_dir}/faces_{self.i + 1}.npy")

        faces_flat = np.hstack(
            np.column_stack([
                np.full(faces.shape[0], 3, dtype=np.int64),
                faces
            ])
        )

        mesh = pv.PolyData(vertices, faces_flat)
        mesh.point_data["r"] = r

        if self.display_mode == 2:
            # Offset the reconstruction along +Y for comparison.
            mesh.points[:, 1] += self.y_offset

        return mesh, r

    def load_raw_mesh(self):
        name = self.sources[self.i] if self.sources else f"{self.i+1}.obj"
        mesh = pv.read(Path(self.obj_dir) / Path(name).name)

        center = mesh.points.mean(axis=0)
        mesh.points -= center

        if self.display_mode == 2:
            # Move the measured mesh to the opposite side.
            mesh.points[:, 1] -= self.y_offset

        return mesh

    # =========================
    # Rendering
    # =========================
    def render_scene(self):
        self.plotter.clear()
        self.plotter.set_background("white")

        mesh_raw = self.load_raw_mesh()
        mesh_re, r = self.load_reconstructed_mesh()
        

        self.plotter.add_mesh(
            mesh_raw,
            color="lightgray",
            opacity=1,
            show_edges=False,
            label="Measured aggregate",
            lighting=True,
            specular=0.8,
            specular_power=30
        )


        # Label only the minimum and maximum radii to keep the color bar legible.
        sbar_args = {
            "title": " ", 
            "height": 0.12,
            "width": 0.6,         
            "position_x": 0.2,    
            "position_y": 0.01,    # Leave room for the labels below.
            "vertical": False,     
            "n_labels": 2,
            "title_font_size": 20,
            "label_font_size": 60,
            "font_family": "times",
            "fmt": "%.2f",
        }

        self.plotter.add_mesh(
            mesh_re,
            scalars="r",
            cmap="coolwarm",
            clim=(r.min(), r.max()),
            smooth_shading=True,
            label="Reconstructed aggregate",
            lighting=True,
            specular=0.6,
            specular_power=20,
            scalar_bar_args=sbar_args,
            show_scalar_bar=True 
        )

        # Enhance depth cues at surface boundaries.
        self.plotter.enable_eye_dome_lighting()


        self.plotter.add_axes()
        self.plotter.show_grid()
        self.plotter.add_legend()

        self.plotter.add_text(
            f"Aggregate index: {self.i} | Display mode: {self.display_mode}",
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

        self.render_scene()

        self.plotter.add_key_event("Right", self.next_aggregate)
        self.plotter.add_key_event("d", self.next_aggregate)

        self.plotter.add_key_event("Left", self.prev_aggregate)
        self.plotter.add_key_event("a", self.prev_aggregate)

        self.plotter.add_key_event("Up", self.toggle_mode)
        self.plotter.add_key_event("Down", self.toggle_mode)

        self.plotter.add_key_event("r", self.plotter.reset_camera)

        self.plotter.show()


# =========================
# CLI
# =========================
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
