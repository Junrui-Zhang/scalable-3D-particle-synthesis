import argparse

import numpy as np

# Prefer Open3D for fast rendering; fallback to Matplotlib if unavailable.
try:
    import open3d as o3d
    HAS_OPEN3D = True
except Exception:
    HAS_OPEN3D = False

if not HAS_OPEN3D:
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection


class AggregateVisualizer:
    def __init__(
        self,
        index=1,
        reconstructed_path="results/generation/re_coor_normal_sampling/re_coor.npy",
        faces_dir="results/generation/re_coor_normal_sampling",
    ):
        self.i = index
        self.reconstructed_path = reconstructed_path
        self.faces_dir = faces_dir

        self.re_coor = None
        self.num_aggregates = None
        self.faces = None

        self._viewer = None
        self._mesh = None

    def load_all_reconstructed(self):
        if self.re_coor is None:
            self.re_coor = np.load(self.reconstructed_path)
            self.num_aggregates = self.re_coor.shape[0]

        if self.faces is None:
            self.faces = np.load(f"{self.faces_dir}/faces.npy").astype(np.int32)

    # -------------------------
    # Open3D fast viewer
    # -------------------------
    def start_open3d(self):
        self.load_all_reconstructed()

        def make_o3d_mesh(i):
            vertices = self.re_coor[i, :, :3]
            scalars = self.re_coor[i, :, 3]
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices)
            mesh.triangles = o3d.utility.Vector3iVector(self.faces)
            mesh.compute_vertex_normals()

            # color per vertex from scalar
            cmap = plt.get_cmap("coolwarm") if not HAS_OPEN3D else None
            if cmap is not None:
                norm = Normalize(vmin=float(scalars.min()), vmax=float(scalars.max()))
                colors = cmap(norm(scalars))[:, :3]
                mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

            return mesh

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name="fast viewer")
        self._mesh = make_o3d_mesh(self.i)
        vis.add_geometry(self._mesh)

        def next_cb(vis):
            if self.i < self.num_aggregates - 1:
                self.i += 1
                new_mesh = make_o3d_mesh(self.i)
                self._mesh.vertices = new_mesh.vertices
                self._mesh.triangles = new_mesh.triangles
                self._mesh.vertex_colors = new_mesh.vertex_colors
                self._mesh.compute_vertex_normals()
                vis.update_geometry(self._mesh)
                return False

        def prev_cb(vis):
            if self.i > 0:
                self.i -= 1
                new_mesh = make_o3d_mesh(self.i)
                self._mesh.vertices = new_mesh.vertices
                self._mesh.triangles = new_mesh.triangles
                self._mesh.vertex_colors = new_mesh.vertex_colors
                self._mesh.compute_vertex_normals()
                vis.update_geometry(self._mesh)
                return False

        # register D and A (and lowercase) for next/prev
        vis.register_key_callback(ord("D"), next_cb)
        vis.register_key_callback(ord("d"), next_cb)
        vis.register_key_callback(ord("A"), prev_cb)
        vis.register_key_callback(ord("a"), prev_cb)

        vis.run()
        vis.destroy_window()

    # -------------------------
    # Matplotlib fallback
    # -------------------------
    def start_matplotlib(self):
        self.load_all_reconstructed()
        self._cmap = plt.get_cmap("coolwarm")

        def render(i):
            plt.close("all")
            vertices = self.re_coor[i, :, :3]
            scalars = self.re_coor[i, :, 3]
            faces = self.faces

            face_scalars = scalars[faces].mean(axis=1)
            scalar_min = float(np.min(scalars))
            scalar_max = float(np.max(scalars))
            if abs(scalar_max - scalar_min) < 1e-12:
                scalar_max = scalar_min + 1.0

            norm = Normalize(vmin=scalar_min, vmax=scalar_max)
            face_colors = self._cmap(norm(face_scalars))

            fig = plt.figure(figsize=(8, 6), dpi=100)
            ax = fig.add_subplot(111, projection="3d")
            polygons = vertices[faces]
            collection = Poly3DCollection(polygons, facecolors=face_colors, edgecolors=(0, 0, 0, 0.06), linewidths=0.06)
            ax.add_collection3d(collection)
            bounds_min = vertices.min(axis=0)
            bounds_max = vertices.max(axis=0)
            center = (bounds_min + bounds_max) / 2.0
            radius = 0.5 * np.max(bounds_max - bounds_min)
            ax.set_xlim(center[0] - radius, center[0] + radius)
            ax.set_ylim(center[1] - radius, center[1] + radius)
            ax.set_zlim(center[2] - radius, center[2] + radius)
            ax.view_init(elev=18, azim=-55)
            ax.set_title(f"Aggregate {i}")
            plt.pause(0.001)
            return fig

        fig = render(self.i)

        def on_key(event):
            if event.key in ("right", "d"):
                if self.i < self.num_aggregates - 1:
                    self.i += 1
                    render(self.i)
            elif event.key in ("left", "a"):
                if self.i > 0:
                    self.i -= 1
                    render(self.i)

        cid = fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()

    def start(self):
        if HAS_OPEN3D:
            try:
                self.start_open3d()
                return
            except Exception:
                # fallback
                pass

        self.start_matplotlib()


def main():
    parser = argparse.ArgumentParser(description="Fast visualizer (Open3D preferred, Matplotlib fallback)")
    parser.add_argument("--i", type=int, default=1, help="Initial aggregate index (0-based, default: 1)")
    args = parser.parse_args()

    visualizer = AggregateVisualizer(index=args.i)
    visualizer.start()


if __name__ == "__main__":
    main()
