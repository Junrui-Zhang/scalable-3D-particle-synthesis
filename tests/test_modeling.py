"""Regression coverage for reconstruction, including both output layouts."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from particle_modeling import get_modeler
from particle_modeling.modeler import _auto_degree


OCTAHEDRON = """v 1 0 0
v 0 1 0
v -1 0 0
v 0 -1 0
v 0 0 1
v 0 0 -1
f 1 2 5
f 2 3 5
f 3 4 5
f 4 1 5
f 2 1 6
f 3 2 6
f 4 3 6
f 1 4 6
"""

CUBE = """v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
f 4 3 2 1
f 5 6 7 8
f 1 2 6 5
f 2 3 7 6
f 3 4 8 7
f 4 1 5 8
"""


class ModelingTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.options = dict(backend="numpy", folder=self.folder, output_dir=self.folder,
                            max_degree=2, resampling_num=32, sampling_num=8,
                            workers=1, batch_size=3)

    def test_more_than_ten_mixed_sizes(self):
        for i in range(2, 12):
            (self.folder / f"{i}.obj").write_text(OCTAHEDRON)
        (self.folder / "other.obj").write_text(CUBE)
        get_modeler(**self.options).run()
        out = self.folder / "re_coor"
        names = json.loads((out / "sources.json").read_text())
        self.assertEqual(names, [f"{i}.obj" for i in range(2, 12)] + ["other.obj"])
        xy = np.load(out / "re_coor.npy")
        self.assertEqual(xy.shape, (11, 8, 4))
        np.testing.assert_array_equal(np.load(out / "vertex_counts.npy"), [6] * 10 + [8])
        np.testing.assert_array_equal(np.load(out / "degrees.npy"), [2] * 11)
        self.assertTrue(np.isfinite(xy).all())
        np.testing.assert_allclose(xy[:10, :6, 3], 1, atol=0.005)
        np.testing.assert_allclose(xy[10, :, 3], np.sqrt(3), atol=0.005)
        self.assertEqual(np.load(out / "faces_11.npy").shape, (12, 3))

    def test_auto_no_hit_single_regular_mesh(self):
        (self.folder / "shape.obj").write_text(OCTAHEDRON)
        get_modeler(**self.options, sampling=True, degree_mode="auto").run()
        out = self.folder / "re_coor_sampling"
        np.testing.assert_array_equal(np.load(out / "degrees.npy"), [2])
        xy = np.load(out / "re_coor.npy")
        self.assertEqual(xy.shape, (1, 66, 4))
        np.testing.assert_allclose(xy[0, :, 3], 1, atol=0.005)
        v = xy[0, :, :3]
        self.assertEqual(len(np.unique(v, axis=0)), len(v))
        a, b, c = v[np.load(out / "faces.npy")].transpose(1, 0, 2)
        self.assertTrue((np.sum(np.cross(b - a, c - a) * a, axis=1) > 0).all())

    def test_auto_degree_bounded(self):
        vertices = np.array([[0, 0, 1], [0, 0, -1]])
        coefficients = np.zeros(25)
        coefficients[0] = np.sqrt(4 * np.pi)
        self.assertEqual(_auto_degree(coefficients, vertices, 4), 4)
        coefficients[20] = 1
        self.assertEqual(_auto_degree(coefficients, vertices, 4), 4)
        coefficients[6] = 1
        self.assertEqual(_auto_degree(coefficients, vertices, 4), 3)

    def test_center_point_does_not_enter_resampling(self):
        (self.folder / "1.obj").write_text(OCTAHEDRON + "v 0 0 0\nf 1 2 7\n")
        get_modeler(**self.options).run()
        out = self.folder / "re_coor"
        self.assertEqual(np.load(out / "faces_1.npy").shape, (8, 3))
        xy = np.load(out / "re_coor.npy")
        self.assertEqual(xy.shape, (1, 6, 4))
        np.testing.assert_allclose(xy[:, :, 3], 1.0, atol=0.005)

    def test_invalid_batch_size(self):
        with self.assertRaises(ValueError):
            get_modeler(backend="numpy", batch_size=0)
