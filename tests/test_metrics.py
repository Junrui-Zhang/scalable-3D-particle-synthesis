"""Check orientation, scale behavior and the effect of a local indentation."""
import unittest
import numpy as np

from particle_core.mesh import fibonacci_grid
from particle_core.metrics import describe


class MetricsTests(unittest.TestCase):
    def test_scale_and_orientation(self):
        pts,faces = fibonacci_grid(22)
        a = describe(pts,faces)
        b = describe(pts*4,faces[:,::-1])
        for key in ('CI','SI','RI_cos','EI','FI','ratio','dent'):
            self.assertAlmostEqual(a[key],b[key])
        self.assertAlmostEqual(a['CI'],1)
        self.assertAlmostEqual(a['RI_length']*4,b['RI_length'])
        self.assertEqual(a['winding_conflicts'],0)
        self.assertEqual(a['radial_negative_faces'],0)
        self.assertEqual(b['radial_negative_faces'],len(faces))

    def test_dent(self):
        pts,faces = fibonacci_grid(24)
        pts[95] *= .32
        r = describe(pts,faces)
        self.assertLess(r['dent'],.68)
        self.assertGreater(r['dent'],.65)
        self.assertGreater(r['CI'],.95)
