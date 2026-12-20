"""Run via PYTHONPATH=src JAX_PLATFORMS=cpu python -m unittest discover -s tests."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.special import factorial, lpmv

from particle_core.harmonics import forward, inverse, integration_grid, resample
from particle_core.io import canonical_axes, read_obj
from particle_core.mesh import fibonacci_grid, regular_grid
from particle_generation import get_generator

BACKENDS = ['numpy'] + (['jax'] if importlib.util.find_spec('jax') else [])


def real_basis(n, m, pts):
    a = abs(m)
    phi = np.arctan2(pts[..., 1], pts[..., 0])
    trig = np.sin(a*phi) if m < 0 else np.cos(a*phi)
    norm = np.sqrt((1+(a>0))*(2*n+1)/(4*np.pi)*factorial(n-a)/factorial(n+a))
    return (-1.)**a * norm * lpmv(a,n,pts[..., 2])*trig


class Numerics(unittest.TestCase):
    def test_single_modes(self):
        points, _ = fibonacci_grid(11)
        grid = integration_grid(200)
        for degree, m in [(0,0),(15,-15),(17,17),(20,-20),(30,30),(39,-39),(20,11),(11,0)]:
            index = degree*(degree+1)+m
            coeff = np.zeros((1,(degree+1)**2))
            coeff[0,index] = 1.
            expected = real_basis(degree,m,points)
            r = 1 + .2 * real_basis(degree,m,grid)
            for backend in BACKENDS:
                with self.subTest(degree=degree,m=m,backend=backend):
                    np.testing.assert_allclose(inverse(coeff,points,backend)[0], expected, atol=1e-6)
                    value = forward(r[None],degree,backend)
                    self.assertTrue(np.isfinite(value).all())
                    if m != 0:
                        self.assertAlmostEqual(value[0,index], .2, delta=3e-6)

    def test_midpoint_poles(self):
        z = integration_grid(1000)[:,:,2]
        self.assertTrue(np.max(abs(z)) < 1)
        field = np.stack([np.ones_like(z), (1-.75*z*z)**-.5])
        for backend in BACKENDS:
            coeff = forward(field,11,backend)
            poles = inverse(coeff,np.array([[0,0,1.],[0,0,-1.]]),backend)
            np.testing.assert_allclose(poles,[[1.,1.],[2.,2.]],atol=.0045)

    def test_rotation(self):
        rng = np.random.default_rng(320)
        pts = rng.exponential(size=(130,3))*[1.,3.,5.]
        pts -= pts.mean(axis=0)
        rotation = np.linalg.qr(rng.normal(size=(3,3)))[0]
        a = canonical_axes(pts)
        self.assertAlmostEqual(np.linalg.det(a),1)
        np.testing.assert_allclose(pts@a,(pts@rotation)@canonical_axes(pts@rotation),atol=1e-10)

    def test_no_placeholder(self):
        pts = np.array([[0.,1.,0.],[np.nan]*3,[0.]*3])
        np.testing.assert_equal(resample(pts,integration_grid(25),workers=1),1.)

    def test_closed_outward(self):
        for grid in (regular_grid, fibonacci_grid):
            v,f = grid(25)
            self.assertEqual(len(f),2*len(v)-4)
            a,b,c = v[f].transpose(1,0,2)
            signed = (a*np.cross(b,c)).sum(axis=1)
            self.assertGreater(signed.min(),0)
            self.assertAlmostEqual(signed.sum()/6,4*np.pi/3,delta=.12)
            edges = np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
            self.assertEqual(len(np.unique(edges,axis=0)),len(edges))
            np.testing.assert_array_equal(np.sort(edges[:,0]*len(v)+edges[:,1]),
                                          np.sort(edges[:,1]*len(v)+edges[:,0]))


class Generation(unittest.TestCase):
    def test_negative_indices(self):
        with tempfile.TemporaryDirectory() as name:
            file = Path(name)/'a.obj'
            file.write_text('v 1 0 0\nv 0 1 0\nv 0 0 1\nf -1 -2 -3\nv 0 0 0\n')
            _,faces = read_obj(file)
            np.testing.assert_equal(faces,[[2,1,0]])

    def test_model_round_trip(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            pts,_ = fibonacci_grid(12)
            for k in range(5):
                np.savetxt(root/f'{k*3}.obj', pts*[1,1+.04*k,1.2+.02*k],fmt='v %.10g %.10g %.10g')
            for backend in BACKENDS:
                for method in ['normal','fibonacci']:
                    opts = dict(resampling_num=42,sampling_num=13,max_degree=6,l_generation=5,
                                num_generation_particles=7,n_components=3,workers=1,batch_size=4)
                    a = root/'result'
                    b = root/'cached'
                    get_generator(backend,method,folder=root,output_dir=a,**opts).run()
                    get_generator(backend,method,model_in=a/'model.npz',output_dir=b,**opts).run()
                    file = f're_coor_{method}_sampling/re_coor.npy'
                    v = np.load(a/file)
                    np.testing.assert_array_equal(v, np.load(b/file))
                    self.assertEqual(len(v),7)
                    self.assertTrue(np.all(v[:,:,3]>0))
                    np.testing.assert_allclose(np.linalg.norm(v[:,:,:3],axis=2),v[:,:,3],rtol=2e-6)

    def test_invalid_settings(self):
        for options in [dict(max_degree=10,l_generation=11),dict(batch_size=0),
                        dict(sampling_num=2),dict(resampling_num=15)]:
            with self.assertRaises(ValueError):
                get_generator(**options)
