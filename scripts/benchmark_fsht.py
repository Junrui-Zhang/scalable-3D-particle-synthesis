"""Warm in-memory FSHT timings with a direct SciPy real-harmonic reference.

Run from the repository root after pip install -e '.[jax,reference]'.
Use a modest N for the O(B*N^2*L^2) reference loop. All implementations
receive the same sampled field. No KD-tree, PCA, mesh operations, or disk I/O.
"""
import argparse
from importlib.util import find_spec
from time import perf_counter

import numpy as np
from scipy.special import sph_harm_y
from particle_core.harmonics import forward, integration_grid


def reference(radius, degree):
    grid = integration_grid(radius.shape[-1])
    theta, phi = np.arccos(grid[...,2]), np.arctan2(grid[...,1],grid[...,0])
    values = np.empty((len(radius),(degree+1)**2))
    for l in range(degree+1):
        for m in range(l+1):
            mode = sph_harm_y(l,m,theta,phi) * ((-1)**m * np.sqrt(2 if m else 1))
            values[:,l*l+l+m] = np.mean(radius*mode.real,axis=(1,2))
            if m:
                values[:,l*l+l-m] = np.mean(radius*mode.imag,axis=(1,2))
    return 4*np.pi*values


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--size', type=int, default=200)
    parser.add_argument('--degree', type=int, default=15)
    parser.add_argument('--batch_size', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    samples = np.random.default_rng(23).uniform(.8,1.2,(args.batch_size,args.size+2,args.size))
    methods = {'scipy_direct':reference, 'numpy':forward}
    if find_spec("jax"):
        import jax
        print("JAX",jax.__version__,jax.devices(),"x64",jax.config.x64_enabled)
        methods['jax'] = lambda r,l: forward(r,l,"jax")
    print(args)
    for key,fn in methods.items():
        y = fn(samples,args.degree)
        if key=='scipy_direct':
            truth = y
        dt = []
        for i in range(args.repeat):
            start = perf_counter()
            y = fn(samples,args.degree)
            dt.append((perf_counter()-start)*1000)
        np.testing.assert_allclose(y,truth,atol=3e-6,rtol=3e-6)
        print(key,'median ms',np.median(dt),'max abs error',np.max(abs(y-truth)),'samples',dt)
