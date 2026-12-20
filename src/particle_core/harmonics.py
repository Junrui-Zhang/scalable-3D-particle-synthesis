"""Real SH ordered by l*l + l + m. Cosine at m>0, sine at m<0.

The phase in the original real basis cancels the Condon-Shortley phase.
Build normalized latitude factors in float64, then use the configured backend
for the batched contractions. No raw factorials or unnormalized P_lm.
"""
from functools import lru_cache
from math import isqrt, sqrt

import numpy as np
from scipy.spatial import cKDTree

from .mesh import directions


def integration_grid(size):
    if size < 1:
        raise ValueError("resampling_num must be positive")
    z = 1 - 2*(np.arange(size+2)+.5)/(size+2)
    phi = np.arange(1, size+1)*(2*np.pi/size)
    return directions(z[:, None], phi)


def resample(vertices, grid, workers=-1):
    """Nearest directional sample; ignore missing/zero rows before building the tree."""
    points = np.asarray(vertices, dtype=np.float64)
    r = np.linalg.norm(points, axis=1)
    valid = np.isfinite(r) & (r > 0)
    if not valid.any():
        raise ValueError("No valid surface vertices")
    r = r[valid]
    tree = cKDTree(points[valid]/r[:, None])
    return r[tree.query(grid, workers=workers)[1]]


def _latitude(z, degree):
    """Normalized factors for nonnegative orders, packed as l*(l+1)//2 + m."""
    z = np.asarray(z, dtype=np.float64)
    q = np.empty(((degree+1)*(degree+2)//2, len(z)))
    q[0] = 1/sqrt(4*np.pi)
    rho = np.sqrt(np.maximum(0., 1.-z*z))
    for l in range(1, degree+1):
        base = l*(l+1)//2
        q[base+l] = (sqrt(3.) if l == 1 else sqrt((2*l+1)/(2*l))) * rho * q[base-1]
        for m in range(l):
            den = l*l-m*m
            q[base+m] = sqrt((4*l*l-1)/den)*z*q[base-l+m]
            if m < l-1:
                b = sqrt((2*l+1)*((l-1)**2-m*m)/((2*l-3)*den))
                q[base+m] -= b*q[base-2*l+1+m]
    return q


def _indices(degree):
    l, m = np.array([(l,m) for l in range(degree+1) for m in range(-l,l+1)]).T
    return l*(l+1)//2+abs(m), m+degree


def _trig(phi, degree):
    angles = np.arange(1, degree+1)[:, None]*phi
    return np.vstack((np.sin(angles[::-1]), np.ones_like(phi), np.cos(angles)))


@lru_cache(maxsize=4)
def _tables(rows, cols, degree):
    ix, orders = _indices(degree)
    z = 1-2*(np.arange(rows)+.5)/rows
    longitude = _trig(np.arange(1, cols+1)*(2*np.pi/cols), degree)
    latitude = _latitude(z, degree)[ix] * (4*np.pi/(rows*cols))
    return longitude, latitude, orders


@lru_cache(maxsize=1)
def _jax_ops():
    import jax
    import jax.numpy as jnp

    @jax.jit
    def project(r, trig, lat, orders):
        # Keep full float32 mantissas on tensor-core GPUs.
        modes = jnp.matmul(r, trig.T, precision="highest")
        return jnp.einsum("bik,ki->bk", modes[:, :, orders], lat, precision="highest")

    @jax.jit
    def multiply(coeff, basis):
        return jnp.matmul(coeff, basis, precision="highest")

    return project, multiply


def forward(radii, degree, backend='numpy'):
    """Separable midpoint transform of a B x M x N batch on integration_grid(N)."""
    r = np.asarray(radii)
    if r.ndim != 3 or degree < 0 or r.shape[2] < 2*degree+1 or r.shape[1] < degree+1:
        raise ValueError("Use a 3D radius batch with at least L+1 rows and 2L+1 columns")
    if not np.isfinite(r).all():
        raise ValueError("Non-finite input radii")
    tr, lat, orders = _tables(*r.shape[1:], degree)
    if backend == "jax":
        result = np.asarray(_jax_ops()[0](r, tr, lat, orders))
    elif backend == "numpy":
        modes = r @ tr.T
        result = np.einsum("bik,ki->bk", modes[:, :, orders], lat)
    else:
        raise ValueError(f"Unknown backend {backend}")
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite SH coefficients")
    return result


def inverse_blocks(coefficients, directions, backend='numpy', batch_size=32):
    """Emit particle slice, vertex slice, radii. Reuse a bounded block of modes."""
    coeff = np.asarray(coefficients)
    if coeff.ndim != 2 or not coeff.size or batch_size < 1:
        raise ValueError("Expected nonempty B x (L+1)^2 coefficients and positive batch size")
    degree = isqrt(coeff.shape[1])-1
    if (degree+1)**2 != coeff.shape[1]:
        raise ValueError("Coefficient count must be a perfect square")
    pts = np.asarray(directions, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts):
        raise ValueError("Expected unit directions with shape (V, 3)")
    ix, orders = _indices(degree)
    width = max(1, min(16384, 2**22 // len(ix)))
    if backend == "jax":
        import jax.numpy as jnp
        multiply = _jax_ops()[1]
    elif backend == "numpy":
        multiply = np.matmul
    else:
        raise ValueError(f"Unknown backend {backend}")
    for start in range(0, len(pts), width):
        cols = slice(start, start+width)
        x, y, z = pts[cols].T
        phase = _trig(np.arctan2(y,x), degree)
        basis = _latitude(z, degree)[ix]
        basis *= phase[orders]
        if backend == "jax":
            basis = jnp.asarray(basis)
        for i in range(0, len(coeff), batch_size):
            rows = slice(i, min(i+batch_size, len(coeff)))
            yield rows, cols, np.asarray(multiply(coeff[rows], basis))


def inverse(coefficients, directions, backend='numpy'):
    """Evaluate SH radii at arbitrary common unit directions."""
    result = np.empty((len(coefficients), len(directions)), dtype=np.float64)
    for rows, cols, values in inverse_blocks(coefficients, directions, backend):
        result[rows, cols] = values
    return result
