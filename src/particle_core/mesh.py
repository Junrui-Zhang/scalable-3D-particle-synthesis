"""Watertight unit templates. Positive radial scaling preserves face winding."""
import numpy as np
from scipy.spatial import ConvexHull


def directions(z, phi):
    rho = np.sqrt(np.maximum(0., 1. - z*z))
    return np.stack(np.broadcast_arrays(rho*np.cos(phi), rho*np.sin(phi), z), axis=-1)


def outward(points, faces):
    faces = np.array(faces, dtype=np.int32, copy=True)
    # Bound working memory on large latitude / longitude grids.
    for start in range(0, len(faces), 100000):
        block = faces[start:start+100000]
        a, b, c = points[block].transpose(1, 0, 2)
        orientation = np.einsum("ij,ij->i", np.cross(b-a, c-a), a)
        if not np.isfinite(orientation).all() or np.any(orientation == 0):
            raise ValueError("Degenerate mesh face")
        flip = orientation < 0
        block[flip] = block[flip][:, [0, 2, 1]]
    return faces


def fibonacci_grid(size):
    if size < 3:
        raise ValueError("sampling_num must be at least 3")
    # Compute the golden-angle phase in float64 even for the JAX float32 path.
    k = np.arange(size**2, dtype=np.float64)
    points = directions(1.-2*k/(len(k)-1), np.pi*(np.sqrt(5.)-1.)*k)
    return points, outward(points, ConvexHull(points).simplices)


def regular_grid(size):
    if size < 3:
        raise ValueError("sampling_num must be at least 3")
    # Retain the interior rings, provide a single vertex per pole.
    z = np.linspace(1., -1., size+2)[1:-1]
    phi = np.arange(size)*(2*np.pi/size)
    rings = directions(z[:, None], phi).reshape(-1, 3)
    xyz = np.vstack(([0., 0., 1.], rings, [0., 0., -1.]))
    u = np.arange(1, size*size+1, dtype=np.int32).reshape(size, size)
    v = np.roll(u, -1, axis=1)
    a, b = u[:-1].ravel(), v[:-1].ravel()
    tri = np.vstack((
        np.column_stack((np.zeros(size, dtype=np.int32), u[0], v[0])),
        np.column_stack((a, a+size, b)), np.column_stack((b, a+size, b+size)),
        np.column_stack((np.full(size, len(xyz)-1, dtype=np.int32), v[-1], u[-1])),
    ))
    return xyz, outward(xyz, tri)
