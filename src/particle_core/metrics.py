"""Mesh and distribution diagnostics. Use the same reference frame across comparisons.

Volumes use absolute tetrahedra as in the paper. RI_length has length units.
RI_cos uses unit radial directions. Dent is a local measurement on one ray.
"""
import numpy as np
from scipy.spatial import ConvexHull


def dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def shared_mesh(n=4096):
    """Equal-area sample directions including both poles for resolution controls."""
    k = np.arange(n)
    z = 1 - 2*k/(n-1)
    phi = k*np.pi*(np.sqrt(5.)-1)
    r = np.sqrt(1-z*z)
    d = np.column_stack([r*np.cos(phi), r*np.sin(phi), z])
    f = ConvexHull(d).simplices.copy()
    a, b, c = d[f].transpose(1, 0, 2)
    flip = dot(a, np.cross(b, c)) < 0
    f[flip] = f[flip, ::-1]
    return d, f


def topology(f, n):
    """Edge incidences and orientation consistency by index, without welding."""
    i, j = f.ravel().astype("int64"), np.roll(f, -1, axis=1).ravel().astype("int64")
    edge = np.minimum(i, j)*n + np.maximum(i, j)
    _, k, counts = np.unique(edge, return_inverse=True, return_counts=True)
    winding = np.bincount(k.ravel(), weights=np.sign(j - i))
    return dict(boundary_edges=(counts == 1).sum(), nonmanifold_edges=(counts > 2).sum(),
                winding_conflicts=((counts == 2) & (winding != 0)).sum())


def describe(v, f, topo=None):
    """v is a (vertices,3) float64 array in the agreed reference frame."""
    v = np.asarray(v, dtype=float)
    if topo is None:
        topo = topology(f, len(v))
    r = np.linalg.norm(v, axis=1)
    if not np.isfinite(r).all() or r.min() <= 0:
        raise ValueError("Invalid surface point")
    hull = ConvexHull(v)
    eq = hull.equations
    if np.any(eq[:, 3] >= 0):
        raise ValueError("Origin outside convex hull")
    # Depth is relative to the hull on one ray only, not the deepest dent.
    dent = max(0., 1.-np.max((eq[:, :3] @ v[r.argmin()])/(-eq[:, 3])))
    angle = np.degrees(np.arccos(np.clip(abs(v[r.argmax(), 2])/r.max(), 0., 1.)))
    _, axes = np.linalg.eigh(np.cov(v.T))
    short, middle, long = np.sort(np.ptp(v @ axes, axis=0))
    a, b, c = v[f].transpose(1, 0, 2)
    x, y = b-a, c-a
    normals = np.cross(x, y)
    twice_area = np.linalg.norm(normals, axis=1)
    twice_total = twice_area.sum()
    if twice_total <= 0:
        raise ValueError("Empty mesh or zero surface area")
    area = twice_total / 2.
    face_r = (a+b+c)/3.
    radial = np.linalg.norm(face_r, axis=1)
    if np.any(radial == 0):
        raise ValueError("Undefined angle at face centroid")
    signed = dot(normals, face_r)
    volume = np.abs(signed).sum()/6.
    ri_length = np.abs(signed).sum()/twice_total
    ri_cos = np.sum(np.abs(signed)/radial)/twice_total
    # q = 4 sqrt(3) A / sum(edge_length^2), equilateral = 1.
    edge_sq = dot(x, x)+dot(y, y)+dot(x-y, x-y)
    quality = np.divide(2*np.sqrt(3)*twice_area, edge_sq,
                        out=np.zeros_like(edge_sq), where=edge_sq > 0)
    return dict(
        ratio=r.max()/r.min(), dent=dent, angle=angle, peak_le_5deg=int(angle <= 5),
        peak_le_10deg=int(angle <= 10), dent_gt_025=int(dent > .25),
        CI=volume/hull.volume, SI=np.cbrt(36*np.pi*volume**2)/area,
        RI_cos=ri_cos, EI=middle/long, FI=short/middle, RI_length=ri_length,
        r_min=r.min(), r_max=r.max(), volume_abs=volume, area=area,
        vertices=len(v), faces=len(f), **topo, radial_negative_faces=(signed < 0).sum(),
        radial_negative_fraction=(signed < 0).mean(), signed_over_abs=signed.sum()/(6*volume),
        area_zero_faces=(twice_area == 0).sum(),
        area_tiny_faces=(twice_area <= 1e-5*np.median(twice_area)).sum(),
        tri_quality_min=quality.min(), tri_quality_p01=np.quantile(quality, .01),
        tri_quality_p50=np.median(quality),
    )
