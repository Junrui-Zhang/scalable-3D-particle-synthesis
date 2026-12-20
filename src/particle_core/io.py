"""OBJ input without padding. Only actual vertices enter the directional tree."""
from pathlib import Path
import re

import numpy as np


def list_objs(folder):
    def key(path):
        return (0, int(path.stem), path.name) if path.stem.isdecimal() else (1, path.name)

    paths = sorted((p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() == '.obj'), key=key)
    if not paths:
        raise ValueError(f"No OBJ files in {folder}")
    return paths


_VERTEX = re.compile(rb'^[ \t]*v[ \t]+([^\r\n#]+)', re.M)
_FACE = re.compile(rb'^[ \t]*f[ \t]+([^\r\n#]+)', re.M)


def read_obj(path, faces=True):
    """Read OBJ XYZ (ignoring normals/texture), centering on the vertex mean."""
    raw = Path(path).read_bytes()
    rows = _VERTEX.findall(raw)
    if not rows:
        raise ValueError(f"{path}: no vertices")
    try:
        xyz = np.fromstring(b' '.join(rows), dtype=np.float64, sep=' ').reshape(len(rows), 3)
    except ValueError:
        # Some exporters append vertex colors or a homogeneous coordinate.
        xyz = np.array([row.split()[:3] for row in rows], dtype=np.float64).reshape(-1, 3)
    if not np.isfinite(xyz).all():
        raise ValueError(f"{path}: non-finite vertex coordinates")
    xyz -= xyz.mean(axis=0)
    if not faces:
        return xyz, None
    offsets = None
    # Positive indices are absolute. Relative indices count preceding vertices.
    triangles = []
    for match in _FACE.finditer(raw):
        row = match.group(1)
        indices = [int(t.split(b'/')[0]) for t in row.split()]
        if len(indices) < 3 or 0 in indices:
            raise ValueError(f"{path}: malformed face")
        if min(indices) < 0:
            if offsets is None:
                offsets = np.array([v.start() for v in _VERTEX.finditer(raw)])
            count = int(np.searchsorted(offsets, match.start()))
            indices = [i if i > 0 else count + 1 + i for i in indices]
        triangles.extend((indices[0], i, j) for i, j in zip(indices[1:], indices[2:]))
    if not triangles:
        raise ValueError(f"{path}: no faces")
    tri = np.asarray(triangles, dtype=np.int32) - 1
    if tri.min() < 0 or tri.max() >= len(xyz):
        raise ValueError(f"{path}: vertex index out of bounds")
    return xyz, tri


def canonical_axes(vertices):
    """Map short/middle/long to X/Y/Z with a proper rotation, never a reflection."""
    _, axes = np.linalg.eigh(vertices.T @ vertices)
    for column in (0, 2):
        u = vertices @ axes[:, column]
        skew = np.sum(u**3)
        # On symmetric samples the third moment is ambiguous.
        if abs(skew) <= 1e-12 * np.sum(np.abs(u)**3):
            skew = u[np.argmax(np.abs(u))]
        if skew < 0:
            axes[:, column] *= -1
    axes[:, 1] = np.cross(axes[:, 2], axes[:, 0])
    return axes
