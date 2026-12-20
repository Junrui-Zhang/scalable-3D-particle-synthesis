"""Batched spherical harmonic reconstruction on original or shared directions."""
from dataclasses import dataclass
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from particle_core.harmonics import forward, integration_grid, inverse, inverse_blocks, resample
from particle_core.io import list_objs, read_obj
from particle_core.mesh import regular_grid


def _auto_degree(coeffs, vertices, limit):
    """Legacy 105% axial-height heuristic, bounded to available degrees."""
    z = vertices[:, 2]
    xy2 = np.sum(vertices[:, :2] ** 2, axis=1)
    if not (np.any(z > 0) and np.any(z < 0)):
        return limit
    top = z[np.argmin(np.where(z > 0, xy2, np.inf))]
    bottom = z[np.argmin(np.where(z < 0, xy2, np.inf))]
    # At the two poles only even-degree zonal harmonics contribute to the sum.
    n = np.arange(0, limit + 1, 2)
    height = np.cumsum(2 * coeffs[n * (n + 1)] * np.sqrt((2 * n + 1) / (4 * np.pi)))
    hits = n[height > 1.05 * (top - bottom)]
    return min(limit, int(hits[0]) + 1) if hits.size else limit


def _load(path, include_faces):
    vertices, faces = read_obj(path, faces=include_faces)
    lengths = np.linalg.norm(vertices, axis=1)
    valid = np.isfinite(lengths) & (lengths > 0)
    if not valid.any():
        raise ValueError(f"{path}: no valid radial directions")
    if not valid.all():
        if faces is not None:
            kept = faces[valid[faces].all(axis=1)]
            if not len(kept):
                raise ValueError(f"{path}: no faces remain after filtering invalid vertices")
            faces = (np.cumsum(valid) - 1)[kept].astype(np.int32)
        vertices = vertices[valid]
    return vertices, faces


def _write_xyzr(dest, directions, radius, path):
    if not np.isfinite(radius).all() or (radius <= 0).any():
        raise ValueError(f"{path}: reconstruction has nonfinite or nonpositive radii")
    dest[:, :3] = directions * radius[:, None]
    dest[:, 3] = radius


@dataclass
class ParticleModeler:
    """Use degree L by default. The optional auto mode retains the old axial test."""

    backend: str = "jax"
    sampling: bool = False
    resampling_num: int = 1000
    max_degree: int = 20
    sampling_num: int = 1000
    folder: str = "data/modeling"
    output_dir: str = "results/modeling"
    degree_mode: str = "fixed"
    batch_size: int = 8
    workers: int = -1

    def __post_init__(self):
        if self.backend not in {"numpy", "jax"}:
            raise ValueError("backend must be 'numpy' or 'jax'")
        if self.degree_mode not in {"fixed", "auto"}:
            raise ValueError("degree_mode must be 'fixed' or 'auto'")
        if self.batch_size < 1 or self.max_degree < 0:
            raise ValueError("batch_size must be positive and max_degree nonnegative")
        if self.resampling_num < 2 * self.max_degree + 1:
            raise ValueError("Use resampling_num >= 2*max_degree+1")
        if self.sampling and self.sampling_num < 3:
            raise ValueError("Use sampling_num >= 3 for the regular mesh")
        if self.workers == 0 or self.workers < -1:
            raise ValueError("workers must be positive or -1")

    def run(self):
        paths = list_objs(self.folder)
        target = Path(self.output_dir) / ("re_coor_sampling" if self.sampling else "re_coor")
        target.mkdir(parents=True, exist_ok=True)
        # Publish only after all batches have reconstructed successfully.
        with TemporaryDirectory(dir=target) as scratch:
            work = Path(scratch)
            self._run_batches(paths, work)
            for artifact in work.iterdir():
                artifact.replace(target / artifact.name)
        logging.info("Reconstructed %d meshes in %s", len(paths), target)

    def _run_batches(self, paths, work):
        grid = integration_grid(self.resampling_num)
        counts = np.empty(len(paths), dtype=np.int64)
        degrees = np.full(len(paths), self.max_degree, dtype=np.int32)
        output = work / "re_coor.npy"
        if self.sampling:
            # Store coefficients only, then evaluate each shared basis block once.
            all_coeffs = np.empty((len(paths), (self.max_degree + 1) ** 2))

        for start in range(0, len(paths), self.batch_size):
            batch = paths[start:start + self.batch_size]
            meshes = [_load(path, not self.sampling) for path in batch]
            radii = np.empty((len(batch), *grid.shape[:2]))
            for i, (vertices, _) in enumerate(meshes):
                radii[i] = resample(vertices, grid, workers=self.workers)
            coeffs = forward(radii, self.max_degree, self.backend)
            if self.degree_mode == "auto":
                coeffs = coeffs.copy()
                for i, (vertices, _) in enumerate(meshes):
                    degree = _auto_degree(coeffs[i], vertices, self.max_degree)
                    degrees[start + i] = degree
                    coeffs[i, (degree + 1) ** 2:] = 0

            if self.sampling:
                all_coeffs[start:start + len(batch)] = coeffs
            else:
                # Each OBJ has its own directions, connectivity and number of vertices.
                for i, (vertices, faces) in enumerate(meshes):
                    index = start + i
                    counts[index] = len(vertices)
                    unit = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
                    radius = inverse(coeffs[i:i + 1], unit, self.backend)[0]
                    row = np.empty((len(vertices), 4))
                    _write_xyzr(row, unit, radius, batch[i])
                    np.save(work / f"row_{index}.npy", row)
                    np.save(work / f"faces_{index + 1}.npy", faces)

        if self.sampling:
            directions, faces = regular_grid(self.sampling_num)
            np.save(work / "faces.npy", faces)
            counts.fill(len(directions))
        coords = np.lib.format.open_memmap(
            output, mode="w+", dtype=np.float64, shape=(len(paths), int(counts.max()), 4)
        )
        if self.sampling:
            blocks = inverse_blocks(all_coeffs, directions, self.backend, self.batch_size)
            for rows, cols, radii in blocks:
                for i, radius in enumerate(radii, start=rows.start):
                    _write_xyzr(coords[i, cols], directions[cols], radius, paths[i])
        else:
            # Preserve the dense legacy layout without padding any transform input.
            # Only [:vertex_counts[i]] is valid. Repeat the last point for the viewer.
            for index, size in enumerate(counts):
                source = work / f"row_{index}.npy"
                coords[index, :size] = np.load(source)
                coords[index, size:] = coords[index, size - 1]
                source.unlink()
        coords.flush()
        np.save(work / "vertex_counts.npy", counts)
        np.save(work / "degrees.npy", degrees)
        (work / "sources.json").write_text(json.dumps([p.name for p in paths], indent=2), encoding="utf-8")
