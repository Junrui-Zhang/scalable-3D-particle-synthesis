"""Fit a normalized shape model and sample independent Gaussian PCA scores."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json

import numpy as np
from sklearn.decomposition import PCA

from particle_core.harmonics import forward, integration_grid, inverse_blocks, resample
from particle_core.io import canonical_axes, list_objs, read_obj
from particle_core.mesh import fibonacci_grid, regular_grid


def fit_model(coeffs, n_components):
    """PCA in shape space; L2 normalization does not prescribe physical volume."""
    limit = min(len(coeffs)-1, coeffs.shape[1])
    if not 1 <= n_components <= limit:
        raise ValueError(f"Choose n_components between 1 and {limit}; need K+1 training particles")
    energy = np.linalg.norm(coeffs, axis=1, keepdims=True)
    if not np.isfinite(energy).all() or np.any(energy == 0):
        raise ValueError("Zero or non-finite training coefficients")
    pca = PCA(n_components=n_components, svd_solver='full').fit(coeffs / energy)
    if not np.isfinite(pca.explained_variance_ratio_).all():
        raise ValueError("Training set must include shape variation")
    return dict(mean=pca.mean_, modes=pca.components_, variance=pca.explained_variance_,
                fraction=pca.explained_variance_ratio_)


def draw(model, latent):
    """No score boosting, staged truncation, smoothing or global shrinkage."""
    return model['mean'] + (latent * np.sqrt(model['variance'])) @ model['modes']


@dataclass
class ParticleGenerator:
    backend: str = 'jax'
    sampling_method: str = 'fibonacci'
    resampling_num: int = 1000
    max_degree: int = 15
    sampling_num: int = 316
    l_generation: int = 15
    num_generation_particles: int = 100
    folder: str = 'data/generation'
    output_dir: str = 'results/generation'
    n_components: int = 28
    seed: int = 42
    batch_size: int = 10
    workers: int = -1
    model_in: str = None

    def __post_init__(self):
        if self.backend not in ('jax', 'numpy') or self.sampling_method not in ('fibonacci', 'normal'):
            raise ValueError("Unknown backend or sampling method")
        if not 1 <= self.l_generation <= self.max_degree:
            raise ValueError("Require 1 <= l_generation <= max_degree")
        if min(self.batch_size, self.num_generation_particles, self.n_components) < 1:
            raise ValueError("Counts and batch_size must be positive")
        if not 0 <= self.seed < 2**32 or self.workers == 0 or self.workers < -1:
            raise ValueError("Expected a uint32 seed and positive workers or -1")
        if self.sampling_num < 3 or self.resampling_num < 2*self.max_degree + 1:
            raise ValueError("Use sampling_num >= 3 and resampling_num >= 2*max_degree+1")

    def _fit(self, times):
        paths = list_objs(self.folder)
        if self.n_components >= len(paths):
            raise ValueError(f"Only {len(paths)} inputs. Set n_components below the input count")
        t = perf_counter()
        grid = integration_grid(self.resampling_num)
        times['grid'] = perf_counter()-t
        batches = []
        for start in range(0, len(paths), self.batch_size):
            batch = paths[start:start+self.batch_size]
            r = np.empty((len(batch), *grid.shape[:2]), dtype=np.float64)
            for idx, path in enumerate(batch):
                t = perf_counter()
                v, _ = read_obj(path, faces=False)
                v = v @ canonical_axes(v)
                times['read_align'] += perf_counter()-t
                t = perf_counter()
                r[idx] = resample(v, grid, self.workers)
                times['resample'] += perf_counter()-t
            t = perf_counter()
            batches.append(forward(r, self.max_degree, self.backend))
            times['fsht'] += perf_counter()-t
        coeff = np.concatenate(batches).astype(np.float64)
        t = perf_counter()
        model = fit_model(coeff[:, :(self.l_generation+1)**2], self.n_components)
        times['pca'] = perf_counter()-t
        return dict(**model, training=coeff, sources=np.array([path.name for path in paths]),
                    grid_size=self.resampling_num, version=1)

    def _load(self):
        with np.load(self.model_in, allow_pickle=False) as data:
            model = dict(data)
        expected = (self.n_components, (self.l_generation+1)**2)
        if (model['version'] != 1 or model['modes'].shape != expected or
                model['training'].shape[1] != (self.max_degree+1)**2 or
                model['grid_size'] != self.resampling_num):
            raise ValueError("Saved fit and requested grid, degrees or n_components disagree")
        return model

    def _scores(self, count, attempt):
        if self.backend == 'jax':
            from jax import random
            key = random.PRNGKey(self.seed)
            if attempt:
                key = random.fold_in(key, attempt)
            return np.asarray(random.normal(key, (count,self.n_components)))
        rng = np.random.default_rng([self.seed, attempt])
        return rng.normal(size=(count,self.n_components))

    def _generate(self, model, points, work):
        total = self.num_generation_particles
        dtype = np.float64
        if self.backend == "jax":
            import jax
            if not jax.config.x64_enabled:
                dtype = np.float32
        output = np.lib.format.open_memmap(work/'re_coor.npy', mode='w+', dtype=dtype,
                                           shape=(total,len(points),4))
        coeff = np.empty((total, (self.l_generation+1)**2))
        pending = np.arange(total)
        rejected = 0
        for attempt in range(11):
            coeff[pending] = draw(model, self._scores(len(pending),attempt))
            valid = np.ones(len(pending), dtype=bool)
            for rows, cols, r in inverse_blocks(coeff[pending], points, self.backend, self.batch_size):
                r = r.astype(dtype, copy=False)
                valid[rows] &= np.all(np.isfinite(r) & (r > 0), axis=1)
                output[pending[rows], cols, :3] = r[:,:,None] * points[cols]
                output[pending[rows], cols, 3] = r
            pending = pending[~valid]
            rejected += len(pending)
            if not len(pending):
                output.flush()
                np.save(work/'coefficients.npy', coeff)
                return rejected
        raise ValueError("Could not obtain positive finite radii after ten redraws")

    def run(self):
        started = perf_counter()
        times = dict.fromkeys(('grid','read_align','resample','fsht','pca'), 0.)
        model = self._load() if self.model_in else self._fit(times)
        prep = times['grid'] + times['read_align'] + times['resample']
        print(f"Initial preparation time: {prep:.4f}s")
        print(f"SH coefficients computed. Time: {times['fsht']:.4f}s")
        t = perf_counter()
        grid = fibonacci_grid if self.sampling_method=='fibonacci' else regular_grid
        points, faces = grid(self.sampling_num)
        times['template'] = perf_counter()-t
        out = Path(self.output_dir)
        leaf = out / f"re_coor_{self.sampling_method}_sampling"
        leaf.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            t = perf_counter()
            rejected = self._generate(model, points, work)
            np.save(work/'faces.npy', faces)
            times['draw_inverse_save'] = perf_counter()-t
            np.savez(work/'model.npz', **model)
            for name in ('faces.npy', 're_coor.npy', 'coefficients.npy'):
                (work/name).replace(leaf/name)
            (work/'model.npz').replace(out/'model.npz')
        times['total'] = perf_counter()-started
        run = dict(backend=self.backend, sampling=self.sampling_method, seed=self.seed,
                   resampling_num=self.resampling_num, sampling_num=self.sampling_num,
                   training_size=len(model['sources']), max_degree=self.max_degree,
                   l_generation=self.l_generation, n_components=self.n_components,
                   explained_variance=float(model['fraction'].sum()), cached_fit=bool(self.model_in),
                   batch_size=self.batch_size, workers=self.workers,
                   particles=self.num_generation_particles, vertices=len(points), faces=len(faces),
                   rejected_nonpositive_or_nonfinite=rejected, timings_s=times)
        (out/'run.json').write_text(json.dumps(run, indent=2), encoding='utf8')
        print(json.dumps(run,indent=2))
        return run
