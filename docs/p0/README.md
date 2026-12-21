# P0 changes and results for 100 particles

[Project overview](../../README.md) · [Original code (50000cc)](https://github.com/Junrui-Zhang/scalable-3D-particle-synthesis/tree/50000cc81d1d8677582229aecc81cad9aab5b13e) · [P0 code (8f498c4)](https://github.com/Junrui-Zhang/scalable-3D-particle-synthesis/tree/8f498c4b7f34f74c1477f4904adf445050f2dc83)

**P0 reduced the number of particles with local dents deeper than 25% from 56 to 24 out of 100.**
The measured sample contained 15 such particles. Generating 100 particles was 5.34 times
faster on CPU and 3.77 times faster on GPU. Some deep dents remain, and the generated
surfaces still look too smooth. The distributions of convexity, sphericity, roundness
and flatness moved farther from the measured distributions.

## Changes and experiment design

| Stage | Original | P0 |
|---|---|---|
| [Spherical harmonic transform](../../src/particle_core/harmonics.py) | Equal weights including both endpoints of the cos(theta) grid | Equal-area midpoint quadrature, a normalized Legendre recurrence and separate projections by azimuthal order |
| [Preprocessing](../../src/particle_core/io.py) | One aligned axis and padded point clouds | Three aligned axes with signs determined by third moments, resampling from valid vertices only |
| [Generation](../../src/particle_generation/generator.py) | Degree 11 with clipping and scaling of PCA scores by component group | Degree 15 with Gaussian scores drawn using fitted PCA variances, blockwise reconstruction and output, and optional model reuse |
| [Mesh construction](../../src/particle_core/mesh.py) | Mixed triangle winding on the Fibonacci grid | Outward-facing triangles and a single vertex at each pole of the regular grid |
| [Modeling](../../src/particle_modeling/modeler.py) | Some paths assumed a fixed particle count, and automatic selection could fail to find a degree | Actual input count, fixed degree by default, and a bounded fallback in automatic mode |

Both versions fit the same 100 measured OBJ files and generated 100 particles each.
The main comparison retained the duplicate geometry in `22.obj` and `23.obj` to match
the original inputs. The holdout experiment removed the duplicate.

Both runs used JAX, seed 42, a maximum analysis degree of 15, 28 principal components,
a 1,002 × 1,000 integration grid and a Fibonacci sampling parameter of 316. P0 retained
95.35% of the training variance. It redraws a sample only if a radius is nonfinite or
nonpositive. This batch required no redraws. The generated coordinates are dimensionless.
Physical size distributions and discrete element method (DEM) responses remain untested.

## Particle shapes

![Two views of measured and generated particles, including the largest radius ratio in each group](selected.png)

Each pair shows horizontal views at azimuths of 45° and 135° with a common scale
within the pair. Lighting uses consistently oriented normals. Mesh checks use the
original face order. Measured labels are filenames and generated labels are output
indices. Particles in the same column are unpaired. The largest radius ratios occur
in measured sample `63.obj`, original sample #61 and P0 sample #92.

| Full-resolution metric | Measured | Original | P0 |
|---|---:|---:|---:|
| Maximum / minimum radius, median | 3.07 | 3.92 | 2.99 |
| Maximum / minimum radius, 90th percentile | 4.33 | 8.33 | 4.29 |
| Maximum / minimum radius, largest value | 7.60 | 18.70 | 9.23 |
| Local dent depth, median | 9.01% | 25.88% | 15.15% |
| Local dent depth, 90th percentile | 27.97% | 57.81% | 32.65% |
| Particles with local dent depth above 25% | 15 | 56 | 24 |
| Particles with the longest radius within 5° of either pole | 21 | 52 | 27 |
| Particles with the longest radius within 10° of either pole | 44 | 70 | 45 |

Local dent depth is one minus the shortest sampled radius divided by the convex hull
radius in the same direction. It measures a single ray. The origin is the vertex mean
for measured meshes and the spherical harmonic origin for generated meshes. The 25%
threshold is descriptive only.

Each generated mesh has 99,856 vertices and 199,708 triangles. Inward-facing triangles
per mesh fell from 99,854 to zero. Shared edges with inconsistent winding fell from
205,436 to zero. All 100 P0 meshes were free of boundary edges, nonmanifold edges
and zero-area triangles.

## Shape distributions and validation

![Empirical cumulative distributions of eight shape metrics for the three samples](distributions.png)

The two-sample Kolmogorov–Smirnov distance D measures the largest vertical gap
between two empirical cumulative distribution curves. Smaller values indicate a
closer fit to the measured sample. For convexity, the P0 mean moved closer to the
measured mean even as D increased from 0.12 to 0.19.

| Metric | Measured mean | Original mean | P0 mean | Original D | P0 D |
|---|---:|---:|---:|---:|---:|
| Convexity (CI) | 0.9405 | 0.9398 | 0.9403 | 0.12 | 0.19 |
| Sphericity (SI) | 0.8340 | 0.8432 | 0.8540 | 0.14 | 0.22 |
| Roundness (RI_cos) | 0.7820 | 0.7788 | 0.8027 | 0.08 | 0.16 |
| Elongation (EI) | 0.7284 | 0.6579 | 0.7112 | 0.30 | 0.18 |
| Flatness (FI) | 0.6717 | 0.6803 | 0.6736 | 0.11 | 0.13 |

The [metric implementation](../../src/particle_core/metrics.py) uses unit radial
vectors for `RI_cos`. The [summary table](metrics_summary.csv) also reports
`RI_length`, which has units of length. We omitted cross-scale KS distances for
that measure. Edge counts based on the original vertex indices revealed boundary
edges in 45 measured meshes. Treat metrics based on sums of absolute tetrahedral
volumes as estimates. Resampling all three groups on the same 4,096 directions
preserved the direction of change in D for all eight metrics.

- **[Parameter comparisons](controls_summary.csv).** With P0 at degree 11, the
  90th percentile of dent depth was 31.68%. Much of the improvement therefore
  persisted at the original degree. At degree 15, increasing K to 45 reduced
  sphericity D to 0.17 but raised convexity D to 0.41. The default remains K = 28.
- **[Internal holdout validation](holdout_summary.csv).** After removing `23.obj`,
  we repeated five-fold cross-validation five times on 99 distinct geometries.
  Each fold refit PCA and used the same standard normal draws for both strategies.
  We evaluated 1,980 draws per strategy on 4,096 directions. The original produced
  six invalid samples and P0 produced none. Invalid draws were counted separately.
  Mean dent depth D across the 25 folds fell from 0.588 to 0.309. The mean D between
  measured training and held-out samples was 0.215. Generalization to an independent
  dataset remains untested.

## Performance

The test machine ran Linux under WSL with an i7-12700KF, an RTX 3080 and JAX 0.11.1.
Each configuration ran in three fresh processes. Wall time spans Python startup
through process exit, including input, preprocessing, fitting, initial compilation,
generation and array output. The timings exclude offline analysis, rendering and
OBJ compression. The table reports medians and the observed time ranges.

| Configuration | Time for 100 particles | Range | Speedup on same device | Peak RSS | Peak JAX device memory |
|---|---:|---:|---:|---:|---:|
| CPU original, degree 11 | 72.63 s | 71.15–73.29 s | 1.00× | 4,379 MiB | — |
| CPU P0, degree 11 | 13.48 s | 13.42–13.54 s | 5.39× | 925 MiB | — |
| CPU P0, degree 15 | 13.60 s | 13.46–13.61 s | 5.34× | 974 MiB | — |
| GPU original, degree 11 | 61.25 s | 60.28–61.43 s | 1.00× | 2,822 MiB | 476.3 MiB |
| GPU P0, degree 15 | 16.24 s | 16.18–19.36 s | 3.77× | 1,561 MiB | 132.6 MiB |

In the [CPU records](benchmark.csv) and [GPU records](gpu_benchmark.csv), `before`
denotes the original version, `after` the P0 defaults and `equal11` P0 at degree 11.
GPU runs still use the CPU for parsing, resampling, basis construction and PCA.
Device memory is the JAX allocator's peak usage with preallocation disabled.
It excludes other CUDA overhead.

Reusing the fitted P0 model took 2.22, 2.22 and 2.17 seconds on CPU. With the same
seed, every radius matched the corresponding value from the full run.

## Reproduce the main comparison

Run the following Bash commands from the repository root after placing the
[measured files](../../README.md#data-availability) in `data/generation/` as
`1.obj` through `100.obj`. GNU time records wall time and peak resident memory.
The original code fixes the seed and component count internally. Each version
uses its own source tree and output directory.

```bash
python -m pip install -e '.[jax]'
git worktree add --detach ../particle-baseline-50000cc 50000cc
base="$(cd ../particle-baseline-50000cc && pwd)"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu JAX_ENABLE_X64=0

run_particle_batch() {
    local src="$1" out="$2"
    shift 2
    PYTHONPATH="$src/src" /usr/bin/time -f 'seconds=%e peak_KiB=%M' \
        python "$src/scripts/generation/basic_usage.py" \
        --input_folder "$PWD/data/generation" --output_folder "$PWD/results/$out" \
        --backend jax --sampling fibonacci --num_generation_particles 100 \
        --resampling_points 1000 --sampling_points 316 --max_degree 15 "$@"
}

run_particle_batch "$base" before
run_particle_batch "$PWD" after --l_generation 15 --n_components 28 --seed 42
run_particle_batch "$PWD" equal11 --l_generation 11 --n_components 28 --seed 42
run_particle_batch "$PWD" cached --model_in results/after/model.npz --seed 42

for variant in before after equal11; do
    python scripts/generation/measure.py \
        "results/$variant/re_coor_fibonacci_sampling" "results/$variant/metrics.csv"
done
python -m unittest discover -s tests -v
```

For timing comparisons, repeat each generation command three times. For GPU runs,
install a CUDA-compatible JAX build and set `JAX_PLATFORMS=cuda` and
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. These commands reproduce the main runs
and the per-particle measurements for the generated groups. The parameter sweep
and holdout summaries come from separate experiments. Raw inputs, generated
meshes, fitted models and archives are stored separately from the repository.
