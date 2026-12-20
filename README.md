# Scalable 3D particle synthesis

Fit PCA shape models from centered OBJ surfaces, generate dimensionless radial
meshes, and reconstruct measured particles. The public entry points are
`particle_generation.get_generator` and `particle_modeling.get_modeler`.
The shared transform and geometry code lives in `particle_core`. The two
backends select NumPy or JAX for batched numerical contractions. OBJ input,
nearest-neighbor searches, normalized basis construction and PCA run on CPU.

## Install and run

From the repository root, extract the data archive so that `data/generation`
and `data/modeling` contain OBJ files. Install the NumPy dependencies with
`pip install -e .`, or use the JAX extra for the default CLI backend.

```bash
pip install -e '.[jax]'
python scripts/generation/basic_usage.py --output_folder results/p0
python scripts/modeling/basic_usage.py --backend numpy
python scripts/modeling/basic_usage.py --sampling --degree_mode auto
```

For CPU-only JAX set `JAX_PLATFORMS=cpu`. For CUDA install a JAX build
appropriate to the GPU and driver. For double precision set `JAX_ENABLE_X64=1`.
Each CLI accepts `--help`. The independent SciPy reference requires
`pip install -e '.[reference]'`. Interactive PyVista scripts use the viewer extra.

## Generation

The default uses 100 draws, seed 42, L=15 for the transform and synthesis,
and K=28. File names need not be continuous numbers. At least K+1 observations
and some nonzero training variation are required. The input folder is used
as supplied. Remove duplicate geometries or split by object identity for
held-out evaluation.

1. Center each shape on the vertex mean. Align the covariance axes in
   increasing variance order to X/Y/Z. Use third moments to choose X and Z
   signs and complete a right-handed frame. Near equal eigenvalues and
   symmetric shapes can have ambiguous orientations.
2. Query a directional KD-tree of actual finite nonzero samples. A single
   radius per direction assumes a star-shaped surface. The nearest vertex
   rule approximates the surface and does not repair a mesh.
3. With `--resampling_points N`, the forward integral uses (N+2) by N
   midpoint samples in cos(theta) and periodic samples in phi. Project the
   azimuthal modes once per order and contract against normalized associated
   Legendre factors. Choose N at least 2L+1 and verify convergence at the
   required geometry resolution.
4. Keep coefficients through `--l_generation` before row L2 normalization.
   This controls radial energy, not volume. Draw unmodified Gaussian scores
   with the fitted PCA variances. Each output is evaluated in blocks.
   Redraw only for nonfinite or nonpositive sampled radii, at most ten times.
   Positivity checks on finite directions do not guarantee global convexity.

With `--sampling_points S`, Fibonacci uses S² vertices, and `--sampling normal`
uses S² interior vertices plus two unique poles. The unit template is oriented
outward. Each mesh folder contains `re_coor.npy` (particle, vertex, XYZR),
`faces.npy` (shared, zero-based triangles), and `coefficients.npy`.
The parent contains `run.json` with settings, rejection counts and timings,
and `model.npz` with source names, measured coefficients and PCA parameters.

```bash
python scripts/generation/basic_usage.py --model_in results/p0/model.npz --seed 43 --output_folder results/p0_seed43
python scripts/generation/export_obj.py results/p0/re_coor_fibonacci_sampling results/p0/shapes.zip
python scripts/generation/measure.py results/p0/re_coor_fibonacci_sampling results/p0/metrics.csv
```

A saved fit is explicit. It bypasses reading inputs and expects the same N,
L, synthesis degree and K. Use a new output directory to preserve prior runs.
OBJ indices in the ZIP filenames are zero-based. No dimensional grain-size
distribution is imposed. Keep the same reference origin when comparing
shape metrics. RI_cos uses a unit radial vector, RI_length retains length
units. Dent measures the relative gap to the convex hull along the shortest
sampled radius. Volume sums absolute tetrahedra, so interpret volume-based
metrics cautiously on open or non-star-shaped meshes.

## Modeling and tests

Modeling retains the input frame. Fixed degree (default 20) avoids coupling
quadrature to axial overshoot. Optional auto mode retains the old 105%
height heuristic, bounds it by L and falls back to L when it never triggers.
Original-direction outputs are padded to the longest particle. Slice with
`vertex_counts.npy` before analysis. Both modes record `degrees.npy` and
`sources.json`. Shared regular meshes use the same unique-pole convention
as generation.

```bash
python -m unittest discover -s tests -v
python scripts/benchmark_fsht.py --size 200 --degree 15 --repeat 3
```

## Comparing with the original

The previous source is commit `50000cc`. Its generation example defaults
to L=11 for synthesis and a staged score distribution. Preserve separate
output folders, run both checkouts with their own src on PYTHONPATH, and
use identical inputs. Include process startup, preprocessing, device transfers
and saving for end-to-end measurements. To control for output degree also run
this version with `--l_generation 11`. Public factories are preserved. The old
private backend modules are superseded by the shared implementation and are
available in the original checkout.

## Visualization

- [scripts/generation/visualizer_fibonacci.py](scripts/generation/visualizer_fibonacci.py)
- [scripts/generation/visualizer_normal.py](scripts/generation/visualizer_normal.py)
- [scripts/modeling/visualizer.py](scripts/modeling/visualizer.py)
- [scripts/modeling/visualizer_sampling.py](scripts/modeling/visualizer_sampling.py)

Visualizer controls:

- Use the left and right arrow keys to switch particle order.
- Use the up and down arrow keys to toggle whether the original particle and the modeled/generated particle are centered or aligned.

## Data Availability

Sample 3D particle data for research can be downloaded from either Google Drive or Aliyun Drive:

- https://drive.google.com/drive/folders/1r4uElStx9-dZwkjJ9hQq4AXWbhZcBwo8?usp=sharing
- https://www.alipan.com/s/QtGvJ9EDhod


## License

See [LICENSE](LICENSE) for GPL-3.0 terms.
