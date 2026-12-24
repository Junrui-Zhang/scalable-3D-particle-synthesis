# Scalable 3D Particle Synthesis

A GPU-accelerated Python framework for **3D spherical harmonic (SH) particle modeling** and **morphology-preserving virtual particle generation**, built on **JAX** (`broadcasting` + `vmap` + `lax.cond` + `lax.scan`) with a synchronized **NumPy** CPU backend.

## Key Features

- **Dual Backends & Modular Packages**: `jax` (GPU/CPU) and `numpy` (CPU) backends split into [`particle_modeling`](src/particle_modeling) (FSHT/ISHT reconstruction) and [`particle_generation`](src/particle_generation) (virtual particle synthesis).
- **Morphology-Preserving Synthesis Pipeline**:
  - **Built-in Canonical Principal Axes Alignment**: Automatic SVD alignment (short → X, mid → Y, long → Z) with third-moment sign disambiguation on `.obj` loading—no manual pre-rotation required.
  - **Midpoint Equal-Area Grid & Padding-Safe KD-Tree**: Eliminates polar endpoint bias and placeholder contamination during resampling.
  - **Watertight Outward Fibonacci Meshes**: Shared genus-0 spherical triangulation (`V - E + F = 2`) with consistent outward normals and strictly positive signed volume.
  - **Local-Covariance KDE-PCA + Physical Guardrail**: Variance-preserving sampling (`K=60`, `m=12`, `h=0.80`) with a 512-point spherical probe guardrail for positive radii and convexity fidelity.
- **Morphological Validation Suite**: Automated CLI ([`scripts/verify_morphology.py`](scripts/verify_morphology.py)) and Notebook ([`scripts/validation_real_vs_virtual.ipynb`](scripts/validation_real_vs_virtual.ipynb)) verifying all five scale-invariant shape descriptors (`SI`, `RI`, `CI`, `EI`, `FI`).
- **GPU-Accelerated DEM Mechanical Validation**: Reproducible 3D granular column collapse benchmark ([`DEM-validation/`](DEM-validation)) using **Chrono::DEM-Engine (v3.2.0)** comparing ideal spheres, laser-scanned real aggregates, and generated virtual aggregates under paired initial states.

## Project Layout

- [`src/particle_generation/`](src/particle_generation) — Virtual particle synthesis (`jax_backend/`, `numpy_backend/`, `factory.py`).
- [`src/particle_modeling/`](src/particle_modeling) — SH particle reconstruction (`jax_backend/`, `numpy_backend/`, `factory.py`).
- [`scripts/generation/`](scripts/generation) — Generation CLI (`basic_usage.py`) and 3D viewers (`visualizer_fibonacci.py`, `visualizer_normal.py`).
- [`scripts/modeling/`](scripts/modeling) — Modeling CLI (`basic_usage.py`) and 3D viewers (`visualizer.py`, `visualizer_sampling.py`).
- [`scripts/verify_morphology.py`](scripts/verify_morphology.py) & [`scripts/validation_real_vs_virtual.ipynb`](scripts/validation_real_vs_virtual.ipynb) — Real-vs-virtual morphological validation tools (`scripts/PAA.ipynb` kept as a standalone alignment utility).
- [`DEM-validation/`](DEM-validation) — GPU-accelerated 3D granular column collapse DEM validation (`scripts/`, `clumps/`, `results/`, [`DEM-validation/README.md`](DEM-validation/README.md)).
- `data/`, `results/` — Local `.obj` inputs and generated outputs (gitignored).

## Installation

Python `>= 3.8` is required. From the repository root:

```bash
pip install -e .
```

Install core dependencies (`numpy`, `scipy`, `scikit-learn`), optional GPU/CPU `jax` ([JAX install guide](https://jax.readthedocs.io/en/latest/installation.html)), and validation/visualization libraries (`trimesh`, `pandas`, `matplotlib`, plus `open3d`/`pyvista` for interactive viewers).

## Usage

### Virtual Particle Generation

Place input `.obj` meshes in `./data/generation/` and generate 1,000 virtual aggregates (recommended degree-15 Fibonacci setup):

```bash
python scripts/generation/basic_usage.py \
  --backend jax \
  --sampling fibonacci \
  --resampling_points 1000 \
  --sampling_points 316 \
  --max_degree 15 \
  --l_generation 15 \
  --num_generation_particles 1000 \
  --input_folder ./data/generation \
  --output_folder ./results/generation
```

Outputs `./results/generation/re_coor_fibonacci_sampling/re_coor.npy` (`(N, 99856, 4)`) and shared `faces.npy` (`(199708, 3)`). Use `--backend numpy` for CPU execution or `--sampling normal` for theta-phi grid sampling.

Key arguments: `--backend` (`jax`|`numpy`), `--sampling` (`fibonacci`|`normal`), `--resampling_points` (FSHT, default `1000`), `--sampling_points` (ISHT, default `316`), `--max_degree` (FSHT `L`, default `15`), `--l_generation` (synthesis `L`, default `11`, recommended `15`), `--num_generation_particles` (default `100`), `--input_folder`, `--output_folder`.

### Particle Modeling (SH Reconstruction)

```bash
python scripts/modeling/basic_usage.py --backend jax            # standard
python scripts/modeling/basic_usage.py --backend jax --sampling # sampling-based
```

Key arguments: `--backend` (`jax`|`numpy`), `--sampling`, `--resampling_points` (`1000`), `--sampling_points` (`1000`), `--max_degree` (`20`), `--input_folder` (`./data/modeling`), `--output_folder` (`./results/modeling`).

### Morphological Validation & Interactive Viewers

```bash
python scripts/verify_morphology.py \
  --real_dir ./data/generation \
  --virtual_dir ./results/generation/re_coor_fibonacci_sampling \
  --output_dir ./results/validation_real_vs_virtual
```

- For full CDF/bar plots and CSV tables, run [`scripts/validation_real_vs_virtual.ipynb`](scripts/validation_real_vs_virtual.ipynb).
- For interactive 3D inspection, run the viewer scripts in [`scripts/generation/`](scripts/generation) or [`scripts/modeling/`](scripts/modeling) (`Left`/`Right`: switch particle; `Up`/`Down`: toggle centered vs. aligned view).

## Validation Summary

### Morphological Validation

Evaluated on **100 real `.obj` aggregates vs. 1,000 virtual aggregates** (`L = 15`, `K = 60`, Fibonacci sampling): all 5 indices pass two-sample and 1,000× balanced Bootstrap KS tests (`p > 0.05`), all Mean and ±1σ errors are `≤ 1.31%`, 5×5 inter-metric correlation similarity is `0.9925`, and 100% of meshes are watertight with strictly positive volume.

| Metric | Real (Mean ± SD) | Virtual (Mean ± SD) | Mean Err% | `p_direct` | `p_boot_mean` | Status |
|---|---:|---:|---:|---:|---:|---|
| **SI** | 0.8339 ± 0.0500 | 0.8430 ± 0.0489 | 1.09% | 0.1490 | 0.2644 | PASS |
| **RI** | 0.7822 ± 0.0733 | 0.7904 ± 0.0728 | 1.05% | 0.5361 | 0.3870 | PASS |
| **CI** | 0.9402 ± 0.0315 | 0.9406 ± 0.0246 | 0.04% | 0.1139 | 0.2602 | PASS |
| **EI** | 0.9064 ± 0.0477 | 0.9066 ± 0.0474 | 0.02% | 0.8711 | 0.4163 | PASS |
| **FI** | 0.7565 ± 0.1285 | 0.7539 ± 0.1243 | 0.34% | 0.9348 | 0.4238 | PASS |

<p align="center">
  <img src="img/validation-cdf-1x4.png" alt="CDF comparison of SI, RI, CI, EI, and FI" width="900"/><br/>
  <sub><em>Cumulative distribution comparison of SI, RI, CI, EI, and FI (100 real vs. 1,000 virtual aggregates).</em></sub>
</p>

### Mechanical Validation (3D Granular Column Collapse DEM)

To verify that generated virtual particles reproduce the macroscopic and micromechanical behavior of real aggregates, a paired **3D granular column collapse DEM benchmark** (1,000 particles per group, $D_{\mathrm{eq}} \sim \mathcal{U}(1.2, 3.6)\,\mathrm{mm}$, `15 × 15 mm` rigid container, bubble-packing multi-sphere clumps with $\phi = 135^\circ$ and $\rho = 0.25$) is conducted in **Chrono::DEM-Engine (v3.2.0)**. All three groups (`Sphere`, `Real`, `Virtual`) share an identical zero-penetration initial state and pass strict 3-checkpoint static equilibrium criteria.

| Metric | Sphere | Real | Virtual | `\|Virtual − Real\|` | Rel. Diff (%) |
|---|---:|---:|---:|---:|---:|
| **Stable repose angle $\theta_r$ (°)** | 14.21 | **32.00** | **31.64** | 0.35 | **1.10%** |
| **Runout distance $L_{98}$ (mm)** | 77.82 | **48.23** | **48.91** | 0.68 | **1.41%** |
| Final crest height $H_{99}$ (mm) | 22.11 | 30.36 | 30.14 | 0.22 | 0.73% |
| Mean particle displacement (mm) | 38.09 | 24.24 | 24.29 | 0.05 | 0.19% |
| Mean elastic friction mobilization $\bar{I}_m$ | 0.6517 | 0.7870 | 0.7735 | 0.0134 | 1.71% |
| High mobilization fraction $P(I_m \ge 0.8)$ (%) | 41.37 | 60.34 | 57.40 | 2.94 pp | 4.87% |

<sub><em>3D contact fabric principal direction difference between Real and Virtual: <strong>3.17°</strong>. Full protocols, micromechanical analysis, and reproducibility scripts are documented in <a href="DEM-validation/README.md"><code>DEM-validation/README.md</code></a>.</em></sub>

<p align="center">
  <img src="DEM-validation/results/comparison/collapse-3d-slopes.png" alt="Final 3D granular column collapse slopes for Sphere, Real, and Virtual particles" width="900"/><br/>
  <sub><em>Final collapsed 3D granular slopes colored by particle displacement magnitude: (a) spherical particles, (b) real laser-scanned particles, and (c) generated virtual particles.</em></sub>
</p>

## Benchmarks & Visual Examples

<p align="center">
  <img src="img/all-time-cost-Np.png" alt="Total time cost vs number of particles Np across sampling resolutions" width="560"/><br/>
  <sub><em>End-to-end time cost vs. number of particles (N<sub>p</sub>) across surface sampling resolutions (10<sup>3</sup>–10<sup>5</sup> points per particle).</em></sub>
</p>

<p align="center">
  <img src="img/reconstruction-view.png" alt="Reconstruction result" width="600"/><br/>
  <sub><em>3D particle spherical harmonic reconstruction example.</em></sub>
</p>

<p align="center">
  <img src="img/generated-particles-view.png" alt="Generated particles" width="600"/><br/>
  <sub><em>Generated virtual 3D particles example.</em></sub>
</p>

## Data Availability

Sample 3D particle `.obj` datasets can be downloaded from:
- Google Drive: https://drive.google.com/drive/folders/1r4uElStx9-dZwkjJ9hQq4AXWbhZcBwo8?usp=sharing
- Aliyun Drive: https://www.alipan.com/s/QtGvJ9EDhod

## License

Licensed under the [LICENSE](LICENSE) file in the repository root.
