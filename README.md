# Scalable 3D Particle Synthesis

A high-performance, GPU-accelerated Python framework for **3D spherical harmonic (SH) particle modeling** and **morphology-preserving virtual particle generation**.

Powered by **JAX** (`broadcasting` + `vmap` + `lax.cond` + `lax.scan`) with a synchronized **NumPy** reference backend, this toolkit decomposes real 3D scanned particles (`.obj`) into spherical harmonic coefficients and synthesizes large ensembles of watertight, statistically faithful virtual 3D particles for granular mechanics, DEM simulations, and mesoscale material modeling.

---

## Highlights

- **Dual Backends**: High-throughput GPU/CPU parallelization via `jax` and a matching `numpy` CPU backend.
- **Modular Architecture**: Two independent installable packages under `src/`:
  - [`particle_modeling`](src/particle_modeling): Forward/inverse spherical harmonic (FSHT/ISHT) reconstruction (`standard` and `sampling` modes).
  - [`particle_generation`](src/particle_generation): Statistical synthesis of virtual 3D particles (`fibonacci` and `normal` spherical sampling).
- **Morphology-Preserving Generation Pipeline**:
  - **Built-in Canonical Principal Axes Alignment**: Automatically aligns input `.obj` meshes via SVD (short → X, intermediate → Y, long → Z) with right-handed third-moment sign disambiguation—no manual pre-rotation step required.
  - **Midpoint Equal-Area Grid & Padding-Safe KD-Tree Resampling**: Eliminates north/south polar endpoint bias and filters out padding placeholders prior to nearest-neighbor queries.
  - **Watertight Outward-Oriented Fibonacci Meshes**: Shared spherical triangulation (`V - E + F = 2`) with consistent outward face winding and strictly positive signed volume across all generated particles.
  - **Local-Covariance KDE-PCA Sampling with Physical Guardrails**: Preserves higher-order morphological variance (`n_components=60`, `n_neighbors=12`, `bandwidth=0.80`) with a 512-point spherical probe guardrail for positive radii and convexity fidelity.
- **End-to-End Morphological Validation Suite**: Automated CLI ([`scripts/verify_morphology.py`](scripts/verify_morphology.py)) and publication-grade Notebook ([`scripts/validation_real_vs_virtual.ipynb`](scripts/validation_real_vs_virtual.ipynb)) evaluating all five scale-invariant shape descriptors (`SI`, `RI`, `CI`, `EI`, `FI`) with balanced Bootstrap KS tests and ±1σ error bands.

---

## Repository Structure

```text
.
├── src/
│   ├── particle_generation/          # Virtual 3D particle synthesis package
│   │   ├── factory.py
│   │   ├── jax_backend/              # JAX vmap/scan GPU-accelerated backend
│   │   └── numpy_backend/            # NumPy CPU reference backend
│   └── particle_modeling/            # 3D particle SH reconstruction package
│       ├── factory.py
│       ├── jax_backend/
│       └── numpy_backend/
├── scripts/
│   ├── generation/
│   │   ├── basic_usage.py            # CLI entry point for virtual particle generation
│   │   ├── visualizer_fibonacci.py   # Interactive 3D viewer (Fibonacci sampling)
│   │   └── visualizer_normal.py      # Interactive 3D viewer (Normal grid sampling)
│   ├── modeling/
│   │   ├── basic_usage.py            # CLI entry point for particle modeling
│   │   ├── visualizer.py             # Interactive 3D viewer (standard modeling)
│   │   └── visualizer_sampling.py    # Interactive 3D viewer (sampling-based modeling)
│   ├── verify_morphology.py          # Standalone CLI morphological verification script
│   ├── validation_real_vs_virtual.ipynb  # End-to-end validation & publication plotting notebook
│   └── PAA.ipynb                     # Standalone Principal Axes Alignment notebook (legacy utility)
├── img/                              # Figures for benchmarks and morphological validation
├── data/                             # Input .obj meshes (gitignored; see Data Availability)
├── results/                          # Generated outputs and validation reports (gitignored)
├── pyproject.toml
└── LICENSE
```

---

## Installation

Python `>= 3.8` is required. Install the package in editable mode from the repository root:

```bash
pip install -e .
```

### Dependencies

- **Core**: `numpy`, `scipy`, `scikit-learn`
- **GPU / JAX Backend (recommended)**: Install the `jax` build matching your platform (CPU or CUDA GPU; see the [JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)).
- **Validation & Visualization**: `trimesh`, `pandas`, `matplotlib` (plus `open3d` / `pyvista` if using interactive 3D visualizers).

---

## Usage

### 1. Virtual Particle Generation

Place your scanned 3D `.obj` particle meshes in `./data/generation/` (e.g., `1.obj` – `100.obj`).

Generate **1,000 virtual aggregates** with the recommended degree-15 Fibonacci spherical sampling (JAX backend):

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

Outputs are written to `./results/generation/re_coor_fibonacci_sampling/`:
- `re_coor.npy`: Vertex coordinates and radii of shape `(N_particles, N_vertices, 4)` (`[x, y, z, r]`).
- `faces.npy`: Shared outward-oriented triangle connectivity of shape `(N_faces, 3)`.

Additional backend and sampling modes:

```bash
# NumPy CPU backend
python scripts/generation/basic_usage.py --backend numpy

# Normal theta-phi grid sampling
python scripts/generation/basic_usage.py --backend jax --sampling normal
```

| Argument | Default | Description |
|---|---|---|
| `--backend` | `jax` | Compute backend: `jax` or `numpy` |
| `--sampling` | `fibonacci` | Surface sampling scheme: `fibonacci` or `normal` |
| `--resampling_points` | `1000` | Number of resampling points for FSHT |
| `--sampling_points` | `316` | Sampling resolution parameter for ISHT (`316² = 99,856` Fibonacci vertices) |
| `--max_degree` | `15` | Maximum spherical harmonic degree `L` for FSHT |
| `--l_generation` | `11` | Maximum SH degree for synthesis (recommended: `15`) |
| `--num_generation_particles` | `100` | Number of virtual particles to synthesize |
| `--input_folder` | `./data/generation` | Input folder containing `.obj` meshes |
| `--output_folder` | `./results/generation` | Output directory for generated arrays |

### 2. Particle Modeling (SH Reconstruction)

Reconstruct individual particles from `./data/modeling/`:

```bash
# Standard modeling
python scripts/modeling/basic_usage.py --backend jax

# Sampling-based modeling
python scripts/modeling/basic_usage.py --backend jax --sampling
```

| Argument | Default | Description |
|---|---|---|
| `--backend` | `jax` | Compute backend: `jax` or `numpy` |
| `--sampling` | `False` | Enable sampling-based reconstruction |
| `--resampling_points` | `1000` | Resampling points for FSHT |
| `--sampling_points` | `1000` | Sampling points for ISHT |
| `--max_degree` | `20` | Maximum SH degree for FSHT |
| `--input_folder` | `./data/modeling` | Input folder containing `.obj` meshes |
| `--output_folder` | `./results/modeling` | Output directory |

### 3. Morphological Validation (Real vs. Virtual)

Run the standalone CLI verification script to evaluate all five scale-invariant shape indices—**Sphericity (`SI`)**, **Roundness (`RI`)**, **Convexity (`CI`)**, **Elongation (`EI`)**, and **Flatness (`FI`)**—along with two-sample KS tests, 1,000× balanced Bootstrap KS tests, and ±1σ error bands:

```bash
python scripts/verify_morphology.py \
  --real_dir ./data/generation \
  --virtual_dir ./results/generation/re_coor_fibonacci_sampling \
  --output_dir ./results/validation_real_vs_virtual
```

For full visual inspection and publication-ready plots (1×4 & 2×2 CDFs, 1×5 Mean ±1σ bar chart, 5-axis normalized radar chart, and CSV exports), run [`scripts/validation_real_vs_virtual.ipynb`](scripts/validation_real_vs_virtual.ipynb).

### 4. Interactive Visualization

- Generation viewers: [`scripts/generation/visualizer_fibonacci.py`](scripts/generation/visualizer_fibonacci.py), [`scripts/generation/visualizer_normal.py`](scripts/generation/visualizer_normal.py)
- Modeling viewers: [`scripts/modeling/visualizer.py`](scripts/modeling/visualizer.py), [`scripts/modeling/visualizer_sampling.py`](scripts/modeling/visualizer_sampling.py)

Keyboard controls:
- `Left` / `Right` arrow keys: Switch particle index.
- `Up` / `Down` arrow keys: Toggle centered vs. side-by-side comparison alignment.

---

## Morphological Validation Results

Verified on **100 real laser-scanned crushed aggregates** vs. **1,000 generated virtual aggregates** (`L = 15`, `K = 60`, `m = 12`, `h = 0.80`, Fibonacci sampling):

### Statistical Equivalence (Two-Sample KS & 1,000× Balanced Bootstrap KS)

| Metric | Real (Mean ± SD) | Virtual (Mean ± SD) | Mean Err% | +1σ Err% | -1σ Err% | `KS_direct` | `p_direct` | `p_boot_mean` | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **SI** (Sphericity) | 0.8339 ± 0.0500 | 0.8430 ± 0.0489 | 1.09% | 0.90% | 1.31% | 0.1180 | 0.1490 | 0.2644 | **PASS** |
| **RI** (Roundness) | 0.7822 ± 0.0733 | 0.7904 ± 0.0728 | 1.05% | 0.90% | 1.23% | 0.0830 | 0.5361 | 0.3870 | **PASS** |
| **CI** (Convexity) | 0.9402 ± 0.0315 | 0.9406 ± 0.0246 | 0.04% | 0.67% | 0.80% | 0.1240 | 0.1139 | 0.2602 | **PASS** |
| **EI** (Elongation) | 0.9064 ± 0.0477 | 0.9066 ± 0.0474 | 0.02% | 0.02% | 0.05% | 0.0610 | 0.8711 | 0.4163 | **PASS** |
| **FI** (Flatness) | 0.7565 ± 0.1285 | 0.7539 ± 0.1243 | 0.34% | 0.76% | 0.26% | 0.0550 | 0.9348 | 0.4238 | **PASS** |

- **Mesh integrity**: 100% of generated particles are watertight genus-0 surfaces (`V - E + F = 2`) with strictly positive signed volume, zero degenerate triangles, and zero polar artifacts.
- **Multivariate fidelity**: Inter-metric 5×5 Pearson correlation similarity is `0.9925` (`MAE = 0.047`); Zingg shape classes match within 1.0% (Real: 76% Equant / 24% Oblate vs. Virtual: 75% Equant / 25% Oblate).

### Validation Figures

**3D visual comparison (Real scanned `.obj` vs. Virtual generated aggregates across the shape spectrum):**

<img src="img/visual-3d-real-vs-virtual.png" alt="3D visual comparison: real vs virtual aggregates" width="760"/>

**Cumulative distribution functions (`1×4` CDF comparison):**

<img src="img/validation-cdf-1x4.png" alt="CDF comparison of SI, RI, CI, EI, and FI" width="760"/>

**Mean ±1σ bar comparison and 5-axis normalized radar chart:**

<p>
  <img src="img/error-distribution-bar.png" alt="Mean and 1-sigma bar comparison" width="520"/>
  <img src="img/validation-radar.png" alt="5-axis normalized morphology radar chart" width="280"/>
</p>

---

## Performance Benchmarks & Examples

**FSHT time cost vs. number of particles (`N`), resampling points (`Np`), and maximum degree (`L`):**

<p>
  <img src="img/SH-time-cost-N.png" alt="FSHT time cost vs N" width="260"/>
  <img src="img/SH-time-cost-Np.png" alt="FSHT time cost vs Np" width="260"/>
  <img src="img/SH-time-cost-l.png" alt="FSHT time cost vs L" width="260"/>
</p>

**Reconstruction and generated particle views:**

<p>
  <img src="img/reconstruction-view.png" alt="Reconstruction result" width="380"/>
  <img src="img/generated-particles-view.png" alt="Generated particles" width="380"/>
</p>

---

## Data Availability

Sample 3D particle `.obj` datasets for research can be downloaded from either Google Drive or Aliyun Drive:

- Google Drive: https://drive.google.com/drive/folders/1r4uElStx9-dZwkjJ9hQq4AXWbhZcBwo8?usp=sharing
- Aliyun Drive: https://www.alipan.com/s/QtGvJ9EDhod

After downloading, place the `.obj` files into `./data/generation/` (for synthesis) or `./data/modeling/` (for reconstruction).

---

## License

This project is licensed under the terms of the [LICENSE](LICENSE) file in the repository root.
