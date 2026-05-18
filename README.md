# Scalable-3D-particle-synthesis: A high-performance, GPU-accelerated framework for fast and scalable 3D particle generation.

This repository provides a Python toolkit for particle generation and particle-system simulation. It currently supports two backends, NumPy and JAX, and splits the workflow into two independent packages:

- `particles_generation` for generating particle coordinates and assemblies.
- `particles_simulation` for simulating particles from prepared inputs.

The repo also includes visualization scripts, a Particle Angular Analysis notebook, sample inputs, and saved results.

## Highlights

- Two backends: `numpy` and optional `jax`.
- Two generation modes: `fibonacci` and `normal`.
- Two simulation modes: standard and sampling-based.
- Example scripts for reproducible runs and visual inspection.

## Project Layout

- [src/particles_generation](src/particles_generation) contains the generation package.
- [src/particles_simulation](src/particles_simulation) contains the simulation package.
- [scripts/generation/basic_usage.py](scripts/generation/basic_usage.py) is the generation example entry point.
- [scripts/simulation/basic_usage.py](scripts/simulation/basic_usage.py) is the simulation example entry point.
- [scripts/PAA.ipynb](scripts/PAA.ipynb) contains the PAA notebook.
- [data](data) stores input data used by the scripts.
- [results](results) stores generated outputs.
- [img](img) stores figures used in this README.

## Installation

From the repository root:

```bash
pip install -e .
```

If you want to use the JAX backend, install the appropriate JAX build for your platform. CPU-only usage works with the standard CPU packages.

## Usage

### Generation

Run the generation example with the default JAX backend and Fibonacci sampling:

```bash
python scripts/generation/basic_usage.py
```

Common options:

```bash
python scripts/generation/basic_usage.py --backend numpy
python scripts/generation/basic_usage.py --backend jax --sampling normal
python scripts/generation/basic_usage.py --resampling_points 1000 --sampling_points 316 --max_degree 15
```

Main arguments:

- `--backend`: `jax` or `numpy`.
- `--sampling`: `fibonacci` or `normal`.
- `--resampling_points`: number of resampling points for FSHT.
- `--sampling_points`: number of sampling points for ISHT.
- `--max_degree`: maximum spherical-harmonic degree for FSHT.
- `--l_generation`: maximum spherical-harmonic degree for particle generation.
- `--num_generation_particles`: number of particles to generate.
- `--input_folder`: intermediate input folder, default `./data/generation`.
- `--output_folder`: output folder, default `./results/generation`.

### Simulation

Run the simulation example with the default JAX backend:

```bash
python scripts/simulation/basic_usage.py
```

Sampling-based simulation:

```bash
python scripts/simulation/basic_usage.py --sampling
```

Main arguments:

- `--backend`: `jax` or `numpy`.
- `--sampling`: enable the sampling-based simulator.
- `--resampling_points`: number of resampling points for FSHT.
- `--sampling_points`: number of sampling points for ISHT.
- `--max_degree`: maximum spherical-harmonic degree for FSHT.
- `--input_folder`: intermediate input folder, default `./data/simulation`.
- `--output_folder`: output folder, default `./results/simulation`.

## Visualization

- [scripts/generation/visualizer_fibonacci.py](scripts/generation/visualizer_fibonacci.py)
- [scripts/generation/visualizer_normal.py](scripts/generation/visualizer_normal.py)
- [scripts/simulation/visualizer.py](scripts/simulation/visualizer.py)
- [scripts/simulation/visualizer_sampling.py](scripts/simulation/visualizer_sampling.py)

Visualizer controls:

- Use the left and right arrow keys to switch particle order.
- Use the up and down arrow keys to toggle whether the original particle and the simulated/generated particle are centered or aligned.

## Example Outputs

Example outputs are stored under [results/generation](results/generation) and [results/simulation](results/simulation).

## Figures

FSHT time cost vs. number of particles N:

<img src="img/SH-time-cost-N.png" alt="FSHT time cost vs N" width="600"/>

FSHT time cost vs. resampling points Np:

<img src="img/SH-time-cost-Np.png" alt="FSHT time cost vs Np" width="600"/>

FSHT time cost vs. max degree L:

<img src="img/SH-time-cost-l.png" alt="FSHT time cost vs L" width="600"/>

Reconstruction result example:

<img src="img/reconstruction-view.png" alt="Reconstruction result" width="600"/>

Generated particles example:

<img src="img/generated-particles-view.png" alt="Generated particles" width="600"/>

## Notes

- The generation and simulation pipelines are now separate, so use the matching script for the task you want to run.
- The top-level package exposed by editable install is based on the `src` layout and can be imported after `pip install -e .`.
- When generating virtual particles from existing particles, always use [scripts/PAA.ipynb](scripts/PAA.ipynb) to rotate the principal axes of the original particles first; this project currently only supports `.obj` files as the original input format.
- The project is licensed under the repository root [LICENSE](LICENSE).
