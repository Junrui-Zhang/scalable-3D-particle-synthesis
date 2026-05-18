# Particle Generation and Simulation Toolkit

This repository contains a Python toolkit for particle generation and particle-system simulation with support for multiple computation backends (NumPy and JAX). The codebase is split into two main pipelines: generation of particle coordinates and assemblies (`particles_generation`), and dynamic simulation of particles using generated data (`particles_simulation`). The project also includes Jupyter notebooks and example data for Particle Angular Analysis (PAA).

Key features
- Backend-agnostic implementation with `numpy` and optional `jax` acceleration.
- Separate generation and simulation modules for modular use and comparison.
- Example scripts and visualization utilities to reproduce results and inspect outputs.
- Workflow note: before generating virtual particles from existing particles, perform principal-axis rotation in PAA first.

Repository overview (important paths)
- `PAA`: Jupyter notebook and example data for Particle Angular Analysis. See [PAA/PAA.ipynb](PAA/PAA.ipynb).
- `particles_generation`: generation utilities and scripts (see [particles_generation/scripts](particles_generation/scripts)).
- `particles_simulation`: simulation utilities and scripts (see [particles_simulation/scripts](particles_simulation/scripts)).
- `pyproject.toml`: project metadata and dependencies.
- `LICENSE`: project license at the repository root.

Example data and results directories
- Generation outputs: [particles_generation/results](particles_generation/results)
- Simulation outputs: [particles_simulation/results](particles_simulation/results)

Install & Quick Start
1. From the repository root (optionally in a virtual environment):

```bash
pip install -e .
```

2. If you plan to use the `jax` backend with GPU support, follow JAX's official installation guide for the appropriate CUDA/CUDNN combinations. CPU-only usage works with the CPU builds.

Running examples
- Generation example (module form):

```bash
python -m particles_generation.scripts.basic_usage
# if the script supports a backend flag:
python -m particles_generation.scripts.basic_usage --backend jax
```

- Simulation example:

```bash
python -m particles_simulation.scripts.basic_usage
```

Visualization & Notebooks
- Open and run [PAA/PAA.ipynb](PAA/PAA.ipynb) to explore the PAA workflow and visual examples.
- Visualization scripts are available in both modules, for example [particles_generation/scripts/visualizer_fibonacci_sampling.py](particles_generation/scripts/visualizer_fibonacci_sampling.py) and [particles_simulation/scripts/visualizer.py](particles_simulation/scripts/visualizer.py).

Figures

- FSHT time cost vs. number of particles N:

<img src="img/SH-time-cost-N.png" alt="FSHT time cost vs N" width="600"/>

- FSHT time cost vs. resampling points Np:

<img src="img/SH-time-cost-Np.png" alt="FSHT time cost vs Np" width="600"/>

- FSHT time cost vs. max degree L:

<img src="img/SH-time-cost-l.png" alt="FSHT time cost vs L" width="600"/>

- Reconstruction result example:

<img src="img/reconstruction-view.png" alt="Reconstruction result" width="600"/>

- Generated particles example:

<img src="img/generated-particles-view.png" alt="Generated particles" width="600"/>

Visualizer controls
- In the visualizer interface, use the left/right arrow keys to switch particle order (index).
- Use the up/down arrow keys to toggle whether the original particle and the simulated/generated particle are centered/aligned.

Data and results
- Example generation outputs are stored under [particles_generation/results](particles_generation/results).
- Simulation outputs are under [particles_simulation/results](particles_simulation/results).

Contributing
- Issues and pull requests are welcome. Please open an issue describing planned changes before submitting larger PRs.

License
- This project is licensed under the terms in the repository root [LICENSE](LICENSE).

Support
- For questions or help running the code, please open an issue in this repository or inspect the example scripts for usage details.
