"""Fit or reload a shape model, then generate a library of radial meshes."""
import argparse
import time

from particle_generation import get_generator


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--backend", choices=["jax", "numpy"], default="jax")
    parser.add_argument("--sampling", dest="sampling_method", choices=["fibonacci", "normal"], default="fibonacci")
    parser.add_argument("--resampling_points", dest="resampling_num", type=int, default=1000,
                        help="Azimuth count N for the (N+2) by N midpoint transform")
    parser.add_argument("--sampling_points", dest="sampling_num", type=int, default=316,
                        help="Output size parameter S, yielding S² (Fibonacci) or S²+2 (normal) points")
    parser.add_argument("--max_degree", type=int, default=15, help="Forward transform degree")
    parser.add_argument("--l_generation", type=int, default=15, help="PCA and reconstruction degree")
    parser.add_argument("--num_generation_particles", type=int, default=100, help="Number of shapes")
    parser.add_argument("--n_components", type=int, default=28, help="PCA components")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--workers", type=int, default=-1, help="KD-tree query workers")
    parser.add_argument("--batch_size", type=int, default=10, help="Particles per batch")
    parser.add_argument("--input_folder", dest="folder", default="./data/generation", help="OBJ folder")
    parser.add_argument("--output_folder", dest="output_dir", default="./results/generation", help="Output folder")
    parser.add_argument("--model_in", help="Use saved model.npz instead of re-reading the OBJ files")
    generator = get_generator(**vars(parser.parse_args()))
    start = time.perf_counter()
    generator.run()
    print(f"Simulation completed, elapsed time: {time.perf_counter()-start:.4f} seconds")


if __name__ == "__main__":
    main()
