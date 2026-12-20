"""Reconstruct each OBJ on its own vertex directions or a regular sphere."""
import argparse
import logging
import time

from particle_modeling import get_modeler


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--backend", choices=["jax", "numpy"], default="jax")
    parser.add_argument("--sampling", action="store_true", help="Use the shared regular mesh")
    parser.add_argument("--resampling_points", dest="resampling_num", type=int, default=1000,
                        help="Azimuth samples N for the (N+2) by N integration grid")
    parser.add_argument("--sampling_points", dest="sampling_num", type=int, default=1000,
                        help="Output size S for a regular mesh with S²+2 vertices under --sampling")
    parser.add_argument("--max_degree", type=int, default=20, help="Maximum degree L")
    parser.add_argument("--degree_mode", choices=["fixed", "auto"], default="fixed",
                        help="Use max_degree or the legacy axial-height heuristic")
    parser.add_argument("--batch_size", type=int, default=8, help="Meshes per transform batch")
    parser.add_argument("--workers", type=int, default=-1, help="KDTree workers, -1 for all CPUs")
    parser.add_argument("--input_folder", dest="folder", default="./data/modeling", help="OBJ folder")
    parser.add_argument("--output_folder", dest="output_dir", default="./results/modeling", help="Output folder")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    modeler = get_modeler(**vars(parser.parse_args()))
    start = time.perf_counter()
    modeler.run()
    logging.info("Total time including input and output: %.2f s", time.perf_counter() - start)


if __name__ == "__main__":
    main()
