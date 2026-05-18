
import os
import time
import argparse
import logging

import numpy as np
from ..src import get_simulator

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def main():
    """Main program entry point."""
    # Create 3D particles generator

    arg_parser = argparse.ArgumentParser(description="3D Particles generator example")
    arg_parser.add_argument(
        "--backend",
        type=str,
        choices=["jax", "numpy"],
        default="jax",
        help="Choose backend library: jax or numpy (default: jax)",
    )
    arg_parser.add_argument(
        "--sampling",
        type=str,
        choices=["fibonacci", "normal"],
        default="fibonacci",
        help="Use sampling method: fibonacci or normal (default: fibonacci)",
    )
    arg_parser.add_argument(
        "--resampling_points",
        type=int,
        default=1000,
        help="Number of resampling points for FSHT (default: 1000)",
    )
    arg_parser.add_argument(
        "--sampling_points",
        type=int,
        default=316,
        help="Number of sampling points for ISHT (default: 316)",
    )
    arg_parser.add_argument(
        "--max_degree",
        type=int,
        default=15,
        help="Max degree of SH for the FSHT (default: 15)",
    )
    arg_parser.add_argument(
        "--l_generation",
        type=int,
        default=11,
        help="Max degree of SH for the generation of particles (default: 11)",
    )
    arg_parser.add_argument(
        "--num_generation_particles",
        type=int,
        default=100,
        help="Number of particles to generate (default: 100)",
    )
    arg_parser.add_argument(
        "--input_folder",
        type=str,
        default="particles_generation/data_obj",
        help="Folder to save intermediate data (default: data_obj)",
    )
    arg_parser.add_argument(
        "--output_folder",
        type=str,
        default="particles_generation/results",
        help="Folder to save output data (default: results)"
    )



    args = arg_parser.parse_args()
    backend = args.backend
    sampling_method = args.sampling  # Set to True if you want to use the sampling-based simulator
    p = args.resampling_points
    pc = args.sampling_points
    L = args.max_degree
    l_generation = args.l_generation
    num_generation_particles = args.num_generation_particles
    input_folder = args.input_folder
    output_folder = args.output_folder


    logging.info(f"Using backend: {backend}")
    simulator = get_simulator(backend=backend, sampling_method=sampling_method, resampling_num=p,  max_degree=L, sampling_num=pc, l_generation=l_generation, num_generation_particles=num_generation_particles, folder=input_folder, output_dir=output_folder)

    start_time = time.time()
    simulator.run()


    elapsed_time = time.time() - start_time

    logging.info(f"Simulation completed, elapsed time: {elapsed_time:.2f} seconds")





if __name__ == "__main__":
    main()
