from src.jax_backend.generator_normal import JaxParticlesGeneratorNormal

sim = JaxParticlesGeneratorNormal(resampling_num=1000, max_degree=15, sampling_num=316, l_generation=11,  num_generation_particles=100, folder="data_obj")
sim.run()