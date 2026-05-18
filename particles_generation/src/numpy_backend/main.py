from src.numpy_backend.generator_normal import NumPyParticlesGeneratorNormal

sim = NumPyParticlesGeneratorNormal(resampling_num=800, max_degree=20, sampling_num=316, l_generation=11,  num_generation_particles=100, folder="data_obj")
sim.run()