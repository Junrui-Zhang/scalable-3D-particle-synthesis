from simulator_sampling import JaxParticlesSimulatorSampling

sim = JaxParticlesSimulatorSampling(resampling_num=800, max_degree=20, sampling_num=800, folder="data_obj")
sim.run()