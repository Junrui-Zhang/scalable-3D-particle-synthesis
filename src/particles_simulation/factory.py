def get_simulator(backend="jax", sampling=False, **kwargs):
    """
    获取指定后端的风场模拟器
    
    参数:
        backend: 'jax' 或 'torch'
        sampling: 是否使用重采样
        **kwargs: 传递给模拟器的参数
    """
    if backend.lower() == "jax":
        if sampling:
            from .jax_backend.simulator_sampling import JaxParticlesSimulatorSampling
            return JaxParticlesSimulatorSampling(**kwargs)
        else:
            from .jax_backend.simulator import JaxParticlesSimulator
            return JaxParticlesSimulator(**kwargs)
    elif backend.lower() == "numpy":
        if sampling:
            from .numpy_backend.simulator_sampling import NumPyParticlesSimulatorSampling
            return NumPyParticlesSimulatorSampling(**kwargs)
        else:
            from .numpy_backend.simulator import NumPyParticlesSimulator
            return NumPyParticlesSimulator(**kwargs)
    else:
        raise ValueError(f"不支持的后端: {backend}")