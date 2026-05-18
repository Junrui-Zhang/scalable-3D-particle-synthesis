def get_simulator(backend="jax", sampling_method="fibonacci", **kwargs):
    """
    获取指定后端的风场模拟器
    
    参数:
        backend: 'jax' 或 'torch'
        sampling_method: 采样方法，'fibonacci' 或 'normal'
        **kwargs: 传递给模拟器的参数
    """
    if backend.lower() == "jax":
        if sampling_method == "fibonacci":
            from .jax_backend.generator_fibonacci import JaxParticlesGeneratorFibonacci
            return JaxParticlesGeneratorFibonacci(**kwargs)
        else:
            from .jax_backend.generator_normal import JaxParticlesGeneratorNormal
            return JaxParticlesGeneratorNormal(**kwargs)
    elif backend.lower() == "numpy":
        if sampling_method == "fibonacci":
            from .numpy_backend.generator_fibonacci import NumPyParticlesGeneratorFibonacci
            return NumPyParticlesGeneratorFibonacci(**kwargs)
        else:
            from .numpy_backend.generator_normal import NumPyParticlesGeneratorNormal
            return NumPyParticlesGeneratorNormal(**kwargs)
    else:
        raise ValueError(f"不支持的后端: {backend}")