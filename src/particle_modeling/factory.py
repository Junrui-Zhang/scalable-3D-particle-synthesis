def get_modeler(backend="jax", sampling=False, **kwargs):
    """
    获取指定后端的风场模拟器
    
    参数:
        backend: 'jax' 或 'torch'
        sampling: 是否使用重采样
        **kwargs: 传递给模拟器的参数
    """
    if backend.lower() == "jax":
        if sampling:
            from .jax_backend.modeler_sampling import JaxParticleModelerSampling
            return JaxParticleModelerSampling(**kwargs)
        else:
            from .jax_backend.modeler import JaxParticleModeler
            return JaxParticleModeler(**kwargs)
    elif backend.lower() == "numpy":
        if sampling:
            from .numpy_backend.modeler_sampling import NumPyParticleModelerSampling
            return NumPyParticleModelerSampling(**kwargs)
        else:
            from .numpy_backend.modeler import NumPyParticleModeler
            return NumPyParticleModeler(**kwargs)
    else:
        raise ValueError(f"不支持的后端: {backend}")