def get_generator(backend="jax", sampling_method="fibonacci", **kwargs):
    """Choose the array backend and output mesh. Both paths share the same model."""
    from .generator import ParticleGenerator
    return ParticleGenerator(backend=backend.lower(), sampling_method=sampling_method, **kwargs)
