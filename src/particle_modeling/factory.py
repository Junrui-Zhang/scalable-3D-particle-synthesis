from .modeler import ParticleModeler


def get_modeler(backend="jax", sampling=False, **kwargs):
    """Reconstruct the input meshes, optionally on a shared regular grid."""
    return ParticleModeler(backend=backend.lower(), sampling=sampling, **kwargs)
