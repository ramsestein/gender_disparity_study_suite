# Lazy imports para evitar cargar dependencias pesadas (torch/sklearn) al importar el paquete


def __getattr__(name: str):
    mapping = {
        "BayesianModule": ".bayesian",
        "ClusteringModule": ".clustering",
        "EffectSizesModule": ".effect_sizes",
        "GenderBiasModule": ".gender_bias",
        "InterruptionModule": ".interruption",
        "MixedEffectsModule": ".mixed_effects",
        "RegressionModule": ".regression",
    }
    if name in mapping:
        import importlib

        module = importlib.import_module(mapping[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BayesianModule",
    "ClusteringModule",
    "EffectSizesModule",
    "GenderBiasModule",
    "InterruptionModule",
    "MixedEffectsModule",
    "RegressionModule",
]
