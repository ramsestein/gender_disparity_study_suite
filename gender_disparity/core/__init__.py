# Lazy imports para evitar cargar dependencias pesadas (torch/sklearn)
# al importar submodulos individuales como core.base

_base_exports = {"BaseStep": ".base", "PipelineResult": ".base", "StepResult": ".base"}
_step_exports = {
    "AudioExtractor": ".extractor",
    "AudioNormalizer": ".normalizer",
    "Diarizer": ".diarizer",
    "Transcriber": ".transcriber",
    "GenderClassifier": ".gender_classifier",
    "ReportGenerator": ".reporter",
    "PipelineOrchestrator": ".pipeline",
}
_all_mapping = {**_base_exports, **_step_exports}


def __getattr__(name: str):
    if name in _all_mapping:
        import importlib

        module = importlib.import_module(_all_mapping[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_all_mapping.keys())
