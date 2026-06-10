"""
Orquestador del pipeline completo: coordina los 6 pasos segun la configuracion del proyecto.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from gender_disparity.config.models import ProjectConfig
from gender_disparity.stats.engine import StatsEngine
from gender_disparity.utils.logging_config import configure_logging

from .base import PipelineResult, StepResult
from .diarizer import Diarizer
from .extractor import AudioExtractor
from .gender_classifier import GenderClassifier
from .normalizer import AudioNormalizer
from .reporter import ReportGenerator
from .speaker_consolidator import SpeakerConsolidator
from .transcriber import Transcriber

STEP_MAP = {
    "extract": AudioExtractor,
    "normalize": AudioNormalizer,
    "diarize": Diarizer,
    "consolidate": SpeakerConsolidator,
    "transcribe": Transcriber,
    "classify": GenderClassifier,
    "report": ReportGenerator,
    "stats": StatsEngine,
}


class PipelineOrchestrator:
    """Ejecuta el pipeline de audio completo para un proyecto."""

    def __init__(self, project_config: ProjectConfig) -> None:
        self.config = project_config
        self.paths = project_config.resolve_paths(Path.cwd())
        self.pipeline_config = project_config.pipeline

    def _create_directories(self) -> None:
        for key, path in self.paths.items():
            if key != "base":
                path.mkdir(parents=True, exist_ok=True)

    def _build_step(self, step_name: str) -> Any:
        step_cls = STEP_MAP.get(step_name)
        if step_cls is None:
            raise ValueError(f"Paso desconocido: {step_name}")

        kwargs: dict[str, Any] = {"project_paths": self.paths}

        if step_name == "normalize":
            kwargs["apply_noise_reduction"] = self.pipeline_config.audio.apply_noise_reduction
        elif step_name == "diarize":
            kwargs["hf_token"] = self.pipeline_config.diarization.hf_token
            kwargs["model_name"] = self.pipeline_config.diarization.model
            kwargs["device"] = self.pipeline_config.diarization.device
        elif step_name == "transcribe":
            kwargs["model_size"] = self.pipeline_config.transcription.model_size
            kwargs["language"] = self.pipeline_config.transcription.language
        elif step_name == "consolidate":
            kwargs["expected_speakers"] = getattr(self.pipeline_config.diarization, "expected_speakers", None)
            kwargs["model_name"] = self.pipeline_config.gender.model_name
        elif step_name == "classify":
            kwargs["f0_threshold"] = self.pipeline_config.gender.f0_threshold
            kwargs["model_name"] = self.pipeline_config.gender.model_name
        elif step_name == "stats":
            kwargs["stats_config"] = self.config.stats

        return step_cls(**kwargs)

    def run(self, steps: list[str] | None = None) -> PipelineResult:
        configure_logging()
        self._create_directories()

        step_list = steps or self.pipeline_config.steps
        result = PipelineResult(
            project_name=self.config.name,
            started_at=datetime.now(),
        )

        print(f"\n{'=' * 60}")
        print(f"  PROYECTO: {self.config.name}")
        print(f"  Pipeline: {' -> '.join(step_list)}")
        print(f"{'=' * 60}\n")

        for step_name in step_list:
            try:
                step = self._build_step(step_name)
                step_result = step.run()
                result.steps.append(step_result)
            except Exception as e:
                print(f"ERROR en paso '{step_name}': {e}")
                result.steps.append(
                    StepResult(
                        step_name=step_name,
                        status="error",
                        errors=[str(e)],
                    )
                )
                # Si un paso esencial falla, detener
                if step_name in ("extract", "normalize", "diarize", "transcribe"):
                    break

        result.finished_at = datetime.now()
        result.save(self.paths["reports"] / "pipeline_result.json")
        return result

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> PipelineOrchestrator:
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        config = ProjectConfig(**data)
        base_dir = yaml_path.parent.resolve()
        instance = cls(config)
        instance.paths = config.resolve_paths(base_dir)
        return instance
