"""
Clases base abstractas para cada paso del pipeline.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger()


@dataclass
class StepResult:
    """Resultado de un paso individual del pipeline."""

    step_name: str
    status: str  # "success", "skipped", "error", "partial"
    processed: int = 0
    skipped: int = 0
    failed: int = 0
    duration_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    output_files: list[Path] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_name": self.step_name,
            "status": self.status,
            "processed": self.processed,
            "skipped": self.skipped,
            "failed": self.failed,
            "duration_seconds": round(self.duration_seconds, 2),
            "details": self.details,
            "errors": self.errors,
            "output_files": [str(p) for p in self.output_files],
        }


@dataclass
class PipelineResult:
    """Resultado completo de la ejecucion del pipeline."""

    project_name: str
    started_at: datetime
    finished_at: datetime | None = None
    steps: list[StepResult] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        if self.finished_at is None:
            return (datetime.now() - self.started_at).total_seconds()
        return (self.finished_at - self.started_at).total_seconds()

    @property
    def overall_status(self) -> str:
        statuses = [s.status for s in self.steps]
        if any(s == "error" for s in statuses):
            return "error"
        if any(s == "partial" for s in statuses):
            return "partial"
        if all(s == "skipped" for s in statuses):
            return "skipped"
        return "success"

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_seconds": round(self.duration_seconds, 2),
            "overall_status": self.overall_status,
            "steps": [s.to_dict() for s in self.steps],
        }

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


class BaseStep(ABC):
    """Clase base para cada paso del pipeline."""

    def __init__(self, project_paths: dict[str, Path], step_name: str):
        self.project_paths = project_paths
        self.step_name = step_name
        self.base_dir = project_paths["base"]
        self.logs_dir = project_paths["logs"]
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self._log_file = (
            self.logs_dir / f"{step_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )
        self._start_time: datetime | None = None

    @property
    def log_path(self) -> Path:
        return self._log_file

    def log(self, message: str, level: str = "info") -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] [{self.step_name}] {message}"
        print(line)
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

        # Tambien a structlog
        log_func = getattr(logger, level, logger.info)
        log_func(message, step=self.step_name)

    def _begin(self) -> None:
        self._start_time = datetime.now()
        self.log(f"Iniciando paso: {self.step_name}")

    def _end(self, result: StepResult) -> StepResult:
        if self._start_time is not None:
            result.duration_seconds = (datetime.now() - self._start_time).total_seconds()
        self.log(
            f"Paso finalizado: {self.step_name} ({result.status}) - {result.duration_seconds:.1f}s"
        )
        return result

    @abstractmethod
    def run(self) -> StepResult:
        """Ejecuta el paso y devuelve un StepResult."""
        ...

    def _resolve_output(self, key: str) -> Path:
        return self.project_paths[key]
