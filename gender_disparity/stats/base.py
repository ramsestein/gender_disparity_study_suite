"""
Clase base para modulos estadisticos.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import structlog


class BaseStatsModule(ABC):
    """Modulo estadistico configurable que opera sobre datos de intervenciones."""

    def __init__(
        self,
        project_paths: dict[str, Path],
        enabled: bool = True,
        output_subdir: str = "",
    ) -> None:
        self.project_paths = project_paths
        self.enabled = enabled
        self.output_dir = project_paths["reports"] / "stats" / output_subdir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = structlog.get_logger(f"stats.{self.name}")

    @property
    @abstractmethod
    def name(self) -> str:
        """Nombre del modulo."""

    @abstractmethod
    def run(self, df: Any) -> dict[str, Any]:
        """Ejecuta el analisis estadistico y devuelve resultados."""

    def save_csv(self, df: Any, filename: str) -> Path:
        path = self.output_dir / filename
        df.to_csv(path, index=False)
        self.logger.info("csv_saved", path=str(path), rows=len(df))
        return path

    def save_json(self, data: dict[str, Any], filename: str) -> Path:
        import json

        path = self.output_dir / filename
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        self.logger.info("json_saved", path=str(path))
        return path
