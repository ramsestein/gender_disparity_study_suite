"""
Motor estadistico modular: ejecuta modulos seleccionados sobre datos de intervenciones.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import structlog

from gender_disparity.config.models import StatsConfig
from gender_disparity.core.base import BaseStep, StepResult

from .base import BaseStatsModule

logger = structlog.get_logger("stats.engine")


class StatsEngine(BaseStep):
    """Ejecuta el motor estadistico con los modulos habilitados en la configuracion."""

    def __init__(
        self, project_paths: dict[str, Path], stats_config: StatsConfig | None = None
    ) -> None:
        super().__init__(project_paths, step_name="stats")
        self.stats_config = stats_config or StatsConfig()
        self.modules: list[BaseStatsModule] = []
        self._load_modules()

    def _load_modules(self) -> None:
        from .modules import (
            BayesianModule,
            ClusteringModule,
            EffectSizesModule,
            GenderBiasModule,
            InterruptionModule,
            MixedEffectsModule,
            RegressionModule,
        )

        module_map: dict[str, type[BaseStatsModule]] = {
            "effect_sizes": EffectSizesModule,
            "clustering": ClusteringModule,
            "mixed_effects": MixedEffectsModule,
            "bayesian": BayesianModule,
            "interruption": InterruptionModule,
            "regression": RegressionModule,
            "gender_bias": GenderBiasModule,
        }

        for cfg in self.stats_config.modules:
            mod_cls = module_map.get(cfg.name)
            if mod_cls is None:
                logger.warning("unknown_stats_module", name=cfg.name)
                continue
            self.modules.append(
                mod_cls(
                    project_paths=self.project_paths,
                    enabled=cfg.enabled,
                    output_subdir=cfg.name,
                    **cfg.params,
                )
            )
            logger.info("module_loaded", name=cfg.name, enabled=cfg.enabled)

    def load_intervention_data(self) -> pd.DataFrame | None:
        reports_csv = self.project_paths["reports"] / "csv"
        files = list(reports_csv.glob("*_report.csv"))
        if not files:
            logger.error("no_report_csvs_found", path=str(reports_csv))
            return None
        dfs = [pd.read_csv(f) for f in files]
        df = pd.concat(dfs, ignore_index=True)
        df["session"] = df.get("session", "unknown")
        logger.info("data_loaded", rows=len(df), files=len(files))
        return df

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        df = self.load_intervention_data()
        if df is None:
            result.status = "error"
            result.errors.append("No se encontraron reportes CSV para analisis estadistico")
            return self._end(result)

        for module in self.modules:
            if not module.enabled:
                self.log(f"Modulo '{module.name}' omitido (deshabilitado)")
                continue
            try:
                self.log(f"Ejecutando modulo: {module.name}")
                mod_result = module.run(df)
                result.processed += 1
                result.details[f"{module.name}_output"] = mod_result
                self.log(f"Modulo '{module.name}' completado")
            except Exception as e:
                result.failed += 1
                result.errors.append(f"{module.name}: {e}")
                self.log(f"Error en modulo '{module.name}': {e}")

        result.details["modules_total"] = len(self.modules)
        result.details["modules_ran"] = result.processed
        if result.failed > 0:
            result.status = "partial" if result.processed > 0 else "error"
        return self._end(result)
