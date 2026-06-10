"""
Modulo de regresion predictiva: predictores de interrupcion y duracion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm

from gender_disparity.stats.base import BaseStatsModule


class RegressionModule(BaseStatsModule):
    """Regresion logistica y OLS para predecir interrupcion y duracion."""

    @property
    def name(self) -> str:
        return "regression"

    def __init__(
        self,
        project_paths: dict[str, Any],
        enabled: bool = True,
        output_subdir: str = "regression",
    ) -> None:
        super().__init__(project_paths, enabled, output_subdir)

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        df = df.copy()
        df["female"] = (df["gender"] == "female").astype(int)
        results = []

        # Logistica: interrupcion
        if "interrupts_previous" in df.columns:
            try:
                x = df[["female", "duration", "has_overlap"]].astype(float).fillna(0)
                x = sm.add_constant(x)
                y = df["interrupts_previous"].astype(float).fillna(0)
                model = sm.Logit(y, x).fit(disp=0)
                results.append(
                    {
                        "model": "logit_interrupts",
                        "female_coef": round(model.params.get("female", np.nan), 4),
                        "female_pvalue": round(model.pvalues.get("female", np.nan), 4),
                        "aic": round(model.aic, 2),
                        "pseudo_r2": round(model.prsquared, 4),
                    }
                )
            except Exception as e:
                results.append({"model": "logit_interrupts", "error": str(e)})

        # OLS: duracion
        if "duration" in df.columns:
            try:
                x = df[["female", "has_overlap"]].astype(float).fillna(0)
                x = sm.add_constant(x)
                y = df["duration"].astype(float).fillna(0)
                model = sm.OLS(y, x).fit()
                results.append(
                    {
                        "model": "ols_duration",
                        "female_coef": round(model.params.get("female", np.nan), 4),
                        "female_pvalue": round(model.pvalues.get("female", np.nan), 4),
                        "r2": round(model.rsquared, 4),
                        "aic": round(model.aic, 2),
                    }
                )
            except Exception as e:
                results.append({"model": "ols_duration", "error": str(e)})

        df_results = pd.DataFrame(results)
        if not df_results.empty:
            self.save_csv(df_results, "regression_results.csv")
        return {"results": results}
