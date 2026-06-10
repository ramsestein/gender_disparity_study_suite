"""
Modulo de modelos de efectos mixtos (LMM) para analizar disparidad ajustando por sesion.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from gender_disparity.stats.base import BaseStatsModule


class MixedEffectsModule(BaseStatsModule):
    """Modelos lineales de efectos mixtos con sesion como efecto aleatorio."""

    @property
    def name(self) -> str:
        return "mixed_effects"

    def __init__(
        self,
        project_paths: dict[str, Any],
        enabled: bool = True,
        output_subdir: str = "mixed_effects",
        dependent_vars: list[str] | None = None,
    ) -> None:
        super().__init__(project_paths, enabled, output_subdir)
        self.dependent_vars = dependent_vars or ["duration", "has_overlap", "interrupts_previous"]

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        df = df.copy()
        df["session"] = df.get("session", "s").astype(str)
        df["gender_binary"] = (df["gender"] == "female").astype(int)
        results = []

        for dep in self.dependent_vars:
            if dep not in df.columns:
                continue
            try:
                model = smf.mixedlm(
                    f"{dep} ~ gender_binary",
                    df,
                    groups=df["session"],
                    re_formula="~gender_binary",
                )
                fit = model.fit(reml=True, method="nm")
                results.append(
                    {
                        "dependent": dep,
                        "female_coef": round(fit.params.get("gender_binary", np.nan), 4),
                        "pvalue": round(fit.pvalues.get("gender_binary", np.nan), 4),
                        "ci_lower": round(fit.conf_int().loc["gender_binary", 0], 4)
                        if "gender_binary" in fit.conf_int().index
                        else None,
                        "ci_upper": round(fit.conf_int().loc["gender_binary", 1], 4)
                        if "gender_binary" in fit.conf_int().index
                        else None,
                        "aic": round(fit.aic, 2),
                        "bic": round(fit.bic, 2),
                        "converged": fit.mle_retvals.get("converged", False),
                    }
                )
            except Exception as e:
                results.append({"dependent": dep, "error": str(e)})

        df_results = pd.DataFrame(results)
        if not df_results.empty:
            self.save_csv(df_results, "mixed_effects_results.csv")
        return {"results": results, "n_models": len([r for r in results if "error" not in r])}
