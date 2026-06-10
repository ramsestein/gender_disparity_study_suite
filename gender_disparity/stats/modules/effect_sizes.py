"""
Modulo de tamanos de efecto: Cohen's d, Hedges' g, Cramer's V.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from gender_disparity.stats.base import BaseStatsModule


def cohens_d(x: pd.Series, y: pd.Series) -> float:
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1) * x.var() + (ny - 1) * y.var()) / dof)
    return (x.mean() - y.mean()) / pooled_std if pooled_std > 0 else 0.0


def hedges_g(x: pd.Series, y: pd.Series) -> float:
    d = cohens_d(x, y)
    n = len(x) + len(y)
    correction = 1 - (3 / (4 * n - 9))
    return d * correction


def cramers_v(confusion_matrix: pd.DataFrame) -> float:
    chi2 = stats.chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - ((r - 1) ** 2) / (n - 1)
    kcorr = k - ((k - 1) ** 2) / (n - 1)
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))


def magnitude_g(g: float) -> str:
    abs_g = abs(g)
    if abs_g < 0.2:
        return "negligible"
    if abs_g < 0.5:
        return "small"
    if abs_g < 0.8:
        return "medium"
    return "large"


class EffectSizesModule(BaseStatsModule):
    """Calcula tamanos de efecto entre generos para variables numericas y categoricas."""

    @property
    def name(self) -> str:
        return "effect_sizes"

    def __init__(
        self,
        project_paths: dict[str, Any],
        enabled: bool = True,
        output_subdir: str = "effect_sizes",
        numeric_vars: list[str] | None = None,
        categorical_vars: list[str] | None = None,
    ) -> None:
        super().__init__(project_paths, enabled, output_subdir)
        self.numeric_vars = numeric_vars or ["duration", "overlap_duration"]
        self.categorical_vars = categorical_vars or [
            "has_overlap",
            "interrupts_previous",
            "interrupted_by_next",
        ]

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        results_numeric = []
        for var in self.numeric_vars:
            if var not in df.columns:
                continue
            male = df[df["gender"] == "male"][var].dropna()
            female = df[df["gender"] == "female"][var].dropna()
            if len(male) < 2 or len(female) < 2:
                continue
            g = hedges_g(male, female)
            n1, n2 = len(male), len(female)
            se_g = np.sqrt((n1 + n2) / (n1 * n2) + (g**2) / (2 * (n1 + n2)))
            ci_low = g - 1.96 * se_g
            ci_high = g + 1.96 * se_g
            results_numeric.append(
                {
                    "variable": var,
                    "test_type": "Hedges' g",
                    "mean_male": round(male.mean(), 4),
                    "mean_female": round(female.mean(), 4),
                    "difference": round(male.mean() - female.mean(), 4),
                    "effect_size": round(g, 4),
                    "ci_lower": round(ci_low, 4),
                    "ci_upper": round(ci_high, 4),
                    "magnitude": magnitude_g(g),
                }
            )

        results_categorical = []
        for var in self.categorical_vars:
            if var not in df.columns:
                continue
            ct = pd.crosstab(df["gender"], df[var])
            if ct.shape[1] < 2:
                continue
            v = cramers_v(ct)
            results_categorical.append(
                {
                    "variable": var,
                    "test_type": "Cramer's V",
                    "rate_male": round(df[df["gender"] == "male"][var].mean(), 4),
                    "rate_female": round(df[df["gender"] == "female"][var].mean(), 4),
                    "difference": round(
                        df[df["gender"] == "male"][var].mean()
                        - df[df["gender"] == "female"][var].mean(),
                        4,
                    ),
                    "effect_size": round(v, 4),
                    "magnitude": magnitude_g(v * 2),  # rough mapping
                }
            )

        df_num = pd.DataFrame(results_numeric)
        df_cat = pd.DataFrame(results_categorical)
        if not df_num.empty:
            self.save_csv(df_num, "effect_sizes_numeric.csv")
        if not df_cat.empty:
            self.save_csv(df_cat, "effect_sizes_categorical.csv")

        return {"numeric": results_numeric, "categorical": results_categorical}
