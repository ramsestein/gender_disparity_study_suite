"""
Modulo de analisis de interrupciones temporales y direccionales.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy import stats

from gender_disparity.stats.base import BaseStatsModule


class InterruptionModule(BaseStatsModule):
    """Analiza interrupciones: quien interrumpe a quien, exito, temporalidad."""

    @property
    def name(self) -> str:
        return "interruption"

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        if "interrupts_previous" not in df.columns:
            return {"error": "column_not_found"}

        # Matriz de interrupciones: gender del interrumpido x gender del interrumpidor
        # El que interrumpe es la fila actual; el interrumpido es la fila anterior
        df = df.copy()
        df["prev_gender"] = df["gender"].shift(1)
        interruptions = df[df["interrupts_previous"]]

        matrix = pd.crosstab(interruptions["prev_gender"], interruptions["gender"], margins=True)
        matrix_pct = pd.crosstab(
            interruptions["prev_gender"], interruptions["gender"], normalize="index"
        )

        # Quien es interrumpido mas?
        interrupted = df[df["interrupted_by_next"]]
        interrupted_by_gender = interrupted["gender"].value_counts().to_dict()

        # Chi-square sobre la matriz
        chi2, pvalue, _, _ = stats.chi2_contingency(
            pd.crosstab(interruptions["prev_gender"], interruptions["gender"])
        )

        self.save_csv(matrix.reset_index(), "interruption_matrix.csv")
        self.save_json(
            {
                "chi2": round(chi2, 4),
                "pvalue": round(pvalue, 4),
                "total_interruptions": len(interruptions),
                "interrupted_by_gender": interrupted_by_gender,
                "matrix_pct": matrix_pct.to_dict(),
            },
            "interruption_summary.json",
        )

        return {
            "chi2": chi2,
            "pvalue": pvalue,
            "total_interruptions": len(interruptions),
            "interrupted_by_gender": interrupted_by_gender,
        }
