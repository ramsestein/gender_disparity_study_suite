"""
Modulo de sesgo de genero: comparacion global, test no parametricos, duracion.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy import stats

from gender_disparity.stats.base import BaseStatsModule


class GenderBiasModule(BaseStatsModule):
    """Analisis global de sesgo de genero: test no parametricos y comparaciones."""

    @property
    def name(self) -> str:
        return "gender_bias"

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        male = df[df["gender"] == "male"]
        female = df[df["gender"] == "female"]

        results = []

        # Proporciones generales
        total = len(df)
        n_male = len(male)
        n_female = len(female)
        results.append(
            {
                "metric": "interventions",
                "male_count": n_male,
                "female_count": n_female,
                "male_pct": round(n_male / total * 100, 2) if total else 0,
                "female_pct": round(n_female / total * 100, 2) if total else 0,
            }
        )

        # Duracion total por genero
        if "duration" in df.columns:
            m_dur = male["duration"].sum()
            f_dur = female["duration"].sum()
            total_dur = m_dur + f_dur
            results.append(
                {
                    "metric": "total_duration",
                    "male_count": round(m_dur, 2),
                    "female_count": round(f_dur, 2),
                    "male_pct": round(m_dur / total_dur * 100, 2) if total_dur else 0,
                    "female_pct": round(f_dur / total_dur * 100, 2) if total_dur else 0,
                }
            )

            # Mann-Whitney U
            try:
                u_stat, pvalue = stats.mannwhitneyu(
                    male["duration"].dropna(),
                    female["duration"].dropna(),
                    alternative="two-sided",
                )
                results.append(
                    {
                        "metric": "duration_mannwhitney",
                        "u_statistic": round(u_stat, 2),
                        "pvalue": round(pvalue, 4),
                        "male_median": round(male["duration"].median(), 2),
                        "female_median": round(female["duration"].median(), 2),
                    }
                )
            except Exception:
                pass

        # Overlaps
        if "has_overlap" in df.columns:
            m_overlap = male["has_overlap"].mean()
            f_overlap = female["has_overlap"].mean()
            results.append(
                {
                    "metric": "overlap_rate",
                    "male_count": round(m_overlap, 4),
                    "female_count": round(f_overlap, 4),
                    "difference": round(f_overlap - m_overlap, 4),
                }
            )

        # Turnos por genero
        if "turn_number" in df.columns:
            m_turns = male["turn_number"].nunique()
            f_turns = female["turn_number"].nunique()
            results.append(
                {
                    "metric": "unique_turns",
                    "male_count": m_turns,
                    "female_count": f_turns,
                }
            )

        df_results = pd.DataFrame(results)
        if not df_results.empty:
            self.save_csv(df_results, "gender_bias_summary.csv")
        return {"results": results}
