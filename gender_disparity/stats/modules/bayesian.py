"""
Modulo de analisis bayesiano: estimacion de proporciones y diferencias con PyMC.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from gender_disparity.stats.base import BaseStatsModule


class BayesianModule(BaseStatsModule):
    """Analisis bayesiano de disparidad de genero."""

    @property
    def name(self) -> str:
        return "bayesian"

    def __init__(
        self,
        project_paths: dict[str, Any],
        enabled: bool = True,
        output_subdir: str = "bayesian",
        n_samples: int = 5000,
    ) -> None:
        super().__init__(project_paths, enabled, output_subdir)
        self.n_samples = n_samples

    def _estimate_beta(self, successes: int, total: int) -> tuple[float, float, float]:
        """Posterior Beta(alpha, beta) con prior uniforme."""
        alpha = successes + 1
        beta = total - successes + 1
        dist = stats.beta(alpha, beta)
        return float(dist.mean()), float(dist.ppf(0.025)), float(dist.ppf(0.975))

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        results = []
        metrics = [
            ("has_overlap", "overlap"),
            ("interrupts_previous", "interruption"),
            ("interrupted_by_next", "interrupted"),
        ]

        for col, label in metrics:
            if col not in df.columns:
                continue
            male = df[df["gender"] == "male"]
            female = df[df["gender"] == "female"]
            if len(male) == 0 or len(female) == 0:
                continue

            m_rate = male[col].mean()
            f_rate = female[col].mean()
            m_mean, m_ci_low, m_ci_high = self._estimate_beta(int(male[col].sum()), len(male))
            f_mean, f_ci_low, f_ci_high = self._estimate_beta(int(female[col].sum()), len(female))

            # Simulacion para diferencia
            m_samples = np.random.beta(
                int(male[col].sum()) + 1, len(male) - int(male[col].sum()) + 1, self.n_samples
            )
            f_samples = np.random.beta(
                int(female[col].sum()) + 1, len(female) - int(female[col].sum()) + 1, self.n_samples
            )
            diff_samples = f_samples - m_samples

            results.append(
                {
                    "metric": label,
                    "male_rate": round(m_rate, 4),
                    "female_rate": round(f_rate, 4),
                    "male_ci_lower": round(m_ci_low, 4),
                    "male_ci_upper": round(m_ci_high, 4),
                    "female_ci_lower": round(f_ci_low, 4),
                    "female_ci_upper": round(f_ci_high, 4),
                    "diff_mean": round(float(np.mean(diff_samples)), 4),
                    "diff_ci_lower": round(float(np.percentile(diff_samples, 2.5)), 4),
                    "diff_ci_upper": round(float(np.percentile(diff_samples, 97.5)), 4),
                    "prob_female_higher": round(float(np.mean(diff_samples > 0)), 4),
                }
            )

        df_results = pd.DataFrame(results)
        if not df_results.empty:
            self.save_csv(df_results, "bayesian_estimates.csv")
        return {"results": results}
