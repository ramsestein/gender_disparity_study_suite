"""
Modulo de clustering: K-Means, DBSCAN, jerarquico con PCA/t-SNE.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from gender_disparity.stats.base import BaseStatsModule


class ClusteringModule(BaseStatsModule):
    """Analisis de cluster no supervisado sobre usuarios/speakers."""

    @property
    def name(self) -> str:
        return "clustering"

    def __init__(
        self,
        project_paths: dict[str, Any],
        enabled: bool = True,
        output_subdir: str = "clustering",
        n_clusters: int = 4,
        max_k: int = 10,
    ) -> None:
        super().__init__(project_paths, enabled, output_subdir)
        self.n_clusters = n_clusters
        self.max_k = max_k

    def _build_user_features(self, df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
        df = df.copy()
        df["user_id"] = df.get("session", "s") + "__" + df["speaker"].astype(str)
        numeric = [
            "duration",
            "overlap_duration",
            "has_overlap",
            "interrupts_previous",
            "interrupted_by_next",
        ]
        numeric = [c for c in numeric if c in df.columns]
        user_df = df.groupby("user_id")[numeric].sum().reset_index()
        user_df["gender"] = df.groupby("user_id")["gender"].first().values
        return user_df, numeric

    def run(self, df: pd.DataFrame) -> dict[str, Any]:
        user_df, features = self._build_user_features(df)
        if not features or len(user_df) < 10:
            return {"error": "insufficient_data"}

        x = user_df[features].fillna(0).values
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x)

        # Elbow & silhouette
        silhouette_scores = {}
        for k in range(2, min(self.max_k + 1, len(x_scaled) - 1)):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(x_scaled)
            silhouette_scores[k] = silhouette_score(x_scaled, labels)

        best_k = (
            max(silhouette_scores, key=silhouette_scores.get)
            if silhouette_scores
            else self.n_clusters
        )
        kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
        user_df["cluster"] = kmeans.fit_predict(x_scaled)

        # DBSCAN
        dbscan = DBSCAN(eps=1.5, min_samples=3)
        user_df["dbscan"] = dbscan.fit_predict(x_scaled)

        # Jerarquico
        hierarchical = AgglomerativeClustering(n_clusters=best_k)
        user_df["hierarchical"] = hierarchical.fit_predict(x_scaled)

        # PCA
        pca = PCA(n_components=2)
        pca_coords = pca.fit_transform(x_scaled)
        user_df["pca_x"] = pca_coords[:, 0]
        user_df["pca_y"] = pca_coords[:, 1]

        # t-SNE (si datos suficientes)
        if len(x_scaled) > 30:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(x_scaled) - 1))
            tsne_coords = tsne.fit_transform(x_scaled)
            user_df["tsne_x"] = tsne_coords[:, 0]
            user_df["tsne_y"] = tsne_coords[:, 1]

        # Perfil por cluster
        user_df.groupby("cluster")[features + ["gender"]].agg(
            {
                **dict.fromkeys(features, "mean"),
                "gender": lambda x: x.value_counts().to_dict(),
            }
        )

        self.save_csv(user_df, "user_clusters.csv")
        self.save_json(
            {
                "best_k": int(best_k),
                "silhouette_scores": {str(k): round(v, 3) for k, v in silhouette_scores.items()},
                "n_users": len(user_df),
                "n_features": len(features),
            },
            "cluster_summary.json",
        )

        return {"best_k": best_k, "n_users": len(user_df), "silhouette": silhouette_scores}
