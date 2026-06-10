"""
Post-proceso de diarizacion: consolida N speakers detectados en K speakers esperados
usando embeddings acusticos del modelo wav2vec2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from sklearn.cluster import AgglomerativeClustering
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from .base import BaseStep, StepResult


class SpeakerConsolidator(BaseStep):
    """Agrupa speakers detectados en el numero esperado usando embeddings acusticos."""

    def __init__(
        self,
        project_paths: dict[str, Path],
        expected_speakers: int | None = None,
        model_name: str = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech",
    ) -> None:
        super().__init__(project_paths, step_name="consolidate")
        self.diarization_dir = project_paths["diarization"]
        self.audio_dir = project_paths["audio_normalized"]
        self.output_dir = project_paths["diarization"]  # overwrite with consolidated
        self.expected_speakers = expected_speakers
        self.model_name = model_name
        self.feature_extractor: Wav2Vec2FeatureExtractor | None = None
        self.encoder: Wav2Vec2Model | None = None

    def _load_encoder(self) -> bool:
        if self.expected_speakers is None:
            return False
        try:
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
            # Load base wav2vec2 without classification head
            self.encoder = Wav2Vec2Model.from_pretrained(self.model_name)
            self.encoder.eval()
            self.log("Encoder wav2vec2 cargado para consolidacion")
            return True
        except Exception as e:
            self.log(f"Error cargando encoder: {e}")
            return False

    def _extract_embedding(self, audio: np.ndarray, sr: int) -> np.ndarray | None:
        if self.feature_extractor is None or self.encoder is None:
            return None
        try:
            inputs = self.feature_extractor(
                audio, sampling_rate=sr, return_tensors="pt", padding=True
            )
            with torch.no_grad():
                outputs = self.encoder(**inputs)
            # Mean pooling over time dimension
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            return embedding
        except Exception:
            return None

    def _get_speaker_embedding(
        self, audio_path: Path, segments: pd.DataFrame
    ) -> np.ndarray | None:
        """Extract average embedding for a speaker from their longest segments."""
        segments = segments.copy()
        segments["duration"] = segments["end"] - segments["start"]
        segments = segments.sort_values("duration", ascending=False).head(10)

        # Get sample rate from file
        with sf.SoundFile(str(audio_path)) as f:
            file_sr = f.samplerate

        embeddings: list[np.ndarray] = []
        for _, row in segments.iterrows():
            try:
                seg = sf.read(
                    str(audio_path),
                    start=int(row["start"] * file_sr),
                    stop=int(row["end"] * file_sr),
                    dtype="float32",
                )[0]
                if len(seg) == 0:
                    continue
                if len(seg.shape) > 1:
                    seg = seg.mean(axis=1)
                emb = self._extract_embedding(seg, file_sr)
                if emb is not None:
                    embeddings.append(emb)
            except Exception:
                continue

        if not embeddings:
            return None
        return np.mean(embeddings, axis=0)

    def _cluster_speakers(
        self, speaker_ids: list[str], embeddings: dict[str, np.ndarray]
    ) -> dict[str, str]:
        """Map each detected speaker to a consolidated speaker ID."""
        valid = {sid: emb for sid, emb in embeddings.items() if emb is not None}
        if len(valid) < self.expected_speakers:
            self.log("No hay suficientes embeddings validos para clusterizar")
            return {sid: sid for sid in speaker_ids}

        ids = list(valid.keys())
        x = np.stack([valid[sid] for sid in ids])

        # Agglomerative clustering into expected number of speakers
        n_clusters = min(self.expected_speakers, len(ids))
        clustering = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
        labels = clustering.fit_predict(x)

        # Assign consolidated names based on total duration per cluster
        dur_by_label: dict[int, float] = {}
        for spk_id, label in zip(ids, labels, strict=False):
            dur_by_label[label] = dur_by_label.get(label, 0) + 1
            _ = spk_id  # noqa: F841

        sorted_labels = sorted(dur_by_label.keys(), key=lambda lab: dur_by_label[lab], reverse=True)
        label_to_name = {lab: f"SPEAKER_{i:02d}" for i, lab in enumerate(sorted_labels)}

        mapping = {spk_id: label_to_name[label] for spk_id, label in zip(ids, labels, strict=False)}
        # Speakers without embeddings map to themselves
        for sid in speaker_ids:
            if sid not in mapping:
                mapping[sid] = sid
        return mapping

    def _process_audio(self, audio_name: str) -> dict[str, Any]:
        diar_path = self.diarization_dir / f"{audio_name}.csv"
        audio_path = self.audio_dir / f"{audio_name}.wav"
        if not diar_path.exists() or not audio_path.exists():
            return {"audio": audio_name, "status": "skipped"}

        df = pd.read_csv(diar_path)
        n_detected = df["speaker"].nunique()
        if n_detected <= self.expected_speakers:
            self.log(f"{audio_name}: {n_detected} speakers <= {self.expected_speakers}, sin cambios")
            return {"audio": audio_name, "status": "skipped", "n_detected": n_detected}

        self.log(f"{audio_name}: consolidando {n_detected} -> {self.expected_speakers} speakers")

        # Get embeddings per detected speaker
        embeddings = {}
        for speaker in df["speaker"].unique():
            segs = df[df["speaker"] == speaker]
            emb = self._get_speaker_embedding(audio_path, segs)
            embeddings[speaker] = emb

        mapping = self._cluster_speakers(list(embeddings.keys()), embeddings)

        # Build mapping info
        merge_info = []
        for old, new in mapping.items():
            if old != new:
                merge_info.append({"original": old, "consolidated": new})

        # Apply mapping
        df["speaker_original"] = df["speaker"]
        df["speaker"] = df["speaker"].map(mapping)
        df.to_csv(diar_path, index=False)

        # Save mapping JSON
        map_path = self.diarization_dir / f"{audio_name}_speaker_mapping.json"
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, indent=2, ensure_ascii=False)

        # Also save info about probable fragments
        summary_path = self.diarization_dir / f"{audio_name}_consolidation_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump({
                "audio": audio_name,
                "detected": n_detected,
                "expected": self.expected_speakers,
                "merged_speakers": merge_info,
                "method": "agglomerative_clustering_cosine",
            }, f, indent=2, ensure_ascii=False)

        self.log(f"{audio_name}: {len(merge_info)} speakers reasignados")
        return {
            "audio": audio_name,
            "status": "success",
            "n_detected": n_detected,
            "n_consolidated": self.expected_speakers,
            "merged": len(merge_info),
        }

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        if self.expected_speakers is None:
            self.log("expected_speakers no configurado, omitiendo consolidacion")
            return self._end(result)

        loaded = self._load_encoder()
        if not loaded:
            result.status = "error"
            result.errors.append("No se pudo cargar el encoder para consolidacion")
            return self._end(result)

        audio_names = sorted(f.stem for f in self.diarization_dir.glob("*.csv")
                             if not f.name.endswith("_mapping.json")
                             and not f.name.endswith("_summary.json"))

        if not audio_names:
            result.errors.append("No se encontraron archivos de diarizacion")
            return self._end(result)

        for name in audio_names:
            item = self._process_audio(name)
            if item["status"] == "success":
                result.processed += 1
            elif item["status"] == "skipped":
                result.skipped += 1

        result.details["total_audios"] = len(audio_names)
        return self._end(result)
