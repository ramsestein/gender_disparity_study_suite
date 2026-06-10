"""
Paso 3: Diarizacion de speakers con PyAnnote Audio 3.1.
"""

from __future__ import annotations

import gc
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import soundfile as sf
import torch
from pyannote.audio import Pipeline

from .base import BaseStep, StepResult


class Diarizer(BaseStep):
    """Identifica quien habla cuando en cada audio usando PyAnnote."""

    def __init__(
        self,
        project_paths: dict[str, Path],
        hf_token: str | None = None,
        model_name: str = "pyannote/speaker-diarization-3.1",
        device: str = "cpu",
    ) -> None:
        super().__init__(project_paths, step_name="diarize")
        self.audio_dir = project_paths["audio_normalized"]
        self.output_dir = project_paths["diarization"]
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        if not self.hf_token:
            raise ValueError("Token de Hugging Face requerido para diarizacion")
        self.model_name = model_name
        resolved_device = (
            "cuda" if device == "auto" and torch.cuda.is_available() else
            "cpu" if device == "auto" else device
        )
        self.device = torch.device(resolved_device)
        self.pipeline: Pipeline | None = None

    def _load_pipeline(self) -> bool:
        self.log(f"Cargando modelo {self.model_name}...")
        try:
            self.pipeline = Pipeline.from_pretrained(self.model_name, token=self.hf_token)
            self.log("Modelo cargado")
            return True
        except Exception as e:
            self.log(f"Error cargando modelo: {e}")
            return False

    def _get_audio_files(self) -> list[Path]:
        return sorted(self.audio_dir.glob("*.wav"))

    def _load_audio(self, audio_path: Path) -> dict[str, Any]:
        waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
        waveform = waveform.reshape(1, -1) if len(waveform.shape) == 1 else waveform.T
        return {"waveform": torch.from_numpy(waveform).float(), "sample_rate": sample_rate}

    def _extract_segments(self, diarization, audio_name: str) -> list[dict]:
        annotation = getattr(diarization, "speaker_diarization", diarization)
        segments = []
        for segment, _track, speaker in annotation.itertracks(yield_label=True):
            segments.append(
                {"start": round(segment.start, 2), "end": round(segment.end, 2), "speaker": speaker}
            )
        return segments

    def _diarize_single(self, audio_path: Path) -> dict:
        audio_name = audio_path.stem
        output_csv = self.output_dir / f"{audio_name}.csv"

        if output_csv.exists():
            df = pd.read_csv(output_csv)
            return {
                "audio": audio_name,
                "status": "skipped",
                "n_speakers": int(df["speaker"].nunique()),
                "n_segments": len(df),
            }

        try:
            audio_dict = self._load_audio(audio_path)
            diarization = self.pipeline(audio_dict)
            segments = self._extract_segments(diarization, audio_name)

            if not segments:
                raise RuntimeError("No se detectaron speakers")

            df = pd.DataFrame(segments).sort_values("start").reset_index(drop=True)
            df.to_csv(output_csv, index=False)

            n_speakers = int(df["speaker"].nunique())
            n_segments = len(df)
            duration = float(df["end"].max())

            # Detectar overlaps
            overlaps = []
            for i in range(len(df) - 1):
                if df.iloc[i]["end"] > df.iloc[i + 1]["start"]:
                    overlaps.append(df.iloc[i]["end"] - df.iloc[i + 1]["start"])

            self.log(
                f"{audio_name}: {n_speakers} speakers, {n_segments} segmentos, {len(overlaps)} overlaps"
            )
            return {
                "audio": audio_name,
                "status": "success",
                "n_speakers": n_speakers,
                "n_segments": n_segments,
                "n_overlaps": len(overlaps),
                "duration_seconds": round(duration, 2),
            }
        except Exception as e:
            self.log(f"Error diarizando {audio_name}: {e}")
            return {"audio": audio_name, "status": "error", "error": str(e)}
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        if not self._load_pipeline():
            result.status = "error"
            result.errors.append("No se pudo cargar el modelo de diarizacion")
            return self._end(result)

        audio_files = self._get_audio_files()
        if not audio_files:
            result.status = "error"
            result.errors.append("No se encontraron audios normalizados")
            return self._end(result)

        self.log(f"Audios a diarizar: {len(audio_files)}")
        start_time = datetime.now()

        for i, audio_path in enumerate(audio_files, 1):
            self.log(f"[{i}/{len(audio_files)}] {audio_path.name}")
            item = self._diarize_single(audio_path)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.output_dir / f"{item['audio']}.csv")
            elif item["status"] == "skipped":
                result.skipped += 1
            else:
                result.failed += 1
                result.errors.append(f"{item['audio']}: {item.get('error', 'unknown')}")

            if i % 3 == 0:
                gc.collect()

        result.details["total_audios"] = len(audio_files)
        result.details["avg_time_seconds"] = round(
            (datetime.now() - start_time).total_seconds() / max(len(audio_files), 1), 2
        )
        return self._end(result)
