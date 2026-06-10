"""
Paso 4: Transcripcion con Whisper alineada a segmentos de diarizacion.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import soundfile as sf
import whisper

from .base import BaseStep, StepResult


class Transcriber(BaseStep):
    """Transcribe cada segmento de audio usando OpenAI Whisper."""

    def __init__(
        self,
        project_paths: dict[str, Path],
        model_size: str = "base",
        language: str | None = None,
    ) -> None:
        super().__init__(project_paths, step_name="transcribe")
        self.audio_dir = project_paths["audio_normalized"]
        self.diarization_dir = project_paths["diarization"]
        self.output_dir = project_paths["transcription"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.model_size = model_size
        self.language = language
        self.model: whisper.Whisper | None = None

    def _load_model(self) -> bool:
        self.log(f"Cargando Whisper '{self.model_size}'...")
        try:
            self.model = whisper.load_model(self.model_size)
            self.log("Modelo cargado")
            return True
        except Exception as e:
            self.log(f"Error cargando Whisper: {e}")
            return False

    def _get_audio_files(self) -> list[dict[str, Any]]:
        pairs = []
        for diar_file in sorted(self.diarization_dir.glob("*.csv")):
            audio_path = self.audio_dir / f"{diar_file.stem}.wav"
            if audio_path.exists():
                pairs.append(
                    {"audio_path": audio_path, "diar_path": diar_file, "name": diar_file.stem}
                )
        return pairs

    def _extract_segment(self, audio_path: Path, start: float, end: float) -> Any:
        waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
        start_sample = int(start * sample_rate)
        end_sample = min(int(end * sample_rate), len(waveform))
        if len(waveform.shape) == 1:
            return waveform[start_sample:end_sample]
        return waveform[start_sample:end_sample].mean(axis=1)

    def _transcribe_audio(self, audio_info: dict[str, Any]) -> dict:
        audio_name = audio_info["name"]
        audio_path = audio_info["audio_path"]
        diar_path = audio_info["diar_path"]
        output_csv = self.output_dir / f"{audio_name}.csv"

        if output_csv.exists():
            df = pd.read_csv(output_csv)
            return {"audio": audio_name, "status": "skipped", "n_segments": len(df)}

        try:
            diar_df = pd.read_csv(diar_path)
            transcriptions = []
            n_segments = len(diar_df)
            self.log(f"{audio_name}: {n_segments} segmentos")

            for idx, row in diar_df.iterrows():
                if (idx + 1) % 10 == 0:
                    self.log(f"  Progreso: {idx + 1}/{n_segments}")
                try:
                    segment = self._extract_segment(
                        audio_path, float(row["start"]), float(row["end"])
                    )
                    result = self.model.transcribe(
                        segment, language=self.language, task="transcribe", fp16=False
                    )
                    text = result["text"].strip()
                except Exception as e:
                    self.log(f"  Error segmento {idx + 1}: {e}")
                    text = "[ERROR]"

                transcriptions.append(
                    {
                        "start": row["start"],
                        "end": row["end"],
                        "speaker": row["speaker"],
                        "text": text,
                    }
                )

            df = pd.DataFrame(transcriptions)
            df.to_csv(output_csv, index=False)
            n_errors = int((df["text"] == "[ERROR]").sum())
            self.log(f"Guardado: {audio_name}.csv ({len(df) - n_errors} ok, {n_errors} errores)")
            return {
                "audio": audio_name,
                "status": "success",
                "n_segments": len(df),
                "n_errors": n_errors,
            }
        except Exception as e:
            self.log(f"Error transcribiendo {audio_name}: {e}")
            return {"audio": audio_name, "status": "error", "error": str(e)}

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        if not self._load_model():
            result.status = "error"
            result.errors.append("No se pudo cargar Whisper")
            return self._end(result)

        audio_files = self._get_audio_files()
        if not audio_files:
            result.status = "error"
            result.errors.append("No se encontraron audios con diarizacion")
            return self._end(result)

        self.log(f"Audios a transcribir: {len(audio_files)}")
        start_time = datetime.now()

        for i, audio_info in enumerate(audio_files, 1):
            self.log(f"[{i}/{len(audio_files)}] {audio_info['name']}")
            item = self._transcribe_audio(audio_info)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.output_dir / f"{item['audio']}.csv")
            elif item["status"] == "skipped":
                result.skipped += 1
            else:
                result.failed += 1
                result.errors.append(f"{item['audio']}: {item.get('error', 'unknown')}")

        result.details["total_audios"] = len(audio_files)
        result.details["avg_time_seconds"] = round(
            (datetime.now() - start_time).total_seconds() / max(len(audio_files), 1), 2
        )
        return self._end(result)
