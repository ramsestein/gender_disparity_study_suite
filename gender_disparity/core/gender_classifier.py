"""
Paso 5: Clasificacion de genero por speaker (pitch F0 + wav2vec2).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
import torch
import torchaudio
from parselmouth.praat import call
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

from .base import BaseStep, StepResult


class GenderClassifier(BaseStep):
    """Clasifica el genero de cada speaker mediante analisis dual: pitch + modelo."""

    def __init__(
        self,
        project_paths: dict[str, Path],
        f0_threshold: float = 165.0,
        model_name: str = "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech",
    ) -> None:
        super().__init__(project_paths, step_name="classify")
        self.audio_dir = project_paths["audio_normalized"]
        self.diarization_dir = project_paths["diarization"]
        self.transcription_dir = project_paths["transcription"]
        self.output_dir = project_paths["gender_classification"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.review_dir = project_paths["base"] / "review"
        self.review_dir.mkdir(parents=True, exist_ok=True)
        self.f0_threshold = f0_threshold
        self.model_name = model_name
        self.review_confidence_threshold = 0.6
        self.gender_model: Wav2Vec2ForSequenceClassification | None = None
        self.feature_extractor: Wav2Vec2FeatureExtractor | None = None

    def _load_model(self) -> bool:
        self.log(f"Cargando modelo de genero: {self.model_name}")
        try:
            self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
            self.gender_model = Wav2Vec2ForSequenceClassification.from_pretrained(self.model_name)
            self.gender_model.eval()
            self.log("Modelo de genero cargado")
            return True
        except Exception as e:
            self.log(f"Error cargando modelo de genero: {e}")
            return False

    def _get_audio_names(self) -> list[str]:
        return sorted(f.stem for f in self.diarization_dir.glob("*.csv"))

    def _extract_segment(
        self, audio_path: Path, start: float, end: float
    ) -> tuple[np.ndarray, int]:
        waveform, sample_rate = sf.read(str(audio_path), dtype="float32")
        start_sample = int(start * sample_rate)
        end_sample = min(int(end * sample_rate), len(waveform))
        if len(waveform.shape) == 1:
            segment = waveform[start_sample:end_sample]
        else:
            segment = waveform[start_sample:end_sample].mean(axis=1)
        return segment, sample_rate

    def _analyze_pitch(self, audio: np.ndarray, sample_rate: int) -> float | None:
        try:
            sound = parselmouth.Sound(audio, sampling_frequency=sample_rate)
            pitch = call(sound, "To Pitch", 0.0, 75, 600)
            values = pitch.selected_array["frequency"]
            values = values[values > 0]
            return float(np.median(values)) if len(values) > 0 else None
        except Exception:
            return None

    def _classify_by_model(self, audio: np.ndarray, sample_rate: int) -> tuple[str, float]:
        try:
            if sample_rate != 16000:
                tensor = torch.from_numpy(audio).float()
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                audio = resampler(tensor).numpy()
            inputs = self.feature_extractor(
                audio, sampling_rate=16000, return_tensors="pt", padding=True
            )
            if inputs.input_values.shape[1] < 100:
                return "unknown", 0.0
            with torch.no_grad():
                logits = self.gender_model(**inputs).logits
                probs = torch.nn.functional.softmax(logits, dim=-1)
                pred_id = torch.argmax(probs, dim=-1).item()
                confidence = probs[0][pred_id].item()
            gender = "male" if pred_id == 1 else "female"
            return gender, float(confidence)
        except Exception:
            return "unknown", 0.0

    def _classify_speaker(
        self, audio_path: Path, speaker_segments: pd.DataFrame, speaker_id: str
    ) -> dict:
        speaker_segments = speaker_segments.copy()
        speaker_segments["duration"] = speaker_segments["end"] - speaker_segments["start"]
        sorted_segments = speaker_segments.sort_values("duration", ascending=False)

        accumulated: list[np.ndarray] = []
        total_samples = 0
        target_seconds = 10.0
        sr_detected: int | None = None

        for _, row in sorted_segments.iterrows():
            if (row["end"] - row["start"]) < 0.2:
                continue
            try:
                seg, sr = self._extract_segment(audio_path, float(row["start"]), float(row["end"]))
                if len(seg) > 0:
                    accumulated.append(seg)
                    total_samples += len(seg)
                    sr_detected = sr
                    if sr_detected and total_samples >= target_seconds * sr_detected:
                        break
            except Exception:
                continue

        result: dict[str, Any] = {
            "speaker": speaker_id,
            "pitch_method": {},
            "model_method": {},
            "final_gender": "unknown",
            "confidence": 0.0,
            "agreement": False,
            "needs_review": False,
            "review_reason": None,
        }

        if not accumulated or sr_detected is None:
            return result

        try:
            full_audio = np.concatenate(accumulated)
        except Exception:
            return result

        median_f0 = self._analyze_pitch(full_audio, sr_detected)
        if median_f0 is not None:
            pitch_gender = "male" if median_f0 < self.f0_threshold else "female"
            result["pitch_method"] = {"gender": pitch_gender, "median_f0": round(median_f0, 2)}

        if self.gender_model is not None:
            model_gender, confidence = self._classify_by_model(full_audio, sr_detected)
            if model_gender != "unknown":
                result["model_method"] = {
                    "gender": model_gender,
                    "confidence": round(confidence, 3),
                }

        pitch_gender = result["pitch_method"].get("gender", "unknown")
        model_gender = result["model_method"].get("gender", "unknown")
        model_confidence = result["model_method"].get("confidence", 0.0)

        # Determine final gender and flag ambiguous cases for human review
        if pitch_gender != "unknown" and model_gender != "unknown":
            if pitch_gender == model_gender:
                result["final_gender"] = pitch_gender
                result["confidence"] = model_confidence
                result["agreement"] = True
                # Low-confidence agreement also flagged
                if model_confidence < self.review_confidence_threshold:
                    result["needs_review"] = True
                    result["review_reason"] = "low_confidence"
                    self._save_review_audio(full_audio, sr_detected, speaker_id, "low_confidence")
            else:
                result["final_gender"] = model_gender
                result["confidence"] = model_confidence
                result["agreement"] = False
                result["needs_review"] = True
                result["review_reason"] = "pitch_model_disagree"
                self._save_review_audio(full_audio, sr_detected, speaker_id, "disagree")
        elif model_gender != "unknown":
            result["final_gender"] = model_gender
            result["confidence"] = model_confidence
            if model_confidence < self.review_confidence_threshold:
                result["needs_review"] = True
                result["review_reason"] = "low_confidence"
                self._save_review_audio(full_audio, sr_detected, speaker_id, "low_confidence")
        elif pitch_gender != "unknown":
            result["final_gender"] = pitch_gender
            result["confidence"] = 0.7
        else:
            result["needs_review"] = True
            result["review_reason"] = "both_methods_failed"

        return result

    def _save_review_audio(
        self, audio: np.ndarray, sr: int, speaker_id: str, reason: str
    ) -> Path:
        """Save audio segment for manual review when classification is ambiguous."""
        safe_id = str(speaker_id).replace(" ", "_").replace("/", "_")
        filename = f"review_{safe_id}_{reason}.wav"
        path = self.review_dir / filename
        try:
            sf.write(str(path), audio, sr)
        except Exception as e:
            self.log(f"Could not save review audio: {e}")
        return path

    def _process_audio(self, audio_name: str) -> dict:
        audio_path = self.audio_dir / f"{audio_name}.wav"
        diar_path = self.diarization_dir / f"{audio_name}.csv"
        output_json = self.output_dir / f"{audio_name}.json"

        if output_json.exists():
            with open(output_json, encoding="utf-8") as f:
                data = json.load(f)
            return {"audio": audio_name, "status": "skipped", "n_speakers": len(data)}

        try:
            diar_df = pd.read_csv(diar_path)
            speakers = diar_df["speaker"].unique()
            results = {}
            for speaker in speakers:
                segs = diar_df[diar_df["speaker"] == speaker]
                results[speaker] = self._classify_speaker(audio_path, segs, speaker)

            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)

            # Actualizar transcripcion si existe
            trans_path = self.transcription_dir / f"{audio_name}.csv"
            if trans_path.exists():
                self._update_transcription(trans_path, results)

            self._write_review_summary(audio_name, results)

            return {
                "audio": audio_name,
                "status": "success",
                "n_speakers": len(speakers),
                "results": results,
            }
        except Exception as e:
            self.log(f"Error clasificando {audio_name}: {e}")
            return {"audio": audio_name, "status": "error", "error": str(e)}

    def _update_transcription(self, trans_path: Path, gender_results: dict) -> None:
        try:
            df = pd.read_csv(trans_path)
            gender_map = {spk: data["final_gender"] for spk, data in gender_results.items()}
            review_map = {spk: data.get("needs_review", False) for spk, data in gender_results.items()}
            reason_map = {spk: data.get("review_reason", "") for spk, data in gender_results.items()}
            df["gender"] = df["speaker"].map(gender_map)
            df["needs_review"] = df["speaker"].map(review_map).fillna(False)
            df["review_reason"] = df["speaker"].map(reason_map).fillna("")
            df.to_csv(trans_path, index=False)
            self.log(f"Transcripcion actualizada con genero: {trans_path.name}")
        except Exception as e:
            self.log(f"No se pudo actualizar transcripcion: {e}")

    def _write_review_summary(self, audio_name: str, results: dict) -> None:
        """Write a CSV summarising all speakers flagged for manual review."""
        rows = []
        for speaker_id, data in results.items():
            if data.get("needs_review"):
                rows.append({
                    "audio": audio_name,
                    "speaker": speaker_id,
                    "final_gender": data.get("final_gender"),
                    "review_reason": data.get("review_reason"),
                    "pitch_gender": data.get("pitch_method", {}).get("gender"),
                    "model_gender": data.get("model_method", {}).get("gender"),
                    "model_confidence": data.get("model_method", {}).get("confidence"),
                    "median_f0": data.get("pitch_method", {}).get("median_f0"),
                    "review_audio": f"review_{speaker_id}_{data.get('review_reason')}.wav",
                })
        if rows:
            df = pd.DataFrame(rows)
            summary_path = self.review_dir / f"{audio_name}_review_summary.csv"
            df.to_csv(summary_path, index=False)
            self.log(f"Resumen de revision guardado: {summary_path.name}")

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        # Cargar modelo (opcional; si falla se usa solo pitch)
        model_loaded = self._load_model()
        if not model_loaded:
            self.log("Advertencia: usando solo analisis de pitch")

        audio_names = self._get_audio_names()
        if not audio_names:
            result.status = "error"
            result.errors.append("No se encontraron archivos de diarizacion")
            return self._end(result)

        self.log(f"Audios a clasificar: {len(audio_names)}")
        start_time = datetime.now()

        for i, audio_name in enumerate(audio_names, 1):
            self.log(f"[{i}/{len(audio_names)}] {audio_name}")
            item = self._process_audio(audio_name)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.output_dir / f"{item['audio']}.json")
            elif item["status"] == "skipped":
                result.skipped += 1
            else:
                result.failed += 1
                result.errors.append(f"{item['audio']}: {item.get('error', 'unknown')}")

        result.details["total_audios"] = len(audio_names)
        result.details["avg_time_seconds"] = round(
            (datetime.now() - start_time).total_seconds() / max(len(audio_names), 1), 2
        )
        return self._end(result)
