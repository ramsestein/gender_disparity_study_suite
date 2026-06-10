"""
Paso 2: Normalizacion de audio (EBU R128 loudnorm + filtros opcionales).
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

from .base import BaseStep, StepResult


class AudioNormalizer(BaseStep):
    """Normaliza audio con loudnorm y opcionalmente reduce ruido."""

    def __init__(self, project_paths: dict[str, Path], apply_noise_reduction: bool = True) -> None:
        super().__init__(project_paths, step_name="normalize")
        self.audio_dir = project_paths["audio"]
        self.output_dir = project_paths["audio_normalized"]
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.apply_noise_reduction = apply_noise_reduction

    def _check_ffmpeg(self) -> bool:
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"], capture_output=True, text=True, shell=True
            )
            return result.returncode == 0
        except Exception:
            return False

    def _get_audio_files(self) -> list[Path]:
        return sorted(self.audio_dir.glob("*.wav"))

    def _normalize_single(self, audio_path: Path) -> dict:
        output_path = self.output_dir / audio_path.name

        if output_path.exists():
            size_mb = output_path.stat().st_size / (1024 * 1024)
            return {"audio": audio_path.name, "status": "skipped", "size_mb": round(size_mb, 2)}

        filters: list[str] = []
        if self.apply_noise_reduction:
            filters.append("highpass=f=200")
            filters.append("lowpass=f=3000")
        filters.append("loudnorm=I=-16:LRA=11:TP=-1.5")
        filters.append("acompressor=threshold=-20dB:ratio=4:attack=5:release=50")

        cmd = [
            "ffmpeg",
            "-i",
            str(audio_path.absolute()),
            "-af",
            ",".join(filters),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-y",
            str(output_path.absolute()),
            "-loglevel",
            "error",
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300, shell=True)
            if result.returncode == 0 and output_path.exists():
                size_mb = output_path.stat().st_size / (1024 * 1024)
                self.log(f"Normalizado: {audio_path.name} ({size_mb:.1f} MB)")
                return {"audio": audio_path.name, "status": "success", "size_mb": round(size_mb, 2)}
            else:
                raise RuntimeError(result.stderr or "FFmpeg error")
        except subprocess.TimeoutExpired:
            return {"audio": audio_path.name, "status": "error", "error": "Timeout (>5 min)"}
        except Exception as e:
            self.log(f"Error: {audio_path.name} - {e}")
            return {"audio": audio_path.name, "status": "error", "error": str(e)}

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        if not self._check_ffmpeg():
            result.status = "error"
            result.errors.append("FFmpeg no encontrado")
            return self._end(result)

        audio_files = self._get_audio_files()
        if not audio_files:
            result.status = "error"
            result.errors.append("No se encontraron audios WAV")
            return self._end(result)

        self.log(
            f"Audios a normalizar: {len(audio_files)} (noise_reduction={self.apply_noise_reduction})"
        )
        start_time = datetime.now()

        for i, audio_path in enumerate(audio_files, 1):
            self.log(f"[{i}/{len(audio_files)}] {audio_path.name}")
            item = self._normalize_single(audio_path)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.output_dir / item["audio"])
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
