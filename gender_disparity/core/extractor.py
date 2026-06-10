"""
Paso 1: Extraccion de audio desde videos con FFmpeg.
"""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path

from .base import BaseStep, StepResult


class AudioExtractor(BaseStep):
    """Extrae audio WAV 16kHz mono desde archivos de video."""

    def __init__(self, project_paths: dict[str, Path]) -> None:
        super().__init__(project_paths, step_name="extract")
        self.videos_dir = project_paths["videos"]
        self.audio_dir = project_paths["audio"]
        self.audio_dir.mkdir(parents=True, exist_ok=True)

    def _check_ffmpeg(self) -> bool:
        try:
            result = subprocess.run(
                ["ffmpeg", "-version"],
                capture_output=True,
                text=True,
                shell=True,
            )
            if result.returncode == 0:
                version_line = result.stdout.split("\n")[0]
                self.log(f"FFmpeg encontrado: {version_line}")
                return True
        except FileNotFoundError:
            self.log("FFmpeg NO encontrado. Instala con: choco install ffmpeg (Windows)")
        except Exception as e:
            self.log(f"Error verificando FFmpeg: {e}")
        return False

    def _get_video_files(self) -> list[Path]:
        exts = ("*.mov", "*.MOV", "*.mp4", "*.MP4", "*.avi", "*.AVI", "*.mkv", "*.MKV")
        files: list[Path] = []
        for pattern in exts:
            files.extend(self.videos_dir.glob(pattern))
        return sorted(set(files))

    def _extract_single(self, video_path: Path) -> dict:
        audio_filename = video_path.stem + ".wav"
        audio_path = self.audio_dir / audio_filename

        if audio_path.exists():
            size_mb = audio_path.stat().st_size / (1024 * 1024)
            self.log(f"Saltando (ya existe): {audio_filename} ({size_mb:.1f} MB)")
            return {
                "video": video_path.name,
                "audio": audio_filename,
                "status": "skipped",
                "size_mb": round(size_mb, 2),
            }

        cmd = [
            "ffmpeg",
            "-i",
            str(video_path.absolute()),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-y",
            str(audio_path.absolute()),
            "-loglevel",
            "error",
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, shell=True)
            if result.returncode == 0 and audio_path.exists():
                size_mb = audio_path.stat().st_size / (1024 * 1024)
                self.log(f"Extraido: {audio_filename} ({size_mb:.1f} MB)")
                return {
                    "video": video_path.name,
                    "audio": audio_filename,
                    "status": "success",
                    "size_mb": round(size_mb, 2),
                }
            else:
                raise RuntimeError(result.stderr or "FFmpeg error desconocido")
        except subprocess.TimeoutExpired:
            self.log(f"Timeout: {video_path.name}")
            return {"video": video_path.name, "status": "error", "error": "Timeout (>10 min)"}
        except Exception as e:
            self.log(f"Error: {video_path.name} - {e}")
            return {"video": video_path.name, "status": "error", "error": str(e)}

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        if not self._check_ffmpeg():
            result.status = "error"
            result.errors.append("FFmpeg no encontrado")
            return self._end(result)

        video_files = self._get_video_files()
        if not video_files:
            self.log(f"No se encontraron videos en: {self.videos_dir.absolute()}")
            result.status = "error"
            result.errors.append("No se encontraron videos")
            return self._end(result)

        self.log(f"Videos encontrados: {len(video_files)}")
        start_time = datetime.now()

        for i, video_path in enumerate(video_files, 1):
            self.log(f"[{i}/{len(video_files)}] {video_path.name}")
            item = self._extract_single(video_path)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.audio_dir / item["audio"])
            elif item["status"] == "skipped":
                result.skipped += 1
            else:
                result.failed += 1
                result.errors.append(f"{item['video']}: {item.get('error', 'unknown')}")

        result.details["total_videos"] = len(video_files)
        result.details["avg_time_seconds"] = round(
            (datetime.now() - start_time).total_seconds() / max(len(video_files), 1), 2
        )
        return self._end(result)
