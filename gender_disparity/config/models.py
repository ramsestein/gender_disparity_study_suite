"""
Modelos Pydantic para la configuracion declarativa de cada proyecto/congreso.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class PathsConfig(BaseModel):
    """Rutas de directorios para un proyecto."""

    videos: str = Field(default="videos", description="Carpeta de entrada con los videos")
    audio: str = Field(default="data/audio", description="Audio extraido")
    audio_normalized: str = Field(default="data/audio_normalized", description="Audio normalizado")
    diarization: str = Field(default="data/diarization", description="Segmentos de diarizacion")
    transcription: str = Field(default="data/transcription", description="Transcripciones")
    gender_classification: str = Field(
        default="data/gender_classification", description="Clasificacion de genero"
    )
    reports: str = Field(default="reports", description="Reportes finales")
    logs: str = Field(default="logs", description="Logs de procesamiento")


class AudioConfig(BaseModel):
    """Parametros de procesamiento de audio."""

    sample_rate: int = Field(default=16000, ge=8000, le=48000)
    channels: int = Field(default=1, ge=1, le=2)
    codec: str = Field(default="pcm_s16le")
    apply_noise_reduction: bool = Field(default=True)
    highpass_freq: int = Field(default=200, ge=50, le=1000)
    lowpass_freq: int = Field(default=3000, ge=1000, le=8000)
    loudnorm_target: int = Field(default=-16, ge=-30, le=-5)
    loudnorm_range: int = Field(default=11, ge=1, le=20)
    loudnorm_peak: float = Field(default=-1.5, ge=-6.0, le=-0.1)


class DiarizationConfig(BaseModel):
    """Parametros de diarizacion con PyAnnote."""

    model: str = Field(default="pyannote/speaker-diarization-3.1")
    device: Literal["cpu", "cuda", "auto"] = Field(default="auto")
    hf_token: str | None = Field(default=None, description="Token de Hugging Face")
    expected_speakers: int | None = Field(
        default=None, description="Numero esperado de speakers. Si se especifica, se consolidaran post-diarizacion"
    )


class TranscriptionConfig(BaseModel):
    """Parametros de transcripcion con Whisper."""

    model_size: Literal["tiny", "base", "small", "medium", "large", "large-v2", "large-v3"] = Field(
        default="base"
    )
    language: str | None = Field(
        default=None, description="Codigo ISO del idioma (ej. 'en', 'es'). None = auto-detect"
    )
    device: Literal["cpu", "cuda", "auto"] = Field(default="auto")
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)


class GenderConfig(BaseModel):
    """Parametros de clasificacion de genero."""

    f0_threshold: float = Field(default=165.0, description="Umbral de frecuencia fundamental (Hz)")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    model_name: str = Field(default="alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech")


class SpeakerRegistryConfig(BaseModel):
    """Configuracion del registro de ponentes para validacion nominal."""

    enabled: bool = Field(default=False)
    file: str | None = Field(
        default=None, description="Ruta a CSV con columnas: name, role, specialty, country, gender"
    )
    fuzzy_threshold: float = Field(default=80.0, ge=0.0, le=100.0)


class StatsModuleConfig(BaseModel):
    """Cada modulo estadistico puede activarse/desactivarse."""

    name: str
    enabled: bool = True
    params: dict = Field(default_factory=dict)


class StatsConfig(BaseModel):
    """Configuracion del motor estadistico."""

    modules: list[StatsModuleConfig] = Field(
        default_factory=lambda: [
            StatsModuleConfig(name="effect_sizes", enabled=True),
            StatsModuleConfig(name="gender_bias", enabled=True),
            StatsModuleConfig(name="interruption", enabled=True),
            StatsModuleConfig(name="regression", enabled=True),
            StatsModuleConfig(name="clustering", enabled=False),
            StatsModuleConfig(name="mixed_effects", enabled=False),
            StatsModuleConfig(name="bayesian", enabled=False),
        ]
    )
    output_format: Literal["csv", "excel", "parquet", "all"] = Field(default="all")
    generate_markdown: bool = Field(default=True)
    generate_plots: bool = Field(default=True)


class PipelineConfig(BaseModel):
    """Configuracion completa del pipeline de audio (pasos 1-6)."""

    audio: AudioConfig = Field(default_factory=AudioConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    gender: GenderConfig = Field(default_factory=GenderConfig)
    speaker_registry: SpeakerRegistryConfig = Field(default_factory=SpeakerRegistryConfig)
    steps: list[str] = Field(
        default=["extract", "normalize", "diarize", "transcribe", "classify", "report"],
        description="Orden de ejecucion de los pasos del pipeline",
    )


class ProjectConfig(BaseModel):
    """Configuracion de un proyecto/congreso individual."""

    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(default="")
    event_date: str | None = Field(default=None)
    location: str | None = Field(default=None)
    organizer: str | None = Field(default=None)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    stats: StatsConfig = Field(default_factory=StatsConfig)

    @field_validator("name")
    @classmethod
    def name_no_special_chars(cls, v: str) -> str:
        forbidden = set("<>:\\/|?*")
        if any(c in forbidden for c in v):
            raise ValueError(f"El nombre del proyecto no puede contener caracteres: {forbidden}")
        return v.strip()

    def resolve_paths(self, base_dir: Path) -> dict[str, Path]:
        """Devuelve rutas absolutas para cada directorio del proyecto."""
        return {
            "base": base_dir,
            "videos": base_dir / self.paths.videos,
            "audio": base_dir / self.paths.audio,
            "audio_normalized": base_dir / self.paths.audio_normalized,
            "diarization": base_dir / self.paths.diarization,
            "transcription": base_dir / self.paths.transcription,
            "gender_classification": base_dir / self.paths.gender_classification,
            "reports": base_dir / self.paths.reports,
            "logs": base_dir / self.paths.logs,
        }


class AppConfig(BaseSettings):
    """Configuracion global de la aplicacion (env vars + defaults)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    hf_token: str | None = Field(default=None, description="Token por defecto de Hugging Face")
    database_url: str = Field(default="sqlite:///gender_disparity.db")
    redis_url: str = Field(default="redis://localhost:6379/0")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(default="INFO")
    default_project_dir: str = Field(default=".")
    max_upload_size_mb: int = Field(default=2048, ge=1)
    celery_broker_url: str | None = Field(default=None)
    celery_result_backend: str | None = Field(default=None)

    def get_celery_broker(self) -> str:
        return self.celery_broker_url or self.redis_url

    def get_celery_backend(self) -> str:
        return self.celery_result_backend or self.redis_url
