# Architecture

## Overview

Gender Disparity Suite is a Python package that refactors a monolithic audio-analysis pipeline into a reusable, configurable software suite. It processes conference recordings (video or audio) through a seven-stage pipeline and applies a modular statistical engine to quantify gender-based participation disparities.

## High-level Flow

```
Video / Audio Input
       |
       v
+-------------------------+
| 1. Audio Extraction     |  ffmpeg: video -> WAV mono 16 kHz
+-------------------------+
       |
       v
+-------------------------+
| 2. Audio Normalization  |  EBU R128 loudnorm, optional NR
+-------------------------+
       |
       v
+-------------------------+
| 3. Speaker Diarization    |  PyAnnote Audio 3.1 (HF token)
+-------------------------+
       |
       v
+-------------------------+
| 4. Transcription        |  OpenAI Whisper per segment
+-------------------------+
       |
       v
+-------------------------+
| 5. Gender Classification|  Dual: pitch F0 + wav2vec2
+-------------------------+
       |
       v
+-------------------------+
| 6. Report Generation    |  CSV + Excel with overlaps & interruptions
+-------------------------+
       |
       v
+-------------------------+
| 7. Statistical Engine   |  Modular: effect sizes, bias, interruption,
|                         |  regression, clustering, mixed effects,
|                         |  Bayesian
+-------------------------+
       |
       v
   Reports, Plots, JSON
```

## Package Structure

```
gender_disparity/
  core/          # Pipeline steps (6) + orchestrator
  stats/         # Statistical engine + modules
  config/        # Pydantic models for declarative YAML config
  api/           # FastAPI REST backend
  cli/           # Typer CLI entry point
  utils/         # Logging configuration
```

## Key Design Decisions

- **Isolated projects**: each conference is a folder with its own `config.yaml`, input videos, and output directories. There is no global mutable state.
- **Declarative configuration**: all hyperparameters, model names, device settings, and pipeline steps are declared in YAML and validated with Pydantic.
- **Lazy imports**: `core/__init__.py` and `stats/modules/__init__.py` use `__getattr__` so that importing `BaseStep` does not load PyTorch, Transformers, or scikit-learn.
- **Base classes**: `BaseStep` and `BaseStatsModule` enforce a uniform interface: every step or stats module implements `run()` and logs to both a per-step file and `structlog`.
- **Frontend decoupling**: the React frontend is built independently and can be served statically by the FastAPI backend or deployed separately.

## Technology Stack

| Layer | Technology |
|-------|------------|
| Audio extraction / normalization | FFmpeg (EBU R128, loudnorm, noise reduction) |
| Speaker diarization | PyAnnote Audio 3.1, torchaudio |
| Transcription | OpenAI Whisper |
| Gender classification | Praat (parselmouth) for F0 + Wav2Vec2 (Transformers) |
| Statistical analysis | pandas, scipy, statsmodels, scikit-learn |
| Backend API | FastAPI, uvicorn |
| Frontend | React + TypeScript + Vite + TailwindCSS |
| CLI | Typer + Rich |
| Configuration | Pydantic v2 + PyYAML |
| Logging | structlog |
| Task queue (optional) | Celery + Redis |
