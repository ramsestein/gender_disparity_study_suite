# Gender Disparity Suite

A reusable Python toolkit for automatically analysing gender-based participation disparity in conferences, congresses, and academic events from video recordings.

## What it does

1. Extracts and normalises audio from video files.
2. Performs speaker diarization to identify who speaks when.
3. Transcribes each speaker segment.
4. Classifies the gender of each speaker.
5. Detects overlaps and interruptions.
6. Generates statistical reports (effect sizes, regression, clustering, Bayesian analysis).

## Architecture

```
gender_disparity/          # Installable Python package
  core/                    # 7-step audio pipeline
  stats/                   # Modular statistical engine
  config/                  # Declarative YAML + Pydantic models
  api/                     # FastAPI REST backend
  cli/                     # Typer CLI entry point
  utils/                   # Logging, helpers
frontend/                   # React + TypeScript + TailwindCSS + Vite
tests/                      # pytest (unit + e2e)
docs/                       # Architecture, contributing, models, results
```

## Quick Start

### Prerequisites

- Python 3.10+
- FFmpeg installed and on PATH
- Node.js 18+ (for the web frontend)
- Hugging Face token (for PyAnnote speaker diarization)

### 1. Install

```bash
git clone https://github.com/ramsestein/gender_disparity_analysis.git
cd gender_disparity_analysis

python -m venv venv
source venv/bin/activate  # Linux / macOS
# or: venv\Scripts\activate  # Windows

pip install -e ".[dev]"

# Optional: web frontend
cd frontend
npm install
npm run build
cd ..
```

### 2. Set your Hugging Face token

```bash
# Linux / macOS
export HF_TOKEN=hf_...

# Windows PowerShell
$env:HF_TOKEN = "hf_..."
```

### 3. Create a project and run the pipeline

```bash
# Create a new project
gender-disparity init "MyConference2025"

# Place videos in: MyConference2025/videos/

# Run the full pipeline
gender-disparity run MyConference2025/config.yaml

# Run specific steps only
gender-disparity run MyConference2025/config.yaml --steps extract,normalize,diarize

# Validate configuration without running anything
gender-disparity validate MyConference2025/config.yaml

# Check project status
gender-disparity status MyConference2025/config.yaml

# Run statistics on existing reports
gender-disparity stats MyConference2025/config.yaml
```

## Web Application

```bash
# Terminal 1 — backend
uvicorn gender_disparity.api.main:app --reload --port 8000

# Terminal 2 — frontend dev server
cd frontend
npm run dev

# Open http://localhost:3000
```

The web UI lets you create projects, upload videos, trigger pipeline runs, monitor progress, and download reports.

## Project Configuration

Each event is an isolated project with its own `config.yaml`:

```yaml
name: "MyConference2025"
description: "Gender disparity analysis"
paths:
  videos: videos
  audio: data/audio
  audio_normalized: data/audio_normalized
  diarization: data/diarization
  transcription: data/transcription
  gender_classification: data/gender_classification
  reports: reports
  logs: logs
pipeline:
  audio:
    apply_noise_reduction: true
    loudnorm_target: -16
  diarization:
    model: pyannote/speaker-diarization-3.1
    device: auto
  transcription:
    model_size: base          # tiny, base, small, medium, large-v3
    language: null            # null = auto-detect
  gender:
    f0_threshold: 165.0
    model_name: "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
  steps:
    - extract
    - normalize
    - diarize
    - transcribe
    - classify
    - report
stats:
  modules:
    - name: effect_sizes
      enabled: true
    - name: gender_bias
      enabled: true
    - name: interruption
      enabled: true
    - name: regression
      enabled: true
    - name: clustering
      enabled: false
    - name: mixed_effects
      enabled: false
    - name: bayesian
      enabled: false
```

## Pipeline Steps

1. **extract** — Extract WAV 16 kHz mono audio from videos via FFmpeg.
2. **normalize** — Normalise audio with EBU R128 loudnorm, optional noise reduction.
3. **diarize** — Identify speakers and timestamps with PyAnnote Audio 3.1.
4. **transcribe** — Transcribe each segment with OpenAI Whisper.
5. **classify** — Classify speaker gender using a dual approach: pitch F0 threshold + wav2vec2.
6. **report** — Generate CSV and Excel reports with overlap and interruption annotations.
7. **stats** — Run the modular statistical engine on consolidated reports.

## Documentation

- [`docs/architecture.md`](docs/architecture.md) — System design and technology stack.
- [`docs/changing_models.md`](docs/changing_models.md) — How to swap ML models without touching code.
- [`docs/open_questions.md`](docs/open_questions.md) — Known limitations and research questions.
- [`docs/contributing.md`](docs/contributing.md) — Development setup and contribution guidelines.
- [`docs/results/README.md`](docs/results/README.md) — Sample output from a real conference video.

## Quality Gates

```bash
# Linting & formatting
ruff check gender_disparity tests
ruff format gender_disparity tests

# Tests
pytest tests/ -v
```

All 12 tests (including 5 end-to-end) pass.

## Docker (optional)

```bash
docker-compose up --build
```

## License

MIT — see [`LICENSE`](LICENSE).

## Citation

If you use this software in your research, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).
