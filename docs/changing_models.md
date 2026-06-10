# Changing Models

The suite is designed so that every ML model can be swapped via the project's `config.yaml` without touching Python code.

## 1. Speaker Diarization

**Current default**: `pyannote/speaker-diarization-3.1`

### Change in `config.yaml`

```yaml
pipeline:
  diarization:
    model: "pyannote/speaker-diarization-3.1"
    device: "auto"   # cpu, cuda, or auto
```

### Compatible alternatives

| Model | Notes |
|-------|-------|
| `pyannote/speaker-diarization-3.1` | Default; requires HF token |
| `pyannote/speaker-diarization@2.1` | Older version; lighter but less accurate |

### Adding a custom diarizer

If you want to use a completely different library (e.g., NVIDIA NeMo), create a new class inheriting from `BaseStep`:

```python
# gender_disparity/core/custom_diarizer.py
from gender_disparity.core.base import BaseStep, StepResult

class CustomDiarizer(BaseStep):
    def run(self) -> StepResult:
        ...
```

Then register it in `STEP_MAP` inside `gender_disparity/core/pipeline.py`.

## 2. Transcription

**Current default**: Whisper `base` (OpenAI)

### Change in `config.yaml`

```yaml
pipeline:
  transcription:
    model_size: "base"      # tiny, base, small, medium, large, large-v2, large-v3
    language: null          # null = auto-detect; or "en", "es", "fr", etc.
    device: "auto"
    temperature: 0.0
```

### Compatible alternatives

| Model | Size | Speed / Accuracy trade-off |
|-------|------|---------------------------|
| `tiny` | ~39 MB | Fastest, lowest accuracy |
| `base` | ~74 MB | Default balance |
| `small` | ~244 MB | Better accuracy |
| `medium` | ~769 MB | High accuracy |
| `large-v3` | ~1.5 GB | Best accuracy, slowest |

If you want to use a fine-tuned Whisper checkpoint (e.g., `whisper-large-v3-french`), set `model_size` to the local path or Hugging Face repo ID if you patch the `Transcriber._load_model` method.

## 3. Gender Classification

**Current default**: `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech`

### Change in `config.yaml`

```yaml
pipeline:
  gender:
    model_name: "alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech"
    f0_threshold: 165.0
    confidence_threshold: 0.5
```

### Compatible alternatives

| Model | Notes |
|-------|-------|
| `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech` | Default; trained on English + multi-language data |
| `facebook/wav2vec2-xlsr-53` | Base model without gender head; requires fine-tuning |

If you train your own gender classifier on a custom dataset (e.g., for a specific language or age group), upload it to Hugging Face or save it locally, then update `model_name` to the path or repo ID.

### Disabling pitch or model classifier

Currently the `GenderClassifier` always runs both pitch and model. To disable one, edit `gender_disparity/core/gender_classifier.py` and comment out the corresponding branch in `classify_speaker()`.

## 4. Statistical Modules

**Current defaults**: `effect_sizes`, `gender_bias`, `interruption`, `regression` enabled; `clustering`, `mixed_effects`, `bayesian` disabled.

### Change in `config.yaml`

```yaml
stats:
  modules:
    - name: effect_sizes
      enabled: true
      params: {}
    - name: clustering
      enabled: true
      params:
        n_clusters: 3
        max_k: 8
```

Each module accepts module-specific `params` that are passed as `**kwargs` to the class constructor.

### Adding a custom stats module

1. Create a class inheriting from `BaseStatsModule`:

```python
# gender_disparity/stats/modules/my_module.py
from gender_disparity.stats.base import BaseStatsModule

class MyModule(BaseStatsModule):
    @property
    def name(self) -> str:
        return "my_module"

    def run(self, df):
        ...
        self.save_csv(df_result, "my_output.csv")
        return {"metric": value}
```

2. Register it in `StatsEngine._load_modules()` inside `gender_disparity/stats/engine.py`.

3. Enable it in `config.yaml` under `stats.modules`.

## 5. Audio Normalization Parameters

All FFmpeg audio filters are exposed in `config.yaml`:

```yaml
pipeline:
  audio:
    sample_rate: 16000
    channels: 1
    apply_noise_reduction: true
    highpass_freq: 200
    lowpass_freq: 3000
    loudnorm_target: -16
    loudnorm_range: 11
    loudnorm_peak: -1.5
```

Adjust these if your input audio has different characteristics (e.g., telephone recordings may need a narrower bandpass).
