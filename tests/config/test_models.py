from pathlib import Path

import pytest

from gender_disparity.config.models import PipelineConfig, ProjectConfig


def test_project_config_validation():
    config = ProjectConfig(name="Test Congress")
    assert config.name == "Test Congress"
    assert config.pipeline.steps == [
        "extract",
        "normalize",
        "diarize",
        "transcribe",
        "classify",
        "report",
    ]


def test_project_config_invalid_name():
    with pytest.raises(ValueError):
        ProjectConfig(name="Test<Invalid>")


def test_resolve_paths():
    config = ProjectConfig(name="Test")
    paths = config.resolve_paths(Path("/tmp/test"))
    assert paths["base"] == Path("/tmp/test")
    assert paths["videos"] == Path("/tmp/test/videos")
    assert paths["reports"] == Path("/tmp/test/reports")


def test_pipeline_config_defaults():
    pipeline = PipelineConfig()
    assert pipeline.audio.sample_rate == 16000
    assert pipeline.diarization.model == "pyannote/speaker-diarization-3.1"
    assert pipeline.transcription.model_size == "base"
    assert pipeline.gender.f0_threshold == 165.0
