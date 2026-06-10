from pathlib import Path

from gender_disparity.config.models import ProjectConfig
from gender_disparity.core.pipeline import STEP_MAP, PipelineOrchestrator


def test_step_map_complete():
    assert set(STEP_MAP.keys()) == {
        "extract",
        "normalize",
        "diarize",
        "consolidate",
        "transcribe",
        "classify",
        "report",
        "stats",
    }


def test_orchestrator_from_config():
    config = ProjectConfig(name="Test")
    orchestrator = PipelineOrchestrator(config)
    assert orchestrator.config.name == "Test"
    assert "base" in orchestrator.paths
    assert "videos" in orchestrator.paths


def test_create_directories(tmp_path: Path):
    config = ProjectConfig(name="Test")
    orchestrator = PipelineOrchestrator(config)
    orchestrator.paths = config.resolve_paths(tmp_path)
    orchestrator._create_directories()
    assert (tmp_path / "videos").exists()
    assert (tmp_path / "data" / "audio").exists()
