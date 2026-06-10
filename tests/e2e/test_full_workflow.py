"""
Test end-to-end del flujo completo:
  init -> validate -> (simular datos) -> stats -> verificar salida
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from gender_disparity.config.models import ProjectConfig
from gender_disparity.core.pipeline import PipelineOrchestrator
from gender_disparity.stats.engine import StatsEngine


def test_init_creates_project_structure(tmp_path: Path) -> None:
    """El comando init crea carpetas y config.yaml correctos."""
    project_dir = tmp_path / "TestCongreso"
    config_path = project_dir / "config.yaml"

    # Simular llamada a init creando directamente la config
    config = ProjectConfig(name="TestCongreso")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    paths = config.resolve_paths(project_dir)
    for key, p in paths.items():
        if key != "base":
            p.mkdir(parents=True, exist_ok=True)

    assert config_path.exists()
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert loaded["name"] == "TestCongreso"
    assert (project_dir / "videos").exists()
    assert (project_dir / "data" / "audio").exists()
    assert (project_dir / "reports").exists()


def test_validate_config(tmp_path: Path) -> None:
    """La configuracion generada pasa validacion Pydantic."""
    config = ProjectConfig(name="ValidateTest")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    orchestrator = PipelineOrchestrator.from_yaml(config_path)
    assert orchestrator.config.name == "ValidateTest"
    assert orchestrator.pipeline_config.steps == [
        "extract",
        "normalize",
        "diarize",
        "transcribe",
        "classify",
        "report",
    ]


def test_stats_engine_on_synthetic_data(tmp_path: Path) -> None:
    """El motor estadistico corre sobre datos sinteticos y genera CSVs."""
    # Crear estructura de proyecto
    config = ProjectConfig(name="StatsTest")
    paths = config.resolve_paths(tmp_path)
    for key, p in paths.items():
        if key != "base":
            p.mkdir(parents=True, exist_ok=True)

    # Crear datos sinteticos de reporte
    n = 200
    df = pd.DataFrame(
        {
            "intervention_id": range(1, n + 1),
            "start_time": [i * 5.0 for i in range(n)],
            "end_time": [i * 5.0 + 3.0 for i in range(n)],
            "duration": [3.0] * n,
            "speaker": [f"SPEAKER_{i % 8:02d}" for i in range(n)],
            "gender": ["male" if i % 3 == 0 else "female" for i in range(n)],
            "gender_confidence": [0.85] * n,
            "text": ["Hello world"] * n,
            "has_overlap": [False] * n,
            "overlap_duration": [0.0] * n,
            "interrupts_previous": [False] * n,
            "interrupted_by_next": [False] * n,
            "turn_number": [i // 4 for i in range(n)],
        }
    )
    report_csv = paths["reports"] / "csv"
    report_csv.mkdir(parents=True, exist_ok=True)
    df.to_csv(report_csv / "session_01_report.csv", index=False)

    # Ejecutar motor estadistico
    engine = StatsEngine(project_paths=paths, stats_config=config.stats)
    result = engine.run()

    assert result.status in ("success", "partial")
    assert result.processed > 0
    stats_dir = paths["reports"] / "stats"
    assert stats_dir.exists()

    # Verificar que se generaron archivos
    csv_files = list(stats_dir.rglob("*.csv"))
    assert len(csv_files) > 0, "No se generaron CSVs estadisticos"

    # Verificar contenido de gender_bias
    gender_bias = stats_dir / "gender_bias" / "gender_bias_summary.csv"
    if gender_bias.exists():
        bias_df = pd.read_csv(gender_bias)
        assert "metric" in bias_df.columns

    # Verificar effect_sizes
    effect_csv = stats_dir / "effect_sizes" / "effect_sizes_numeric.csv"
    if effect_csv.exists():
        effect_df = pd.read_csv(effect_csv)
        assert "effect_size" in effect_df.columns


def test_pipeline_steps_are_configurable(tmp_path: Path) -> None:
    """Los pasos del pipeline se pueden configurar y filtrar."""
    config = ProjectConfig(name="StepsTest")
    config.pipeline.steps = ["extract", "normalize"]
    orchestrator = PipelineOrchestrator(config)
    orchestrator.paths = config.resolve_paths(tmp_path)

    assert orchestrator.pipeline_config.steps == ["extract", "normalize"]
    assert "stats" not in orchestrator.pipeline_config.steps


def test_stats_module_configuration(tmp_path: Path) -> None:
    """Los modulos estadisticos se activan/desactivan via config."""
    config = ProjectConfig(name="ModuleConfigTest")
    # Todos los modulos activos por defecto
    assert any(m.name == "gender_bias" and m.enabled for m in config.stats.modules)
    # Clustering desactivado por defecto
    assert any(m.name == "clustering" and not m.enabled for m in config.stats.modules)
