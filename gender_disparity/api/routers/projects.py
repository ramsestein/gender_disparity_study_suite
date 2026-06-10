"""
Router para CRUD de proyectos.
"""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from gender_disparity.api.models import ProjectCreate, ProjectList, ProjectResponse, ProjectStatus
from gender_disparity.config.models import ProjectConfig
from gender_disparity.stats.engine import StatsEngine

router = APIRouter()

PROJECTS_ROOT = Path("./projects")


def _project_dir(project_id: int) -> Path:
    return PROJECTS_ROOT / f"project_{project_id}"


def _load_config(project_dir: Path) -> ProjectConfig:
    config_path = project_dir / "config.yaml"
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return ProjectConfig(**data)


def _project_to_response(project_id: int, project_dir: Path) -> ProjectResponse:
    config = _load_config(project_dir)
    return ProjectResponse(
        id=project_id,
        name=config.name,
        description=config.description,
        event_date=config.event_date,
        location=config.location,
        organizer=config.organizer,
        config_path=str((project_dir / "config.yaml").absolute()),
        created_at=datetime.fromtimestamp(project_dir.stat().st_ctime),
        updated_at=datetime.fromtimestamp(project_dir.stat().st_mtime),
    )


@router.post("/", response_model=ProjectResponse)
def create_project(data: ProjectCreate) -> ProjectResponse:
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        (
            int(d.name.split("_")[1])
            for d in PROJECTS_ROOT.glob("project_*")
            if d.name.startswith("project_")
        ),
        default=[],
    )
    next_id = max(existing) + 1 if existing else 1

    project_dir = _project_dir(next_id)
    project_dir.mkdir(parents=True, exist_ok=True)

    config = ProjectConfig(
        name=data.name,
        description=data.description,
        event_date=data.event_date,
        location=data.location,
        organizer=data.organizer,
    )
    config_path = project_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Crear carpetas
    paths = config.resolve_paths(project_dir)
    for key, p in paths.items():
        if key != "base":
            p.mkdir(parents=True, exist_ok=True)

    return _project_to_response(next_id, project_dir)


@router.get("/", response_model=ProjectList)
def list_projects() -> ProjectList:
    PROJECTS_ROOT.mkdir(parents=True, exist_ok=True)
    projects = []
    for project_dir in sorted(PROJECTS_ROOT.glob("project_*")):
        if project_dir.is_dir():
            project_id = int(project_dir.name.split("_")[1])
            try:
                projects.append(_project_to_response(project_id, project_dir))
            except Exception:
                continue
    return ProjectList(projects=projects)


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int) -> ProjectResponse:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    return _project_to_response(project_id, project_dir)


@router.delete("/{project_id}")
def delete_project(project_id: int) -> dict[str, str]:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    shutil.rmtree(project_dir)
    return {"message": f"Proyecto {project_id} eliminado"}


@router.post("/{project_id}/videos")
def upload_video(
    project_id: int,
    file: UploadFile = File(...),
    filename: str | None = Form(None),
) -> dict[str, str]:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")

    config = _load_config(project_dir)
    videos_dir = project_dir / config.paths.videos
    videos_dir.mkdir(parents=True, exist_ok=True)

    dest_name = filename or (file.filename or "video.mp4")
    dest_path = videos_dir / dest_name
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    return {"message": f"Video subido: {dest_name}", "path": str(dest_path)}


@router.get("/{project_id}/status", response_model=ProjectStatus)
def get_project_status(project_id: int) -> ProjectStatus:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")

    config = _load_config(project_dir)
    from gender_disparity.api.models import PipelineStatusResponse
    from gender_disparity.core.pipeline import PipelineOrchestrator

    orchestrator = PipelineOrchestrator(config)
    paths = orchestrator.paths

    # Contar archivos por etapa
    stages = {
        "videos": {"files": len(list(paths["videos"].glob("*.*"))), "ready": True},
        "audio": {
            "files": len(list(paths["audio"].glob("*.wav"))),
            "ready": paths["audio"].exists(),
        },
        "audio_normalized": {
            "files": len(list(paths["audio_normalized"].glob("*.wav"))),
            "ready": paths["audio_normalized"].exists(),
        },
        "diarization": {
            "files": len(list(paths["diarization"].glob("*.csv"))),
            "ready": paths["diarization"].exists(),
        },
        "transcription": {
            "files": len(list(paths["transcription"].glob("*.csv"))),
            "ready": paths["transcription"].exists(),
        },
        "gender_classification": {
            "files": len(list(paths["gender_classification"].glob("*.json"))),
            "ready": paths["gender_classification"].exists(),
        },
        "reports": {
            "files": len(list((paths["reports"] / "csv").glob("*.csv"))),
            "ready": paths["reports"].exists(),
        },
    }

    # Leer resultado de pipeline si existe
    pipeline_result_path = paths["reports"] / "pipeline_result.json"
    pipeline_status = PipelineStatusResponse(
        project_id=project_id,
        project_name=config.name,
        status="pending",
    )
    if pipeline_result_path.exists():
        import json

        data = json.loads(pipeline_result_path.read_text(encoding="utf-8"))
        pipeline_status.status = data.get("overall_status", "unknown")
        pipeline_status.started_at = (
            datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None
        )
        pipeline_status.finished_at = (
            datetime.fromisoformat(data["finished_at"]) if data.get("finished_at") else None
        )
        pipeline_status.duration_seconds = data.get("duration_seconds")
        pipeline_status.steps_completed = sum(
            1 for s in data.get("steps", []) if s["status"] == "success"
        )
        pipeline_status.steps_total = len(data.get("steps", []))

    # Leer reportes
    reports = []
    for csv_file in (paths["reports"] / "csv").glob("*_report.csv"):
        try:
            import pandas as pd

            df = pd.read_csv(csv_file)
            gender_counts = df["gender"].value_counts().to_dict()
            gender_duration = df.groupby("gender")["duration"].sum().to_dict()
            from gender_disparity.api.models import ReportSummary

            reports.append(
                ReportSummary(
                    audio_name=csv_file.stem.replace("_report", ""),
                    n_interventions=len(df),
                    n_turns=int(df["turn_number"].max()),
                    n_overlaps=int(df["has_overlap"].sum()),
                    n_interruptions=int(df["interrupts_previous"].sum()),
                    gender_distribution=gender_counts,
                    gender_duration={k: round(v, 2) for k, v in gender_duration.items()},
                )
            )
        except Exception:
            continue

    return ProjectStatus(
        project=_project_to_response(project_id, project_dir),
        pipeline_status=pipeline_status,
        reports=reports,
        stages=stages,
    )


@router.post("/{project_id}/stats")
def run_stats(project_id: int) -> dict[str, Any]:
    """Ejecuta el motor estadistico sobre los reportes del proyecto."""
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")

    config = _load_config(project_dir)
    paths = config.resolve_paths(project_dir)
    engine = StatsEngine(project_paths=paths, stats_config=config.stats)
    result = engine.run()
    return {
        "project_id": project_id,
        "status": result.status,
        "modules_ran": result.details.get("modules_ran", 0),
        "modules_total": result.details.get("modules_total", 0),
        "errors": result.errors,
    }
