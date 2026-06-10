"""
Router para ejecucion del pipeline.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException

from gender_disparity.api.models import PipelineRunRequest, PipelineStatusResponse
from gender_disparity.config.models import ProjectConfig
from gender_disparity.core.pipeline import PipelineOrchestrator

router = APIRouter()

PROJECTS_ROOT = Path("./projects")

_running: dict[int, PipelineOrchestrator] = {}


def _project_dir(project_id: int) -> Path:
    return PROJECTS_ROOT / f"project_{project_id}"


def _load_config(project_dir: Path) -> ProjectConfig:
    import yaml

    data = yaml.safe_load((project_dir / "config.yaml").read_text(encoding="utf-8"))
    return ProjectConfig(**data)


def _run_pipeline(project_id: int, request: PipelineRunRequest) -> None:
    project_dir = _project_dir(project_id)
    config = _load_config(project_dir)
    orchestrator = PipelineOrchestrator(config)

    if request.hf_token:
        orchestrator.pipeline_config.diarization.hf_token = request.hf_token

    _running[project_id] = orchestrator
    try:
        orchestrator.run(steps=request.steps)
    finally:
        _running.pop(project_id, None)


@router.post("/{project_id}/run")
def run_pipeline(
    project_id: int, request: PipelineRunRequest, background_tasks: BackgroundTasks
) -> dict[str, str]:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")

    if project_id in _running:
        raise HTTPException(
            status_code=409, detail="El pipeline ya esta en ejecucion para este proyecto"
        )

    background_tasks.add_task(_run_pipeline, project_id, request)
    return {"message": "Pipeline iniciado en segundo plano", "project_id": str(project_id)}


@router.get("/{project_id}/status", response_model=PipelineStatusResponse)
def get_pipeline_status(project_id: int) -> PipelineStatusResponse:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")

    config = _load_config(project_dir)
    status = PipelineStatusResponse(
        project_id=project_id,
        project_name=config.name,
        status="running" if project_id in _running else "pending",
    )

    # Leer resultado si existe
    result_path = project_dir / config.paths.reports / "pipeline_result.json"
    if result_path.exists():
        import json
        from datetime import datetime

        data = json.loads(result_path.read_text(encoding="utf-8"))
        status.status = data.get("overall_status", status.status)
        status.started_at = (
            datetime.fromisoformat(data["started_at"]) if data.get("started_at") else None
        )
        status.finished_at = (
            datetime.fromisoformat(data["finished_at"]) if data.get("finished_at") else None
        )
        status.duration_seconds = data.get("duration_seconds")
        status.steps_completed = sum(1 for s in data.get("steps", []) if s["status"] == "success")
        status.steps_total = len(data.get("steps", []))

    return status


@router.post("/{project_id}/cancel")
def cancel_pipeline(project_id: int) -> dict[str, str]:
    if project_id not in _running:
        return {"message": "No hay pipeline en ejecucion"}
    # Nota: en procesos reales requeriria Celery para cancelacion robusta
    _running.pop(project_id, None)
    return {"message": "Pipeline marcado para cancelacion"}
