"""
Router para descarga de reportes.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

router = APIRouter()

PROJECTS_ROOT = Path("./projects")


def _project_dir(project_id: int) -> Path:
    return PROJECTS_ROOT / f"project_{project_id}"


@router.get("/{project_id}/csv")
def list_csv_reports(project_id: int) -> list[str]:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    csv_dir = project_dir / "reports" / "csv"
    if not csv_dir.exists():
        return []
    return sorted(f.name for f in csv_dir.glob("*.csv"))


@router.get("/{project_id}/csv/{filename}")
def download_csv(project_id: int, filename: str) -> FileResponse:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    file_path = project_dir / "reports" / "csv" / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    return FileResponse(str(file_path), media_type="text/csv", filename=filename)


@router.get("/{project_id}/excel")
def list_excel_reports(project_id: int) -> list[str]:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    excel_dir = project_dir / "reports" / "excel"
    if not excel_dir.exists():
        return []
    return sorted(f.name for f in excel_dir.glob("*.xlsx"))


@router.get("/{project_id}/excel/{filename}")
def download_excel(project_id: int, filename: str) -> FileResponse:
    project_dir = _project_dir(project_id)
    if not project_dir.exists():
        raise HTTPException(status_code=404, detail="Proyecto no encontrado")
    file_path = project_dir / "reports" / "excel" / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Archivo no encontrado")
    return FileResponse(
        str(file_path),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
    )
