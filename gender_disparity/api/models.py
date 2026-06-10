"""
Modelos Pydantic para la API REST.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = ""
    event_date: str | None = None
    location: str | None = None
    organizer: str | None = None


class ProjectResponse(BaseModel):
    id: int
    name: str
    description: str
    event_date: str | None
    location: str | None
    organizer: str | None
    config_path: str
    created_at: datetime
    updated_at: datetime | None = None


class ProjectList(BaseModel):
    projects: list[ProjectResponse]


class PipelineRunRequest(BaseModel):
    steps: list[str] | None = None
    hf_token: str | None = None


class PipelineStatusResponse(BaseModel):
    project_id: int
    project_name: str
    status: str
    started_at: datetime | None = None
    finished_at: datetime | None = None
    duration_seconds: float | None = None
    current_step: str | None = None
    steps_completed: int = 0
    steps_total: int = 0


class StepResultResponse(BaseModel):
    step_name: str
    status: str
    processed: int
    skipped: int
    failed: int
    duration_seconds: float
    errors: list[str]


class ReportSummary(BaseModel):
    audio_name: str
    n_interventions: int
    n_turns: int
    n_overlaps: int
    n_interruptions: int
    gender_distribution: dict[str, int]
    gender_duration: dict[str, float]


class ProjectStatus(BaseModel):
    project: ProjectResponse
    pipeline_status: PipelineStatusResponse
    reports: list[ReportSummary]
    stages: dict[str, dict[str, Any]]
