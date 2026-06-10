"""
CLI principal de gender-disparity. Comandos:
  init     -> Crea un nuevo proyecto con config.yaml
  run      -> Ejecuta el pipeline completo o pasos individuales
  validate -> Valida la configuracion de un proyecto
  status   -> Muestra el estado de un proyecto
"""

from __future__ import annotations

from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from gender_disparity.config.models import ProjectConfig
from gender_disparity.core.pipeline import PipelineOrchestrator
from gender_disparity.stats.engine import StatsEngine

app = typer.Typer(help="Suite de analisis de disparidad de genero en conferencias")
console = Console()


@app.command()
def init(
    name: str = typer.Argument(..., help="Nombre del proyecto/congreso"),
    path: Path | None = typer.Option(
        None, "--path", "-p", help="Ruta base del proyecto (default: ./<name>)"
    ),
    with_speakers: bool = typer.Option(
        False, "--with-speakers", help="Incluir template de speakers.csv"
    ),
) -> None:
    """Crea un nuevo proyecto con estructura de carpetas y config.yaml."""
    base_dir = path or Path(name)
    base_dir.mkdir(parents=True, exist_ok=True)

    config = ProjectConfig(name=name)
    config_dict = config.model_dump()
    config_path = base_dir / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(config_dict, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    # Crear carpetas del proyecto
    paths = config.resolve_paths(base_dir)
    for key, p in paths.items():
        if key != "base":
            p.mkdir(parents=True, exist_ok=True)

    # Crear subcarpeta videos
    paths["videos"].mkdir(parents=True, exist_ok=True)

    # Template de speakers.csv
    if with_speakers:
        speakers_path = base_dir / "speakers.csv"
        speakers_path.write_text("name,role,specialty,country,gender\n", encoding="utf-8")

    console.print(f"[green]Proyecto '{name}' creado en:[/green] {base_dir.absolute()}")
    console.print(f"[blue]Configuracion:[/blue] {config_path.absolute()}")
    console.print("\n[yellow]Siguientes pasos:[/yellow]")
    console.print(f"  1. Coloca los videos en: {paths['videos'].absolute()}")
    console.print(f"  2. Edita la configuracion en: {config_path.absolute()}")
    console.print(f"  3. Ejecuta: [bold]gender-disparity run {config_path}[/bold]")


@app.command()
def run(
    config: Path = typer.Argument(
        ..., exists=True, readable=True, help="Ruta a config.yaml del proyecto"
    ),
    steps: str | None = typer.Option(
        None,
        "--steps",
        "-s",
        help="Pasos a ejecutar separados por coma (ej: extract,normalize,diarize)",
    ),
    hf_token: str | None = typer.Option(
        None, "--hf-token", help="Token de Hugging Face (override de .env)"
    ),
) -> None:
    """Ejecuta el pipeline de analisis para un proyecto."""
    if not config.name.endswith(".yaml"):
        config = config / "config.yaml"

    orchestrator = PipelineOrchestrator.from_yaml(config)

    # Override de token HF si se pasa por CLI
    if hf_token:
        orchestrator.pipeline_config.diarization.hf_token = hf_token

    step_list = steps.split(",") if steps else None
    result = orchestrator.run(steps=step_list)

    console.print("\n[bold]Resumen del pipeline:[/bold]")
    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Paso")
    table.add_column("Estado")
    table.add_column("Procesados")
    table.add_column("Saltados")
    table.add_column("Fallidos")
    table.add_column("Tiempo (s)")

    for step in result.steps:
        status_color = (
            "green" if step.status == "success" else "red" if step.status == "error" else "yellow"
        )
        table.add_row(
            step.step_name,
            f"[{status_color}]{step.status}[/{status_color}]",
            str(step.processed),
            str(step.skipped),
            str(step.failed),
            f"{step.duration_seconds:.1f}",
        )

    console.print(table)
    overall = (
        "[green]EXITOSO[/green]" if result.overall_status == "success" else "[red]CON ERRORES[/red]"
    )
    console.print(f"\nEstado global: {overall} ({result.duration_seconds:.1f}s)")


@app.command()
def validate(
    config: Path = typer.Argument(..., exists=True, readable=True, help="Ruta a config.yaml"),
) -> None:
    """Valida la configuracion de un proyecto sin ejecutar nada."""
    try:
        orchestrator = PipelineOrchestrator.from_yaml(config)
        console.print(f"[green]Configuracion valida:[/green] {config.absolute()}")
        console.print(f"  Nombre: {orchestrator.config.name}")
        console.print(f"  Pasos configurados: {', '.join(orchestrator.pipeline_config.steps)}")
        for key, p in orchestrator.paths.items():
            exists = "[green]OK[/green]" if p.exists() else "[dim]No existe aun[/dim]"
            console.print(f"  [{key}] {p} -> {exists}")
    except Exception as e:
        console.print(f"[red]Configuracion invalida:[/red] {e}")
        raise typer.Exit(1) from e


@app.command()
def status(
    config: Path = typer.Argument(..., exists=True, readable=True, help="Ruta a config.yaml"),
) -> None:
    """Muestra el estado actual de un proyecto (archivos presentes, progreso)."""
    orchestrator = PipelineOrchestrator.from_yaml(config)
    paths = orchestrator.paths

    console.print(f"\n[bold]Proyecto:[/bold] {orchestrator.config.name}")
    table = Table(show_header=True, header_style="bold blue")
    table.add_column("Etapa")
    table.add_column("Archivos")
    table.add_column("Estado")

    stages = [
        ("Videos (input)", paths["videos"], ["*.mov", "*.mp4", "*.avi", "*.mkv"]),
        ("Audio extraido", paths["audio"], ["*.wav"]),
        ("Audio normalizado", paths["audio_normalized"], ["*.wav"]),
        ("Diarizacion", paths["diarization"], ["*.csv"]),
        ("Transcripcion", paths["transcription"], ["*.csv"]),
        ("Clasificacion genero", paths["gender_classification"], ["*.json"]),
        ("Reportes", paths["reports"] / "csv", ["*.csv"]),
    ]

    for stage_name, stage_path, patterns in stages:
        count = sum(len(list(stage_path.glob(p))) for p in patterns)
        status_str = "[green]Listo[/green]" if count > 0 else "[dim]Pendiente[/dim]"
        table.add_row(stage_name, str(count), status_str)

    console.print(table)


@app.command()
def stats(
    config: Path = typer.Argument(
        ..., exists=True, readable=True, help="Ruta a config.yaml del proyecto"
    ),
) -> None:
    """Ejecuta el motor estadistico sobre los reportes existentes de un proyecto."""
    orchestrator = PipelineOrchestrator.from_yaml(config)

    engine = StatsEngine(
        project_paths=orchestrator.paths,
        stats_config=orchestrator.config.stats,
    )
    result = engine.run()

    console.print(f"\n[bold]Analisis estadistico:[/bold] {orchestrator.config.name}")
    console.print(f"Estado: {result.status}")
    console.print(f"Modulos ejecutados: {result.details.get('modules_ran', 0)}")
    if result.errors:
        console.print(f"[red]Errores:[/red] {len(result.errors)}")
        for err in result.errors:
            console.print(f"  - {err}")


if __name__ == "__main__":
    app()
