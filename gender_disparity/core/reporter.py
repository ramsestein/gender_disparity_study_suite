"""
Paso 6: Generacion del reporte final consolidado (CSV + Excel).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from .base import BaseStep, StepResult


class ReportGenerator(BaseStep):
    """Consolida transcripcion + genero + overlaps + interrupciones en reporte final."""

    def __init__(self, project_paths: dict[str, Path]) -> None:
        super().__init__(project_paths, step_name="report")
        self.transcription_dir = project_paths["transcription"]
        self.gender_dir = project_paths["gender_classification"]
        self.output_csv_dir = project_paths["reports"] / "csv"
        self.output_excel_dir = project_paths["reports"] / "excel"
        self.output_csv_dir.mkdir(parents=True, exist_ok=True)
        self.output_excel_dir.mkdir(parents=True, exist_ok=True)

    def _detect_overlaps(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["overlap"] = False
        df["overlap_duration"] = 0.0
        for i in range(len(df) - 1):
            if df.iloc[i]["end"] > df.iloc[i + 1]["start"]:
                duration = df.iloc[i]["end"] - df.iloc[i + 1]["start"]
                df.at[i, "overlap"] = True
                df.at[i, "overlap_duration"] = round(duration, 2)
        return df

    def _detect_interruptions(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["interrupts_previous"] = False
        df["interrupted_by_next"] = False
        for i in range(len(df)):
            if i > 0:
                prev_speaker = df.iloc[i - 1]["speaker"]
                curr_speaker = df.iloc[i]["speaker"]
                prev_end = df.iloc[i - 1]["end"]
                curr_start = df.iloc[i]["start"]
                if curr_start < prev_end and prev_speaker != curr_speaker:
                    df.at[i, "interrupts_previous"] = True
                    df.at[i - 1, "interrupted_by_next"] = True
        return df

    def _generate_report(self, audio_name: str) -> dict:
        trans_path = self.transcription_dir / f"{audio_name}.csv"
        gender_path = self.gender_dir / f"{audio_name}.json"
        output_csv = self.output_csv_dir / f"{audio_name}_report.csv"

        if output_csv.exists():
            df = pd.read_csv(output_csv)
            return {"audio": audio_name, "status": "skipped", "n_interventions": len(df)}

        try:
            if not trans_path.exists():
                raise FileNotFoundError(f"No existe transcripcion: {trans_path}")

            df = pd.read_csv(trans_path)
            self.log(f"{audio_name}: {len(df)} segmentos")

            # Cargar genero
            gender_map: dict[str, str] = {}
            confidence_map: dict[str, float] = {}
            if gender_path.exists():
                with open(gender_path, encoding="utf-8") as f:
                    gender_data = json.load(f)
                gender_map = {spk: data["final_gender"] for spk, data in gender_data.items()}
                confidence_map = {
                    spk: data.get("confidence", 0.0) for spk, data in gender_data.items()
                }

            # Construir reporte
            report = pd.DataFrame()
            report["intervention_id"] = range(1, len(df) + 1)
            report["start_time"] = df["start"]
            report["end_time"] = df["end"]
            report["duration"] = (df["end"] - df["start"]).round(2)
            report["speaker"] = df["speaker"]

            if "gender" in df.columns:
                report["gender"] = df["gender"]
            elif gender_map:
                report["gender"] = df["speaker"].map(gender_map)
            else:
                report["gender"] = "unknown"

            report["gender_confidence"] = (
                df["speaker"].map(confidence_map).round(3) if confidence_map else 0.0
            )
            report["text"] = df["text"]

            # Overlaps e interrupciones
            df_overlap = self._detect_overlaps(df)
            report["has_overlap"] = df_overlap["overlap"]
            report["overlap_duration"] = df_overlap["overlap_duration"]

            df_int = self._detect_interruptions(df)
            report["interrupts_previous"] = df_int["interrupts_previous"]
            report["interrupted_by_next"] = df_int["interrupted_by_next"]

            # Turnos
            report["turn_number"] = 0
            current_speaker = None
            turn_count = 0
            for i, row in df.iterrows():
                if row["speaker"] != current_speaker:
                    turn_count += 1
                    current_speaker = row["speaker"]
                report.at[i, "turn_number"] = turn_count

            # Guardar
            report.to_csv(output_csv, index=False)
            output_excel = self.output_excel_dir / f"{audio_name}_report.xlsx"
            report.to_excel(output_excel, index=False, sheet_name="Report")

            n_overlaps = int(report["has_overlap"].sum())
            n_interruptions = int(report["interrupts_previous"].sum())
            gender_counts = report["gender"].value_counts().to_dict()
            gender_duration = report.groupby("gender")["duration"].sum().to_dict()

            self.log(
                f"Reporte {audio_name}: {len(report)} intervenciones, "
                f"{n_overlaps} overlaps, {n_interruptions} interrupciones"
            )
            return {
                "audio": audio_name,
                "status": "success",
                "n_interventions": len(report),
                "n_turns": int(report["turn_number"].max()),
                "n_overlaps": n_overlaps,
                "n_interruptions": n_interruptions,
                "gender_distribution": gender_counts,
                "gender_duration": {k: round(v, 2) for k, v in gender_duration.items()},
            }
        except Exception as e:
            self.log(f"Error generando reporte {audio_name}: {e}")
            return {"audio": audio_name, "status": "error", "error": str(e)}

    def run(self) -> StepResult:
        self._begin()
        result = StepResult(step_name=self.step_name, status="success")

        audio_names = sorted(f.stem for f in self.transcription_dir.glob("*.csv"))
        if not audio_names:
            result.status = "error"
            result.errors.append("No se encontraron transcripciones")
            return self._end(result)

        self.log(f"Audios a reportar: {len(audio_names)}")
        start_time = datetime.now()

        for i, audio_name in enumerate(audio_names, 1):
            self.log(f"[{i}/{len(audio_names)}] {audio_name}")
            item = self._generate_report(audio_name)
            if item["status"] == "success":
                result.processed += 1
                result.output_files.append(self.output_csv_dir / f"{item['audio']}_report.csv")
            elif item["status"] == "skipped":
                result.skipped += 1
            else:
                result.failed += 1
                result.errors.append(f"{item['audio']}: {item.get('error', 'unknown')}")

        result.details["total_audios"] = len(audio_names)
        result.details["avg_time_seconds"] = round(
            (datetime.now() - start_time).total_seconds() / max(len(audio_names), 1), 2
        )
        return self._end(result)
