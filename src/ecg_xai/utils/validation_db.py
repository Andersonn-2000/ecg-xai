import sqlite3
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from typing import Iterable, Optional, Sequence
from ecg_xai.utils.dataset_config import leads

SQLITE_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS exam_validations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exam_id INTEGER NOT NULL,
    dataset_split TEXT NOT NULL DEFAULT 'test',
    model_name TEXT NOT NULL,
    checkpoint_ref TEXT NOT NULL DEFAULT '',
    xai_method TEXT NOT NULL,
    predicted_class INTEGER NOT NULL,
    predicted_prob REAL NOT NULL,
    threshold REAL NOT NULL DEFAULT 0.5,
    reviewer_id TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    reviewed_at TEXT NOT NULL,
    UNIQUE (exam_id, dataset_split, model_name, xai_method, reviewer_id)
);

CREATE TABLE IF NOT EXISTS lead_validations (
    validation_id INTEGER NOT NULL REFERENCES exam_validations(id) ON DELETE CASCADE,
    lead_name TEXT NOT NULL,
    model_highlighted INTEGER NOT NULL DEFAULT 0 CHECK (model_highlighted IN (0, 1)),
    matches_clinical_reality INTEGER NOT NULL CHECK (matches_clinical_reality IN (0, 1)),
    artifact_type TEXT NOT NULL DEFAULT 'none',
    PRIMARY KEY (validation_id, lead_name)
) WITHOUT ROWID;

CREATE INDEX IF NOT EXISTS idx_exam_validations_reviewer
    ON exam_validations (reviewer_id, model_name);
"""


class ValidationStore:
    def __init__(self, db_path: Path | str = Path("validations/ecg_xai_validations.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SQLITE_SCHEMA)

    def save_validation(self, *, exam_id: int, model_name: str, xai_method: str,
        predicted_class: int, predicted_prob: float, reviewer_id: str,
        lead_rows: Iterable[dict], dataset_split: str = "test", checkpoint_ref: str = "",
        threshold: float = 0.5, notes: str = ""
    ) -> int:
        
        reviewed_at = datetime.now(timezone.utc).isoformat()
        reviewer_clean = reviewer_id.strip()
        notes_clean = notes.strip()
        lead_list = list(lead_rows)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exam_validations (
                    exam_id, dataset_split, model_name, checkpoint_ref, xai_method,
                    predicted_class, predicted_prob, threshold, reviewer_id, notes, reviewed_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (exam_id, dataset_split, model_name, xai_method, reviewer_id)
                DO UPDATE SET
                    checkpoint_ref = excluded.checkpoint_ref,
                    predicted_class = excluded.predicted_class,
                    predicted_prob = excluded.predicted_prob,
                    threshold = excluded.threshold,
                    notes = excluded.notes,
                    reviewed_at = excluded.reviewed_at
                """,
                (int(exam_id), dataset_split, model_name, checkpoint_ref, xai_method,
                int(predicted_class), float(predicted_prob), float(threshold),
                reviewer_clean, notes_clean, reviewed_at)
            )

            row = conn.execute(
                """
                SELECT id FROM exam_validations
                WHERE exam_id = ? AND dataset_split = ? AND model_name = ? AND xai_method = ? AND reviewer_id = ?
                """,
                (int(exam_id), dataset_split, model_name, xai_method, reviewer_clean)
            ).fetchone()

            assert row is not None
            validation_id = int(row["id"])

            conn.execute("DELETE FROM lead_validations WHERE validation_id = ?", (validation_id,))
            payload = [
                (
                    validation_id,
                    str(item["lead_name"]),
                    1 if item.get("model_highlighted") else 0,
                    1 if item.get("matches_clinical_reality") else 0,
                    str(item.get("artifact_type", "none")),
                )

                for item in lead_list
            ]

            conn.executemany(
                """
                INSERT INTO lead_validations (
                    validation_id, lead_name, model_highlighted, matches_clinical_reality, artifact_type
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                payload,
            )

            return validation_id

    def get_validation(self, *, exam_id: int, dataset_split: str, model_name: str,
        xai_method: str, reviewer_id: str) -> Optional[dict]:

        reviewer_clean = reviewer_id.strip()
        with self._connect() as conn:
            header = conn.execute(
                """
                SELECT * FROM exam_validations
                WHERE exam_id = ? AND dataset_split = ? AND model_name = ?
                  AND xai_method = ? AND reviewer_id = ?
                """,
                (int(exam_id), dataset_split, model_name, xai_method, reviewer_clean),
            ).fetchone()
            if header is None:
                return None

            lead_rows = conn.execute(
                """
                SELECT lead_name, model_highlighted, matches_clinical_reality, artifact_type
                FROM lead_validations
                WHERE validation_id = ?
                """,
                (int(header["id"]),),
            ).fetchall()

        result = dict(header)
        result["leads"] = {r["lead_name"]: dict(r) for r in lead_rows}
        return result

    def export_parquet(self, output_dir: Path | str = Path("validations/exports")) -> tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        leads_query = """

            SELECT lv.*, ev.exam_id, ev.dataset_split, ev.model_name,
                   ev.xai_method, ev.reviewer_id, ev.predicted_class
            FROM lead_validations lv
            JOIN exam_validations ev ON ev.id = lv.validation_id

        """
        with self._connect() as conn:
            exams_df = pd.read_sql_query("SELECT * FROM exam_validations", conn)
            leads_df = pd.read_sql_query(leads_query, conn)

        exams_path = out / "exam_validations.parquet"
        leads_path = out / "lead_validations.parquet"
        exams_df.to_parquet(exams_path, index=False)
        leads_df.to_parquet(leads_path, index=False)
        return exams_path, leads_path

    def summary_counts(self, reviewer_id: Optional[str] = None) -> dict:
        reviewer_clean = reviewer_id.strip() if reviewer_id else None
        with self._connect() as conn:
            if reviewer_clean:

                exams_row = conn.execute(
                    "SELECT COUNT(*) AS total FROM exam_validations WHERE reviewer_id = ?",
                    (reviewer_clean,),
                ).fetchone()
                leads_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS leads_checked,
                        SUM(CASE WHEN lv.matches_clinical_reality = 1 THEN 1 ELSE 0 END) AS leads_matched
                    FROM lead_validations lv
                    JOIN exam_validations ev ON ev.id = lv.validation_id
                    WHERE ev.reviewer_id = ?
                    """,
                    (reviewer_clean,),
                ).fetchone()

            else:
                exams_row = conn.execute("SELECT COUNT(*) AS total FROM exam_validations").fetchone()
                leads_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS leads_checked,
                        SUM(CASE WHEN matches_clinical_reality = 1 THEN 1 ELSE 0 END) AS leads_matched
                    FROM lead_validations
                    """
                ).fetchone()

        return {

            "total": int((exams_row["total"] if exams_row else 0) or 0),
            "leads_checked": int((leads_row["leads_checked"] if leads_row else 0) or 0),
            "leads_matched": int((leads_row["leads_matched"] if leads_row else 0) or 0),
        }


def default_lead_rows(highlighted_leads: Sequence[str] = (), canonical_leads: Sequence[str] = leads) -> list[dict]:
    highlighted_set = set(highlighted_leads)

    return [
        {
            "lead_name": lead,
            "model_highlighted": lead in highlighted_set,
            "matches_clinical_reality": False,
            "artifact_type": "none",
        }
        
        for lead in canonical_leads
    ]