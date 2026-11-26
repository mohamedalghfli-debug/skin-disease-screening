"""SQLite screening log. Stores classification metadata only: never image bytes, base64,
thumbnails, filenames or filesystem paths. Timestamps are ISO-8601 UTC strings.
All SQL is parameterized; filter column names come from a fixed allow-list.

Optional AI features extend the schema additively (ALTER TABLE ... ADD COLUMN and one new
table); existing rows and columns are never changed. Only outcomes and timings are stored:
no images, prompts, model reasons or chat messages."""
import json
import logging
import sqlite3
from contextlib import closing
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS screening_logs (
 id INTEGER PRIMARY KEY, request_id TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('success','error')), deployment_mode TEXT,
 model_architecture TEXT, input_width INTEGER, input_height INTEGER, input_format TEXT,
 file_size_bytes INTEGER, image_sha256 TEXT, stage1_class TEXT, stage1_confidence REAL,
 stage2_class TEXT, stage2_confidence REAL, final_class TEXT, final_confidence REAL,
 latency_ms REAL, probabilities_json TEXT, error_code TEXT, error_message TEXT,
 result_json TEXT
);
CREATE INDEX IF NOT EXISTS screening_created ON screening_logs(created_at DESC);
"""

# Additive migration for the optional AI features (nullable; old rows simply read as NULL).
AI_COLUMNS = {
    "ai_check_consent": "INTEGER",   # 1 = the external image suitability check applied (automatic when configured)
    "ai_check_status": "TEXT",       # accepted / irrelevant / poor_quality / uncertain /
                                     # no_clear_screening_target / unavailable / user_override
    "ai_check_ms": "REAL",
    "ai_check_error": "TEXT",        # sanitized failure category only
    "explanation_json": "TEXT",      # AI educational explanation, generated on request
    "explanation_created_at": "TEXT",
}
AI_EVENTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS ai_usage_events (
 id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, feature TEXT NOT NULL, outcome TEXT NOT NULL,
 duration_ms REAL, request_id TEXT
);
"""
logger = logging.getLogger(__name__)

class LogService:
    def __init__(self, path):
        self.path = Path(path)

    def connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as con, con:
            con.executescript(SCHEMA)
            con.executescript(AI_EVENTS_SCHEMA)
            existing = {row["name"] for row in con.execute("PRAGMA table_info(screening_logs)")}
            for column, kind in AI_COLUMNS.items():
                if column not in existing:
                    con.execute(f"ALTER TABLE screening_logs ADD COLUMN {column} {kind}")

    def health(self):
        try:
            with closing(self.connect()) as con:
                con.execute("SELECT request_id FROM screening_logs LIMIT 1").fetchall()
            return "ok"
        except sqlite3.Error:
            return "unavailable"

    def save(self, record, result=None):
        fields = ("request_id", "created_at", "status", "deployment_mode", "model_architecture",
                  "input_width", "input_height", "input_format", "file_size_bytes", "image_sha256",
                  "stage1_class", "stage1_confidence", "stage2_class", "stage2_confidence",
                  "final_class", "final_confidence", "latency_ms", "probabilities_json",
                  "error_code", "error_message", "result_json",
                  "ai_check_consent", "ai_check_status", "ai_check_ms", "ai_check_error")
        row = dict(record)
        if result:
            row.update(deployment_mode=result["deployment_mode"], model_architecture=result["architecture"],
                       final_class=result["final"]["internal_class"], final_confidence=result["final"]["confidence"],
                       latency_ms=result["latency_ms"], probabilities_json=json.dumps(result["class_probabilities"]),
                       result_json=json.dumps(result))
            for stage in ("stage1", "stage2"):
                if stage in result:
                    row[stage + "_class"] = result[stage]["internal_class"]
                    row[stage + "_confidence"] = result[stage]["confidence"]
        with closing(self.connect()) as con, con:
            con.execute("INSERT INTO screening_logs (" + ",".join(fields) + ") VALUES (" + ",".join("?" for _ in fields) + ")",
                        [row.get(f) for f in fields])

    @staticmethod
    def decode(row):
        if row is None:
            return None
        record = dict(row)
        record["result"] = json.loads(record.pop("result_json") or "null")
        record["explanation"] = json.loads(record.pop("explanation_json", None) or "null")
        return record

    def get(self, request_id):
        with closing(self.connect()) as con:
            return self.decode(con.execute("SELECT * FROM screening_logs WHERE request_id = ?", (request_id,)).fetchone())

    def list(self, page=1, status="", final_class="", date="", deployment_mode="", page_size=20):
        clauses, values = [], []
        for column, value in (("status", status), ("final_class", final_class),
                              ("substr(created_at,1,10)", date), ("deployment_mode", deployment_mode)):
            if value:
                clauses.append(column + " = ?")
                values.append(value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with closing(self.connect()) as con:
            count = con.execute("SELECT COUNT(*) FROM screening_logs" + where, values).fetchone()[0]
            rows = con.execute("SELECT * FROM screening_logs" + where + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                               [*values, page_size, (page - 1) * page_size]).fetchall()
        return [self.decode(row) for row in rows], count

    # ------------------------------------------------------------------ optional AI features
    def save_explanation(self, request_id, explanation_json, created_at):
        with closing(self.connect()) as con, con:
            con.execute("UPDATE screening_logs SET explanation_json = ?, explanation_created_at = ? "
                        "WHERE request_id = ? AND (status = 'success' OR ai_check_status = 'no_clear_screening_target')",
                        (explanation_json, created_at, request_id))

    def log_ai_event(self, feature, outcome, duration_ms=None, request_id=None):
        """Usage metadata only (no content). Never fails the caller."""
        from datetime import datetime, timezone
        try:
            with closing(self.connect()) as con, con:
                con.execute("INSERT INTO ai_usage_events (created_at, feature, outcome, duration_ms, request_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (datetime.now(timezone.utc).isoformat(timespec="seconds"), feature, outcome,
                             None if duration_ms is None else round(duration_ms, 2), request_id))
        except sqlite3.Error:
            logger.warning("AI usage event could not be recorded")
