"""
src/database.py — SQLite database operations using parameterised queries
"""
import sqlite3
import uuid
import logging
from datetime import datetime
from config import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    reference_id      TEXT    NOT NULL,
    timestamp         TEXT    NOT NULL,
    model_name        TEXT    NOT NULL,
    predicted_class   INTEGER NOT NULL,
    is_fraud          INTEGER NOT NULL,
    fraud_probability REAL,
    amount            REAL,
    source            TEXT    DEFAULT 'manual_form'
);
"""


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create the database and tables on first run."""
    with get_connection() as conn:
        conn.execute(CREATE_TABLE_SQL)
        conn.commit()
    logger.info("Database initialised at %s", config.DATABASE_PATH)


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def save_prediction(result: dict, source: str = "manual_form"):
    """
    Insert one prediction record using parameterised SQL.
    No sensitive card data is stored.
    """
    sql = """
    INSERT INTO prediction_history
        (reference_id, timestamp, model_name, predicted_class, is_fraud,
         fraud_probability, amount, source)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    params = (
        result.get("reference_id"),
        result.get("timestamp", datetime.utcnow().isoformat()),
        result.get("model_name"),
        result.get("predicted_class"),
        int(result.get("is_fraud", 0)),
        result.get("fraud_probability"),
        result.get("amount"),
        source,
    )
    with get_connection() as conn:
        conn.execute(sql, params)
        conn.commit()
    logger.info("Saved prediction %s to DB (source=%s)", result.get("reference_id"), source)


def save_batch_predictions(results_df, model_name: str):
    """Insert batch prediction rows using executemany for efficiency."""
    sql = """
    INSERT INTO prediction_history
        (reference_id, timestamp, model_name, predicted_class, is_fraud,
         fraud_probability, amount, source)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """
    ts   = datetime.utcnow().isoformat()
    rows = []
    for _, row in results_df.iterrows():
        ref        = str(uuid.uuid4())[:8].upper()
        pred_class = int(row["Predicted_Class"])
        fraud_prob = float(row["Fraud_Probability"]) if "Fraud_Probability" in row.index else None
        amount     = float(row["Amount"]) if "Amount" in row.index else None
        rows.append((ref, ts, model_name, pred_class, int(pred_class == 1), fraud_prob, amount, "batch_csv"))
    with get_connection() as conn:
        conn.executemany(sql, rows)
        conn.commit()
    logger.info("Saved %d batch predictions to DB", len(rows))


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def get_history(page: int = 1, per_page: int = 20,
                filter_class: str = "all", search: str = "") -> dict:
    """Return paginated prediction history with optional filters."""
    offset     = (page - 1) * per_page
    conditions = []
    params: list = []

    if filter_class == "fraud":
        conditions.append("is_fraud = 1")
    elif filter_class == "legit":
        conditions.append("is_fraud = 0")

    if search:
        conditions.append("(reference_id LIKE ? OR model_name LIKE ?)")
        params += [f"%{search}%", f"%{search}%"]

    where     = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    count_sql = f"SELECT COUNT(*) FROM prediction_history {where}"
    data_sql  = f"""
        SELECT * FROM prediction_history {where}
        ORDER BY id DESC LIMIT ? OFFSET ?
    """

    with get_connection() as conn:
        total = conn.execute(count_sql, params).fetchone()[0]
        rows  = conn.execute(data_sql, params + [per_page, offset]).fetchall()

    return {
        "records":     [dict(r) for r in rows],
        "total":       total,
        "page":        page,
        "per_page":    per_page,
        "total_pages": max(1, (total + per_page - 1) // per_page),
    }


def get_history_stats() -> dict:
    """Return aggregate prediction statistics for the dashboard."""
    sql = """
        SELECT
            COUNT(*)                    AS total,
            SUM(is_fraud)               AS fraud_count,
            COUNT(*) - SUM(is_fraud)    AS legit_count,
            ROUND(AVG(is_fraud)*100, 2) AS fraud_pct
        FROM prediction_history
    """
    with get_connection() as conn:
        row = conn.execute(sql).fetchone()
    return dict(row) if row else {"total": 0, "fraud_count": 0, "legit_count": 0, "fraud_pct": 0}
