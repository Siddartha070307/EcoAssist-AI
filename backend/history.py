import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from prompt_schema import ChatResponse, ConcernType, HistoryTurn

DEFAULT_DB_PATH = Path(__file__).parent / "ecoassist.db"


def get_db_path() -> str:
    return os.getenv("DB_PATH", str(DEFAULT_DB_PATH)).strip() or str(DEFAULT_DB_PATH)


def init_db(db_path: str | None = None) -> None:
    """Create the chat_history table if it does not exist."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                concern TEXT NOT NULL,
                response_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history (session_id, id)"
        )
        conn.commit()


def save_turn(
    session_id: str,
    question: str,
    concern: ConcernType,
    response: ChatResponse,
    db_path: str | None = None,
) -> HistoryTurn:
    """Persist a chat turn using parameterized SQLite queries."""
    path = db_path or get_db_path()
    timestamp = datetime.now(timezone.utc).isoformat()
    response_json = response.model_dump_json()

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO chat_history (session_id, question, concern, response_json, timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            (session_id, question, concern, response_json, timestamp),
        )
        conn.commit()

    return HistoryTurn(
        session_id=session_id,
        question=question,
        concern=concern,
        response=response,
        timestamp=timestamp,
    )


def get_history(session_id: str, db_path: str | None = None) -> list[HistoryTurn]:
    """Return all turns for a session, oldest first."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            """
            SELECT session_id, question, concern, response_json, timestamp
            FROM chat_history
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    return [
        HistoryTurn(
            session_id=row[0],
            question=row[1],
            concern=row[2],
            response=ChatResponse.model_validate(json.loads(row[3])),
            timestamp=row[4],
        )
        for row in rows
    ]


def clear_history(session_id: str, db_path: str | None = None) -> int:
    """Delete all stored turns for a session and return deleted row count."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        cursor = conn.execute(
            "DELETE FROM chat_history WHERE session_id = ?",
            (session_id,),
        )
        conn.commit()
        return cursor.rowcount
