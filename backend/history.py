import json
import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from prompt_schema import ChatResponse, ConcernType, HistoryTurn, LanguageType, SessionSummary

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
                turn_id TEXT NOT NULL UNIQUE,
                session_id TEXT NOT NULL,
                question TEXT NOT NULL,
                concern TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'en',
                response_json TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(chat_history)").fetchall()
        }
        if "turn_id" not in columns:
            conn.execute("ALTER TABLE chat_history ADD COLUMN turn_id TEXT")
        if "language" not in columns:
            conn.execute("ALTER TABLE chat_history ADD COLUMN language TEXT NOT NULL DEFAULT 'en'")
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_chat_history_turn_id ON chat_history (turn_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history (session_id, id)"
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turn_translations (
                turn_id TEXT NOT NULL,
                language TEXT NOT NULL,
                question TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (turn_id, language)
            )
            """
        )
        conn.commit()


def save_turn(
    session_id: str,
    question: str,
    concern: ConcernType,
    response: ChatResponse,
    db_path: str | None = None,
) -> ChatResponse:
    """Persist a chat turn once using parameterized SQLite queries and return updated response."""
    path = db_path or get_db_path()
    turn_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()
    reply_lang: LanguageType = response.language or "en"
    stored_response = response.model_copy(
        update={"session_id": session_id, "turn_id": turn_id, "language": reply_lang}
    )
    response_json = stored_response.model_dump_json()

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO chat_history (turn_id, session_id, question, concern, language, response_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (turn_id, session_id, question, concern, reply_lang, response_json, timestamp),
        )
        conn.commit()

    return stored_response


def get_history(session_id: str, db_path: str | None = None) -> list[HistoryTurn]:
    """Return all turns for a session, oldest first."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            """
            SELECT turn_id, session_id, question, concern, language, response_json, timestamp
            FROM chat_history
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()

    turns: list[HistoryTurn] = []
    for row in rows:
        turn_id = row[0] or str(uuid.uuid4())
        lang: LanguageType = row[4] if row[4] in {"en", "te", "hi"} else "en"
        parsed_response = ChatResponse.model_validate(json.loads(row[5])).model_copy(
            update={"session_id": row[1], "turn_id": turn_id, "language": lang}
        )
        turns.append(
            HistoryTurn(
                turn_id=turn_id,
                session_id=row[1],
                question=row[2],
                concern=row[3],
                language=lang,
                response=parsed_response,
                timestamp=row[6],
            )
        )
    return turns


def get_cached_translation(
    turn: HistoryTurn,
    language: LanguageType,
    db_path: str | None = None,
) -> HistoryTurn | None:
    """Return a cached translated turn if present, else None."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        row = conn.execute(
            """
            SELECT question, response_json
            FROM turn_translations
            WHERE turn_id = ? AND language = ?
            """,
            (turn.turn_id, language),
        ).fetchone()

    if not row:
        return None

    parsed_response = ChatResponse.model_validate(json.loads(row[1])).model_copy(
        update={
            "session_id": turn.session_id,
            "turn_id": turn.turn_id,
            "language": language,
        }
    )
    return turn.model_copy(
        update={
            "question": row[0],
            "language": language,
            "response": parsed_response,
            "translation_failed": False,
        }
    )


def save_cached_translation(
    turn_id: str,
    language: LanguageType,
    question: str,
    response: ChatResponse,
    db_path: str | None = None,
) -> None:
    """Cache a translated turn in SQLite without modifying chat_history."""
    path = db_path or get_db_path()
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_translations
                (turn_id, language, question, response_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (turn_id, language, question, response.model_dump_json(), created_at),
        )
        conn.commit()


def clear_history(session_id: str, db_path: str | None = None) -> int:
    """Delete all stored turns (and cached translations) for a session."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            DELETE FROM turn_translations
            WHERE turn_id IN (SELECT turn_id FROM chat_history WHERE session_id = ?)
            """,
            (session_id,),
        )
        cursor = conn.execute(
            "DELETE FROM chat_history WHERE session_id = ?",
            (session_id,),
        )
        conn.commit()
        return cursor.rowcount


def get_sessions(db_path: str | None = None) -> list[SessionSummary]:
    """Return all sessions with first question as title, turn count, and last updated, newest first."""
    path = db_path or get_db_path()
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            """
            SELECT
                s.session_id,
                first_turn.question AS title,
                s.turn_count,
                s.last_updated
            FROM (
                SELECT
                    session_id,
                    MIN(id) AS first_id,
                    COUNT(*) AS turn_count,
                    MAX(timestamp) AS last_updated,
                    MAX(id) AS last_id
                FROM chat_history
                GROUP BY session_id
            ) s
            JOIN chat_history first_turn ON first_turn.id = s.first_id
            ORDER BY s.last_updated DESC, s.last_id DESC
            """
        ).fetchall()

    return [
        SessionSummary(
            session_id=row[0],
            title=row[1].strip(),
            turn_count=row[2],
            last_updated=row[3],
        )
        for row in rows
    ]
