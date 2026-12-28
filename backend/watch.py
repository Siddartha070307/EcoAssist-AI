import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

POLL_SECONDS = 2.0
DEFAULT_DB_PATH = Path(__file__).parent / "ecoassist.db"


def _get_db_path() -> Path:
    raw = os.getenv("DB_PATH", str(DEFAULT_DB_PATH)).strip()
    return Path(raw) if raw else DEFAULT_DB_PATH


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)


def _clear_status_line(last_len: int) -> None:
    if last_len:
        print("\r" + (" " * last_len) + "\r", end="", flush=True)


def _print_status(text: str, last_len: int) -> int:
    padding = " " * max(0, last_len - len(text))
    print(f"\r{text}{padding}", end="", flush=True)
    return len(text)


def _format_turn(row: tuple) -> str:
    _, turn_id, session_id, question, concern, response_json, timestamp = row
    payload = json.loads(response_json)
    clean_q = " ".join(str(question).split())
    short_q = clean_q if len(clean_q) <= 60 else f"{clean_q[:57]}..."
    short_turn = str(turn_id or "")[:8]
    short_session = str(session_id)[:8]
    resp_type = payload.get("type", "?")
    source = payload.get("source", "?")
    sdgs = payload.get("sdgs", [])
    return (
        f"[{timestamp}] session={short_session} turn={short_turn} "
        f"concern={concern} type={resp_type} source={source} sdgs={sdgs} q={short_q!r}"
    )


def watch_loop() -> None:
    db_path = _get_db_path()
    last_id = 0
    last_total = 0
    status_len = 0

    print(f"Watching SQLite DB (read-only): {db_path} (Ctrl+C to stop)")

    while True:
        checked_at = datetime.now().strftime("%H:%M:%S")
        if not db_path.exists():
            if last_total > 0:
                _clear_status_line(status_len)
                status_len = 0
                print(f"[{checked_at}] Database removed; waiting for {db_path.name}...")
                last_id = 0
                last_total = 0
            status_len = _print_status(
                f"[{checked_at}] Waiting for database | total_turns=0",
                status_len,
            )
            time.sleep(POLL_SECONDS)
            continue

        try:
            with _connect_readonly(db_path) as conn:
                total, max_id = conn.execute(
                    "SELECT COUNT(*), COALESCE(MAX(id), 0) FROM chat_history"
                ).fetchone()

                if total < last_total or max_id < last_id:
                    _clear_status_line(status_len)
                    status_len = 0
                    print(f"[{checked_at}] History cleared or reset.")
                    last_id = 0

                rows = conn.execute(
                    """
                    SELECT id, turn_id, session_id, question, concern, response_json, timestamp
                    FROM chat_history
                    WHERE id > ?
                    ORDER BY id ASC
                    """,
                    (last_id,),
                ).fetchall()
        except sqlite3.OperationalError:
            status_len = _print_status(
                f"[{checked_at}] Database initializing | total_turns=0",
                status_len,
            )
            time.sleep(POLL_SECONDS)
            continue

        if rows:
            _clear_status_line(status_len)
            status_len = 0
            for row in rows:
                print(_format_turn(row))
                last_id = row[0]

        last_total = total
        status_len = _print_status(
            f"[{checked_at}] Last check | total_turns={total}",
            status_len,
        )
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    try:
        watch_loop()
    except KeyboardInterrupt:
        print("\nStopped watching.")
