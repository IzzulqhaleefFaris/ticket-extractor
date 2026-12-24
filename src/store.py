import hashlib
import json
import sqlite3
from pathlib import Path
from schema import TicketExtraction

# SQL to create the tickets table once (if it does not already exist).
# `ticket_id` is the PRIMARY KEY so each ticket has at most one row.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    raw_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    summary TEXT NOT NULL,
    needs_human_review INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""

# Builds a SHA-256 fingerprint from the model name + raw ticket text.
# Useful for detecting whether a ticket or model changed between runs.
def compute_content_hash(raw_text: str, model: str) -> str:
    payload = f"{model}::{raw_text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()

# Handles all SQLite database operations for storing extracted tickets.
class TicketStore:
    def __init__(self, db_path: Path = Path("data/tickets.db")) -> None:
        self.db_path = db_path
        # Make sure the parent folder (data/) exists before opening the DB file.
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(SCHEMA_SQL)
        self.conn.commit()

    # "Upsert" = Insert a new ticket, OR update the existing row if ticket_id already exists.
    def upsert_ticket(
        self,
        ticket_id: str,
        raw_text: str,
        model: str,
        extraction: TicketExtraction,
        attempts: int,
    ) -> None:
        content_hash = compute_content_hash(raw_text, model)
        # Parameterized query (?) prevents SQL injection and safely handles quotes in ticket text.
        # ON CONFLICT(ticket_id) overwrites the old row instead of failing or creating duplicates.
        self.conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, raw_text, content_hash, model,
                category, severity, summary, needs_human_review, attempts
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(ticket_id) DO UPDATE SET
                raw_text = excluded.raw_text,
                content_hash = excluded.content_hash,
                model = excluded.model,
                category = excluded.category,
                severity = excluded.severity,
                summary = excluded.summary,
                needs_human_review = excluded.needs_human_review,
                attempts = excluded.attempts,
                updated_at = CURRENT_TIMESTAMP
            """,
            (
                ticket_id,
                raw_text,
                content_hash,
                model,
                extraction.category,
                extraction.severity,
                extraction.summary,
                # SQLite does not have a native boolean type, so store True/False as 1/0.
                int(extraction.needs_human_review),
                attempts,
            ),
        )
        # Commit saves the change to disk.
        self.conn.commit()

    # Returns the total number of tickets currently stored in the database.
    def count_tickets(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM tickets").fetchone()
        return int(row[0]) if row else 0

    # Closes the SQLite connection cleanly when done.
    def close(self) -> None:
        self.conn.close()
