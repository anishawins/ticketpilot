"""
db.py — store tickets and model predictions in SQLite, then query them with SQL.

Why SQLite and not PostgreSQL?  SQLite is a database in a single file that
ships with Python: zero setup, so anyone can clone and run the project.
The SQL itself is standard and would run on PostgreSQL almost unchanged.
"""
import sqlite3

import pandas as pd

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id   INTEGER PRIMARY KEY,
    text        TEXT NOT NULL,
    clean_text  TEXT NOT NULL,
    intent      TEXT NOT NULL,
    category    TEXT NOT NULL,
    flags       TEXT,
    response    TEXT,
    n_words     INTEGER,
    split       TEXT CHECK (split IN ('train', 'val', 'test'))
);
CREATE TABLE IF NOT EXISTS predictions (
    ticket_id   INTEGER REFERENCES tickets(ticket_id),
    model       TEXT NOT NULL,
    predicted   TEXT NOT NULL,
    confidence  REAL,
    PRIMARY KEY (ticket_id, model)
);
CREATE INDEX IF NOT EXISTS idx_tickets_split  ON tickets(split);
CREATE INDEX IF NOT EXISTS idx_tickets_intent ON tickets(intent);
"""


def connect(path=config.DB_PATH) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    return conn


def save_tickets(conn, df: pd.DataFrame) -> None:
    conn.execute("DELETE FROM predictions")
    conn.execute("DELETE FROM tickets")
    rows = df.reset_index().rename(columns={"index": "ticket_id"})
    cols = ["ticket_id", "text", "clean_text", "intent", "category", "flags", "response", "n_words", "split"]
    # executemany + "?" placeholders = parameterised SQL (safe from SQL injection)
    conn.executemany(f"INSERT INTO tickets ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                     rows[cols].itertuples(index=False, name=None))
    conn.commit()


def save_predictions(conn, ticket_ids, model: str, predicted, confidence) -> None:
    conn.executemany(
        "INSERT OR REPLACE INTO predictions VALUES (?, ?, ?, ?)",
        [(int(t), model, str(p), float(c)) for t, p, c in zip(ticket_ids, predicted, confidence)])
    conn.commit()


def query(conn, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


def run_sql_file(conn, path) -> dict[str, pd.DataFrame]:
    """Run every named query in sql/analytics.sql. Queries are separated by
    lines like  '-- name: tickets_per_category'."""
    results, name, buf = {}, None, []
    for line in open(path):
        if line.startswith("-- name:"):
            if name and "".join(buf).strip():
                results[name] = query(conn, "".join(buf))
            name, buf = line.split(":", 1)[1].strip(), []
        else:
            buf.append(line)
    if name and "".join(buf).strip():
        results[name] = query(conn, "".join(buf))
    return results
