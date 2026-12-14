"""Local batch case storage, scoped to an explicit batch ID."""
import json
import sqlite3
from contextlib import closing


class BatchMemory:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS cases (
                batch TEXT, image TEXT, payload TEXT NOT NULL,
                PRIMARY KEY (batch, image))""")

    def save(self, batch, case):
        payload = json.dumps(case, sort_keys=True, allow_nan=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO cases VALUES (?, ?, ?)",
                       (batch, case["image"], payload))
            saved = db.execute("SELECT payload FROM cases WHERE batch=? AND image=?",
                               (batch, case["image"])).fetchone()[0]
            if saved != payload:
                raise ValueError("case already exists with different data; use a new batch ID")

    def load(self, batch):
        with closing(sqlite3.connect(self.path)) as db:
            return [json.loads(row[0]) for row in db.execute(
                "SELECT payload FROM cases WHERE batch=? ORDER BY image", (batch,))]
