"""Transactional controller state. Each worker publishes an atomic receipt."""
import sqlite3
from contextlib import closing

from .common import json_text


class State:
    def __init__(self, path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS values_store (key TEXT PRIMARY KEY, payload TEXT);
                CREATE TABLE IF NOT EXISTS jobs (
                    job TEXT, attempt INTEGER, lane TEXT, status TEXT, seconds REAL, payload TEXT,
                    PRIMARY KEY (job, attempt)
                );
                CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, kind TEXT, payload TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS unique_event ON events (kind, payload);
            """)

    def get(self, key, default=None):
        import json
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM values_store WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def set(self, key, payload):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO values_store VALUES (?,?)", (key, json_text(payload)))

    def event(self, kind, payload):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO events (kind,payload) VALUES (?,?)", (kind, json_text(payload)))

    def events(self):
        import json
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT kind,payload FROM events ORDER BY seq").fetchall()
        return [{"kind": kind, **json.loads(payload)} for kind, payload in rows]

    def latest(self, job):
        import json
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM jobs WHERE job=? ORDER BY attempt DESC LIMIT 1", (job,)).fetchone()
        return json.loads(row[0]) if row else None

    def record(self, job, lane, result):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?)",
                       (job, result["attempt"], lane, result["status"],
                        result.get("gpu_seconds", 0), json_text(result)))

    def spent(self, lane):
        with closing(sqlite3.connect(self.path)) as db:
            attempts, seconds = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(seconds),0) FROM jobs WHERE lane=?", (lane,)).fetchone()
        return attempts, seconds
