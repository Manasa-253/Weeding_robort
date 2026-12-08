"""SQLite persistence for explicit captures and timestamped activities."""
import csv
import io
import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Store:
    def __init__(self, path):
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY, name TEXT, width REAL, length REAL,
                    source TEXT, started TEXT, ended TEXT
                );
                CREATE UNIQUE INDEX IF NOT EXISTS active_session ON sessions ((1)) WHERE ended IS NULL;
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY, session_id INTEGER REFERENCES sessions(id),
                    timestamp TEXT, source TEXT, model TEXT, count INTEGER, latency REAL, result TEXT
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY, timestamp TEXT, source TEXT,
                    kind TEXT, message TEXT, session_id INTEGER REFERENCES sessions(id), details TEXT
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def settings(self):
        with self.connect() as db:
            return {row["key"]: json.loads(row["value"]) for row in db.execute("SELECT * FROM config")}

    def configure(self, settings):
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO config VALUES (?,?)",
                           [(key, json.dumps(value)) for key, value in settings.items()])

    def event(self, kind, message, source="system", details=None):
        with self.connect() as db:
            db.execute("""INSERT INTO events(timestamp,source,kind,message,session_id,details)
                          VALUES (?,?,?,?,(SELECT id FROM sessions WHERE ended IS NULL AND source=?),?)""",
                       (now(), source, kind, message, source, json.dumps(details)))

    def session(self, name, width, length, source):
        with self.connect() as db:
            try:
                return db.execute("""INSERT INTO sessions(name,width,length,source,started)
                                     VALUES (?,?,?,?,?)""", (name, width, length, source, now())).lastrowid
            except sqlite3.IntegrityError as exc:
                raise ValueError("End the current session first") from exc

    def end(self):
        with self.connect() as db:
            if not db.execute("UPDATE sessions SET ended=? WHERE ended IS NULL", (now(),)).rowcount:
                raise ValueError("No active session")

    def capture(self, data):
        with self.connect() as db:
            return db.execute("""INSERT INTO detections VALUES
                (NULL,(SELECT id FROM sessions WHERE ended IS NULL AND source=?),?,?,?,?,?,?)""",
                ("simulation" if data["source"] == "simulation" else "observed",
                 data["timestamp"], data["source"], data["model"], data["count"],
                 data["latency_ms"], json.dumps(data))).lastrowid

    def capture_detail(self, id_):
        with self.connect() as db:
            row = db.execute("SELECT result FROM detections WHERE id=?", (id_,)).fetchone()
            if row is None:
                raise ValueError("Capture does not exist")
            return json.loads(row["result"])

    def report(self, query, limit=200):
        source = query.get("source", [""])[0]
        allowed_source = ("simulation", "camera", "image", "video")
        if source and source not in allowed_source:
            raise ValueError("Unknown detection source")
        clauses, params = [], []
        for key, expression in (("source", "source=?"), ("session", "session_id=?"),
                                ("from", "date(timestamp)>=?"), ("to", "date(timestamp)<=?"),
                                ("search", "model LIKE ?")):
            value = query.get(key, [""])[0]
            if value:
                clauses.append(expression)
                params.append(f"%{value}%" if key == "search" else value)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        with self.connect() as db:
            rows = db.execute("SELECT id,session_id,timestamp,source,model,count,latency FROM detections"
                              + where + " ORDER BY timestamp DESC, id DESC LIMIT ?", (*params, limit))
            return [dict(row) for row in rows]

    def overview(self):
        with self.connect() as db:
            sessions = [dict(row) for row in db.execute("""SELECT sessions.*,
              (SELECT COUNT(*) FROM detections WHERE session_id=sessions.id) AS frames,
              (SELECT COALESCE(SUM(count),0) FROM detections WHERE session_id=sessions.id) AS onions
              FROM sessions ORDER BY id DESC""")]
            totals = [dict(row) for row in db.execute("""SELECT source, COUNT(*) frames,
                      SUM(count) onions, AVG(latency) mean_ms FROM detections GROUP BY source""")]
            events = [dict(row) for row in db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 30")]
            for session in sessions:
                if session["source"] != "simulation":
                    continue
                grid = set()
                points = db.execute("SELECT details FROM events WHERE kind='movement' AND session_id=?",
                                    (session["id"],))
                for row in points:
                    x, y = json.loads(row["details"])["position"]
                    if 0 <= x < session["width"] and 0 <= y < session["length"]:
                        grid.add((math.floor(x), math.floor(y)))
                session["grid_visited"] = len(grid)
                session["grid_total"] = math.ceil(session["width"]) * math.ceil(session["length"])
            movement = [dict(row) for row in db.execute("""SELECT timestamp,session_id,details
                FROM events WHERE kind='movement' ORDER BY id DESC LIMIT 150""")]
        return dict(sessions=sessions, totals=totals, events=events, movement=movement)

    def csv(self, query):
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["id", "session_id", "timestamp", "source", "model", "count", "latency"])
        for row in self.report(query, -1):
            writer.writerow(["'" + value if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
                             else value for value in row.values()])
        return out.getvalue()
