"""Content-free, local request history for the single-user dashboard."""
import logging
import math
import os
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import mean

DAY = 86400
STAGES = ("embed_ms", "search_ms", "inference_ms")


@contextmanager
def database():
    path = Path(os.getenv("INDEX_PATH", ".data")) / "analytics.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=1)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS events (
            ts INTEGER, mode TEXT, action TEXT, status INTEGER, duration REAL,
            input INTEGER, output INTEGER, embedding INTEGER, complete INTEGER,
            cost INTEGER, passages INTEGER, cited INTEGER, upstream INTEGER,
            embed_ms REAL, search_ms REAL, inference_ms REAL)""")
        db.execute("CREATE INDEX IF NOT EXISTS by_time ON events(ts)")
        yield db


@contextmanager
def stage(meter, key):
    start = time.perf_counter()
    try:
        yield
    finally:
        meter.times[key] = (time.perf_counter() - start) * 1000


def record(mode, action, status, duration, meter):
    usage = meter.report()
    ts = int(time.time())
    try:
        with database() as db:
            db.execute("DELETE FROM events WHERE ts < ?", (ts - 30 * DAY,))
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (ts, mode, action, status, duration, usage["input"], usage["output"],
                        usage["embedding"], usage["complete"], usage["nanoUSD"],
                        meter.passages, meter.cited, meter.upstream,
                        *(meter.times.get(k) for k in STAGES)))
    except (sqlite3.Error, OSError):
        logging.warning("Could not save analytics event")


def report(mode, days):
    now = int(time.time())
    start = now - days * DAY
    width = 3600 if days == 1 else DAY
    bins = [dict(ts=t, chats=0, errors=0, input=0, output=0, embedding=0)
            for t in range(start, now, width)]
    with database() as db:
        rows = db.execute("""SELECT * FROM events WHERE mode=? AND ts>? AND ts<=?
                             ORDER BY ts DESC, rowid DESC""", (mode, start, now)).fetchall()
    chats = [r for r in rows if r["action"] == "chat"]
    durations = sorted(r["duration"] for r in chats)
    retrieved = [r["passages"] for r in chats if r["passages"] is not None]
    answers = [r["cited"] for r in chats if r["cited"] is not None]
    for r in rows:
        bucket = bins[(r["ts"] - start - 1) // width]
        if r["action"] == "chat":
            bucket["chats"] += 1
            bucket["errors"] += int(r["status"] >= 400)
        for key in ("input", "output", "embedding"):
            bucket[key] += r[key]
    stages = {}
    for key in STAGES:
        values = [r[key] for r in chats if r[key] is not None]
        stages[key] = mean(values) if values else None
    return {
        "mode": mode, "now": now, "series": bins, "stages": stages,
        "chats": len(chats), "uploads": len(rows) - len(chats),
        "errors": sum(r["status"] >= 400 for r in chats),
        "p95": durations[math.ceil(.95 * len(chats)) - 1] if chats else None,
        "retrievals": len(retrieved), "hits": sum(n > 0 for n in retrieved),
        "answers": len(answers), "cited": sum(answers),
        "partial": any(not r["complete"] for r in rows),
        "cost": sum(r["cost"] for r in rows) if rows and all(r["cost"] is not None for r in rows) else None,
        "recent": [dict(r) for r in rows[:20]],
    }
