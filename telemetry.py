"""Content-free, local request history for the single-user dashboard."""
import json
import logging
import math
import os
import sqlite3
import time
from collections import Counter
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
        if not any(col[1] == "trace_id" for col in db.execute("PRAGMA table_info(events)")):
            db.execute("BEGIN IMMEDIATE")
            if not any(col[1] == "trace_id" for col in db.execute("PRAGMA table_info(events)")):
                for col in ("trace_id", "model", "spans", "category", "feedback"):
                    db.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")
                db.execute("CREATE UNIQUE INDEX by_trace ON events(trace_id)")
            db.commit()
        yield db


@contextmanager
def stage(meter, key):
    start = time.perf_counter()
    if meter is None:
        yield
        return
    try:
        yield
    except Exception:
        meter.failed_stage = meter.failed_stage or key
        raise
    finally:
        elapsed = (time.perf_counter() - start) * 1000
        meter.times[key] = meter.times.get(key, 0) + elapsed
        meter.spans.append([key, (start - meter.started)*1000, elapsed, meter.failed_stage == key])


def category(action, status, meter):
    if status < 400:
        return None
    if meter.error:
        return meter.error
    if meter.upstream in (401, 403, 429):
        return {401: "Authentication", 403: "Access denied", 429: "Throttling"}[meter.upstream]
    if status == 429:
        return "Upload capacity"
    if status == 413:
        return "Upload limit"
    if status < 500:
        return "Document parsing" if action == "upload" and status == 400 else "Invalid request"
    if meter.failed_stage == "inference_ms":
        return "Model request"
    if meter.failed_stage:
        return "Retrieval" if action == "chat" else "Indexing"
    return "Server"


def record(mode, action, status, duration, meter):
    usage = meter.report()
    ts = int(time.time())
    try:
        with database() as db:
            db.execute("DELETE FROM events WHERE ts < ?", (ts - 30 * DAY,))
            db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       (ts, mode, action, status, duration, usage["input"], usage["output"],
                        usage["embedding"], usage["complete"], usage["nanoUSD"],
                        meter.passages, meter.cited, meter.upstream,
                        *(meter.times.get(k) for k in STAGES), meter.trace_id, meter.model,
                        json.dumps(sorted(meter.spans, key=lambda s: s[1])),
                        category(action, status, meter), None))
    except (sqlite3.Error, OSError):
        logging.warning("Could not save analytics event")


def feedback(mode, trace_id, rating):
    with database() as db:
        return db.execute("""UPDATE events SET feedback=? WHERE mode=? AND trace_id=?
                             AND action='chat' AND status=200 AND ts>?""",
                          (rating, mode, trace_id, int(time.time())-30*DAY)).rowcount


def report(mode, days, scope="all", page=1):
    now = int(time.time())
    start = now - days * DAY
    width = 3600 if days == 1 else DAY
    bins = [dict(ts=t, chats=0, errors=0, input=0, output=0, embedding=0, cost=0, durations=[])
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
            bucket["durations"].append(r["duration"])
            bucket["chats"] += 1
            bucket["errors"] += int(r["status"] >= 400)
        if r["cost"] is not None:
            bucket["cost"] = (bucket["cost"] or 0) + r["cost"]
            bucket["priced"] = True
        elif not bucket.get("priced"):
            bucket["cost"] = None
        for key in ("input", "output", "embedding"):
            bucket[key] += r[key]
    for bucket in bins:
        bucket.pop("priced", None)
        times = sorted(bucket.pop("durations"))
        bucket["p95"] = times[math.ceil(.95*len(times))-1] if times else None
    by_stage = {}
    for r in chats:
        one = Counter()
        for key, _, elapsed, *_ in json.loads(r["spans"] or "[]"):
            one[key] += elapsed
        for key in STAGES:
            if r[key] is not None:
                one[key] = r[key]
        for key, value in one.items():
            by_stage.setdefault(key, []).append(value)
    stages = {key: mean(values) for key, values in by_stage.items()}
    for key in STAGES:
        stages.setdefault(key, None)
    filtered = [r for r in rows if scope == "all" or scope == r["action"]
                or (scope == "errors" and r["status"] >= 400)
                or (scope == "rated" and r["feedback"])]
    pages = max(1, math.ceil(len(filtered)/20))
    page = min(page, pages)
    recent = [dict(r, spans=json.loads(r["spans"] or "[]")) for r in filtered[(page-1)*20:page*20]]
    priced = [r["cost"] for r in rows if r["cost"] is not None]
    return {
        "categories": Counter(r["category"] or "Legacy error" for r in rows if r["status"] >= 400),
        "feedback": Counter(r["feedback"] for r in chats if r["feedback"]),
        "page": page, "pages": pages, "matched": len(filtered),
        "known_cost": sum(priced) if priced else None, "unpriced": len(rows)-len(priced),
        **{f"p{p}": durations[math.ceil(p/100 * len(chats))-1] if chats else None for p in (50,95,99)},
        "mode": mode, "now": now, "series": bins, "stages": stages,
        "chats": len(chats), "uploads": len(rows) - len(chats),
        "errors": sum(r["status"] >= 400 for r in chats),
        "retrievals": len(retrieved), "hits": sum(n > 0 for n in retrieved),
        "answers": len(answers), "cited": sum(answers),
        "partial": any(not r["complete"] for r in rows),
        "cost": sum(r["cost"] for r in rows) if rows and all(r["cost"] is not None for r in rows) else None,
        "recent": recent,
    }
