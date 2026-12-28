"""Isolated local evaluations and bounded history, independent of the chat index."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Lock, Thread

from fastapi import APIRouter, Header, HTTPException

import telemetry
from evaluation.check import regressed

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evaluation"
SUITES = {"development": "after.json", "holdout": "holdout-after.json"}
router = APIRouter()
_lock = Lock()
_state = {"running": False, "error": None, "started": None}


def reference():
    return {name: json.loads((DATA / filename).read_text()) for name, filename in SUITES.items()}


def fingerprint(files):
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


def dataset():
    return fingerprint([DATA / name for name in ("cases.txt", "negative.txt", "holdout.txt", "holdout-negative.txt",
                                                 "claims.json", *SUITES.values())])


def execute():
    env = {k: v for k, v in os.environ.items() if k in {
        "HOME", "PATH", "LANG", "TMPDIR", "SYSTEMROOT", "USERPROFILE", "SSL_CERT_FILE"}}
    env.update(AWS_EC2_METADATA_DISABLED="true", ANONYMIZED_TELEMETRY="false")
    result = subprocess.run([sys.executable, "benchmark.py", "--dashboard"], cwd=ROOT,
                            env=env, capture_output=True, timeout=300, check=True, text=True)
    return json.loads(result.stdout)


def initialize(db):
    db.execute("""CREATE TABLE IF NOT EXISTS evaluations (
        id INTEGER PRIMARY KEY, ts INTEGER, dataset TEXT, build TEXT, results TEXT)""")


def save(report):
    baseline = reference()
    for name, base in baseline.items():
        suite = report[name]
        suite["regressed"] = regressed(base, suite)
        # Keep only ranks and synthetic case positions. Restore labels from fixtures.
        suite["results"] = [[r["rank"], r["before"]] for r in suite["results"]]
        suite["false_hits"] = [suite["negatives"].index(q) for q in suite["false_hits"]]
        del suite["negatives"]
    build = fingerprint([ROOT / f for f in ("app.py", "retrieval.py", "reranker.py", "evidence.py",
                                            "conversation.py", "benchmark.py", "uv.lock")])
    with telemetry.database() as db:
        initialize(db)
        db.execute("INSERT INTO evaluations(ts,dataset,build,results) VALUES(?,?,?,?)",
                   (int(time.time()), dataset(), build, json.dumps(report)))
        db.execute("DELETE FROM evaluations WHERE id NOT IN (SELECT id FROM evaluations ORDER BY id DESC LIMIT 30)")


def worker():
    error = None
    try:
        save(execute())
    except subprocess.TimeoutExpired:
        error = "Evaluation exceeded five minutes. Check the local model downloads and retry."
    except Exception:
        error = "Evaluation failed. Check the model cache and run python benchmark.py --dashboard locally."
    finally:
        with _lock:
            _state.update(running=False, error=error)


@router.post("/api/quality", status_code=202)
def start(x_knowledgeforge: str = Header(default="")):
    if x_knowledgeforge != "evaluate":
        raise HTTPException(403, "Start evaluations from the Quality tab.")
    with _lock:
        if _state["running"]:
            raise HTTPException(409, "An evaluation is already running.")
        _state.update(running=True, error=None, started=int(time.time()))
        try:
            Thread(target=worker, daemon=True).start()
        except RuntimeError:
            _state["running"] = False
            raise
    return {"running": True}


@router.get("/api/quality")
def history():
    with _lock:
        status = dict(_state)
    with telemetry.database() as db:
        initialize(db)
        rows = db.execute("SELECT * FROM evaluations WHERE dataset=? ORDER BY id DESC", (dataset(),)).fetchall()
    return {**status, "reference": reference(), "claims": json.loads((DATA / "claims.json").read_text()),
            "negatives": {"development": (DATA / "negative.txt").read_text().splitlines(),
                          "holdout": (DATA / "holdout-negative.txt").read_text().splitlines()},
            "runs": [dict(id=r["id"], ts=r["ts"], build=r["build"], **json.loads(r["results"])) for r in rows]}
