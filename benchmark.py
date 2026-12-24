"""Run with the target checkout as the working directory."""
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from statistics import median

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent / "evaluation"


def run(client):
    cases = []
    for block in (ROOT / "cases.txt").read_text().strip().split("\n\n"):
        name, *rows = block.splitlines()
        filename = name + ".md"
        doc = ""
        for row in rows:
            title, text, evidence, question = row.split("|")
            assert evidence in text
            doc += f"## {title}\n{text}\n\n"
            cases.append((filename, evidence, question))
        client.post("/upload", files={"file": (filename, doc.encode())}).raise_for_status()

    holdout = "--holdout" in sys.argv
    if holdout:
        cases = [line.split("|") for line in (ROOT / "holdout.txt").read_text().splitlines()]

    def ask(question):
        response = client.post("/chat", json={"question": question})
        response.raise_for_status()
        return response.json()["sources"]

    ask("Atlas rollback")  # Warm the local models.
    results, durations = [], []
    for filename, evidence, question in cases:
        start = perf_counter()
        sources = ask(question)
        durations.append((perf_counter() - start) * 1000)
        rank = next((i for i, s in enumerate(sources, 1)
                     if s["file"] == filename and evidence in s["excerpt"]), None)
        results.append({"question": question, "rank": rank})
    negatives = ["What is the capital of Peru?", "How do I prune roses?",
                 "Who won the chess championship?", "What is the boiling point of water?",
                 "How do I reset a microwave?", "When does the Tokyo reception open?",
                 "What is the intern vacation allowance?", "What does ERR-5099 mean?"]
    if holdout:
        negatives = (ROOT / "holdout-negative.txt").read_text().splitlines()
    misses = [q for q in negatives if ask(q)]
    ranks = [r["rank"] or 999 for r in results]
    return {"chunks": client.get("/status").json()["chunks"], "questions": len(ranks),
            "hits_at_1": ranks.count(1), "hits_at_4": sum(r <= 4 for r in ranks),
            "mrr_at_4": round(sum(1/r for r in ranks if r <= 4)/len(ranks), 4),
            "median_ms": round(median(durations), 1), "negative_queries": len(negatives),
            "false_hits": misses, "results": results}


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    os.environ.pop("BEDROCK_MODEL_ID", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["INDEX_PATH"] = tmp
        import app
        with TestClient(app.app) as client:
            print(json.dumps(run(client), indent=2))
