"""Run with the target checkout as the working directory."""
import json
import os
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent / "evaluation"


def rank_of(sources, filename, evidence):
    return next((i for i, s in enumerate(sources, 1)
                 if s["file"] == filename and evidence in s["excerpt"]), None)


def run(client, holdout=False, observe=False):
    before = []
    if observe:
        client.app.state.observe_ranking = before.extend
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

    if holdout:
        cases = [line.split("|") for line in (ROOT / "holdout.txt").read_text().splitlines()]

    def ask(question):
        response = client.post("/chat", json={"question": question})
        response.raise_for_status()
        return response.json()["sources"]

    ask("Atlas rollback")  # Warm the local models.
    results, durations = [], []
    for filename, evidence, question in cases:
        before.clear()
        start = perf_counter()
        sources = ask(question)
        durations.append((perf_counter() - start) * 1000)
        result = {"question": question, "rank": rank_of(sources, filename, evidence)}
        if observe:
            result["before"] = rank_of(before, filename, evidence)
        results.append(result)
    filename = "holdout-negative.txt" if holdout else "negative.txt"
    negatives = (ROOT / filename).read_text().splitlines()
    misses = [q for q in negatives if ask(q)]
    ranks = [r["rank"] or 999 for r in results]
    return {**({"negatives": negatives} if observe else {}),
            "chunks": client.get("/status").json()["chunks"], "questions": len(ranks),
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
            if "--dashboard" in sys.argv:
                import evidence
                claims = json.loads((ROOT / "claims.json").read_text())
                print(json.dumps({
                    "development": run(client, observe=True),
                    "holdout": run(client, holdout=True, observe=True),
                    "decisions": [evidence.verify(draft, [{"excerpt": passage}])[1] == "supported"
                                  for passage, draft, _ in claims],
                }))
            else:
                print(json.dumps(run(client, holdout="--holdout" in sys.argv), indent=2))
