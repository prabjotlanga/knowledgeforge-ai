"""Compare the same ordered questions and evidence labels at a fixed cutoff."""
import json
import sys
from pathlib import Path


def regressed(baseline, run):
    if ([r["question"] for r in run["results"]] != [r["question"] for r in baseline["results"]]
            or run["questions"] != baseline["questions"]
            or run["negative_queries"] != baseline["negative_queries"]):
        raise ValueError("Benchmark cases changed. Review the baseline before comparing.")
    return (any(run[k] < baseline[k] for k in ("hits_at_1", "hits_at_4", "mrr_at_4"))
            or len(run["false_hits"]) > len(baseline["false_hits"]))


def check(baseline, run):
    failed = regressed(baseline, run)
    print("| Metric | Baseline | Run | Result |\n|---|---:|---:|---|")
    for key in ("hits_at_1", "hits_at_4", "mrr_at_4", "false_hits", "median_ms"):
        old, new = baseline[key], run[key]
        if key == "false_hits":
            old, new = len(old), len(new)
        regression = new > old if key == "false_hits" else new < old
        status = "Info" if key == "median_ms" else "Regression" if regression else "Pass"
        print(f"| {key} | {old} | {new} | {status} |")
    return failed


if __name__ == "__main__":
    failed = False
    for prefix in ("", "holdout-"):
        print(f"\n## {prefix.rstrip('-').title() or 'Development'} retrieval\n")
        baseline = json.loads(Path(f"evaluation/{prefix}after.json").read_text())
        run = json.loads(Path(sys.argv[1], f"{prefix}run.json").read_text())
        failed |= check(baseline, run)
    sys.exit(int(failed))
