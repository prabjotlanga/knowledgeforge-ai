# Retrieval evaluation

Both runs use the offline FastAPI upload and chat endpoints, a fresh temporary Chroma collection, real local models and no AWS calls. The baseline is [db45280](https://github.com/prabjotlanga/knowledgeforge-ai/commit/db45280). The 16 short synthetic Markdown files produce 16 baseline passages and 48 section-aware passages. The baseline can return four results, so both versions are scored at the same cutoff of four.

| Questions | Version | Hit@1 | Hit@4 | MRR@4 | False hits on unrelated or unsupported queries | Median warm request |
|---|---|---:|---:|---:|---:|---:|
| Development | [Before](before.json) | 41/48 | 44/48 | 0.8854 | 3/8 | 21.5 ms |
| Development | [After](after.json) | 44/48 | 48/48 | 0.9583 | 2/8 | 78.3 ms |
| New questions | [Before](holdout-before.json) | 14/16 | 14/16 | 0.8750 | 2/4 | 29.1 ms |
| New questions | [After](holdout-after.json) | 16/16 | 16/16 | 1.0000 | 2/4 | 86.0 ms |

A hit requires both the expected filename and the labeled evidence substring in a returned passage. MRR@4 averages reciprocal ranks, assigning zero to misses and ranks beyond four. A false hit means any returned passage for a negative question. No generated answer is graded. Latency covers one local TestClient request per positive question after warm-up, including embedding, retrieval and telemetry. It excludes model loading, indexing and LLM generation.

The [development cases](cases.txt) informed changes to identifier filtering and semantic fallback. The [new positive](holdout.txt) and [negative](holdout-negative.txt) questions were written after those changes and reuse the same corpus. This is a small synthetic test, with no unseen documents, long PDFs, OCR or multi-hop questions. Results describe the combined change and cannot isolate individual component effects. Some rankings got worse, including the Atlas release question (first to second). The new system still retrieves unrelated evidence for Berlin parking and employee sick leave.

## Reproduce from the repository root

Run with full Git history. The script reads the application from the working directory and labels from the directory beside the benchmark. Use the same environment for both runs. Initial model downloads need internet access.

```bash
uv sync --locked --python 3.13
root="$PWD"
base="$(mktemp -d)"
mkdir "$base/static"
git archive db45280 app.py mantle.py telemetry.py | tar -x -C "$base"
(cd "$base" && "$root/.venv/bin/python" "$root/benchmark.py")
.venv/bin/python benchmark.py
(cd "$base" && "$root/.venv/bin/python" "$root/benchmark.py" --holdout)
.venv/bin/python benchmark.py --holdout
```

The commands print JSON without overwriting the recorded measurements. Timing and tied ranks can vary by machine.
