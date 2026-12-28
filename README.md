# KnowledgeForge AI

[![CI](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/ci.yml)
[![RAG evaluation](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/rag-evaluation.yml/badge.svg?branch=main)](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/rag-evaluation.yml)
[![Security](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/prabjotlanga/knowledgeforge-ai/actions/workflows/security.yml)

Ask questions about PDFs, Markdown and text files. Expand a citation to check the original passage and page.

[Run GPT-OSS 20B on Bedrock Mantle](#run-with-bedrock-mantle) · [Try offline search](#try-it-without-aws) · [Observability](#observability) · [RAG quality](#rag-quality-dashboard) · [Troubleshooting](#troubleshooting)

## Architecture

The live demo runs on a Mac and uses **GPT-OSS 20B on Amazon Bedrock Mantle** in Oregon. FastAPI indexes files locally and combines MiniLM vector search with BM25 and a local cross-encoder. The model receives the question, retrieved passages, filenames and brief prior context on recognized follow-ups. AWS credentials stay on the server.

![KnowledgeForge architecture showing FastAPI and ChromaDB on the Mac, with IAM-authorized calls to Amazon Bedrock Mantle in Oregon](docs/architecture.svg)

[Open full-size diagram](docs/architecture.svg) · [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/)

[mantle.py](mantle.py) signs requests to the Mantle Chat Completions API with AWS Signature Version 4. The app also supports offline search and a separate Titan and Nova configuration.

## From upload to answer

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI
    participant DB as Local ChromaDB
    participant M as Bedrock Mantle
    UI->>API: Upload atlas.md
    API->>API: Split text and encode with MiniLM and word hashes
    API->>DB: Store passages, vectors and page references
    API-->>UI: Show indexed files
    UI->>API: Who approves a rollback?
    API->>API: Resolve follow-ups using temporary chat memory
    API->>DB: Rank passages within selected files or the full index
    DB-->>API: Return vector candidates
    API->>API: Fuse with BM25 and rerank up to 20 candidates
    API->>API: Keep up to five passages
    alt Matching evidence
        API->>M: Sign and send question and numbered passages
        M-->>API: GPT-OSS 20B answer and token counts
        API->>API: Validate citations and check each claim locally with DeBERTa
        API-->>UI: Show supported claims or abstain, with sources and token usage
    else No matches
        API-->>UI: Report no matches without calling AWS
    end
```

## Run with Bedrock Mantle

### 1. Install and test locally

Use Git, [uv](https://docs.astral.sh/uv/getting-started/installation/) and [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html). The commands below use a macOS or Linux shell. The example uses Python 3.13 and AWS CLI 2.32.0 or newer for browser login.

```bash
git clone https://github.com/prabjotlanga/knowledgeforge-ai.git
cd knowledgeforge-ai
uv sync --locked --python 3.13
uv run python -m pytest -q
```

The first run downloads Chroma’s MiniLM model (about 80 MB). The first search also downloads a [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) and tokenizer (about 92 MB) to `.data/reranker/`. The app checks both reranker files against pinned SHA-256 digests. The first generated-answer check or full test run downloads a [quantized DeBERTa NLI model](https://huggingface.co/Xenova/nli-deberta-v3-xsmall/tree/2a4f614a701367a02d51389039afc998faeda637) and tokenizer (about 109 MB) to `.data/verifier/`. Both files are checksum verified. Offline search does not require this verifier. The tests mock cloud calls. They require no AWS credentials. If you already have the repository, start in its root and skip the first two commands.

### 2. Configure AWS access

Use a development identity with [GPT-OSS 20B](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-20b.html) access in Oregon (`us-west-2`). The guided launcher checks for an IAM user named `knowledgeforge-dev`. For [AWS CLI browser login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html), the user needs console access and the `SignInLocalDevelopmentAccess` managed policy.

For the [Mantle inference permission](https://docs.aws.amazon.com/service-authorization/latest/reference/list_bedrock-mantle.html), replace `ACCOUNT_ID` with your 12-digit AWS account ID and attach this policy to the development identity. The app uses the default project and a fixed model ID, so it does not need model discovery permissions.

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": "bedrock-mantle:CreateInference",
    "Resource": "arn:aws:bedrock-mantle:us-west-2:ACCOUNT_ID:project/default",
    "Condition": {
      "StringEquals": {"bedrock-mantle:Model": "openai.gpt-oss-20b"}
    }
  }]
}
```

### 3. Sign in and start the chatbot

Run these commands in the same terminal. Skip `aws login` if the profile already has a valid session. Enter the authorization code only in the terminal that started login.

```bash
export AWS_PROFILE=knowledgeforge
export AWS_REGION=us-west-2
export BEDROCK_MODEL_ID=openai.gpt-oss-20b
aws login --profile "$AWS_PROFILE" --region "$AWS_REGION" --remote
aws sts get-caller-identity --region "$AWS_REGION"
```

Verify that the ARN ends in `user/knowledgeforge-dev` before starting. The next command makes a **billable inference request** using [atlas.md](atlas.md). The launcher checks for Thursday and a citation to Atlas before opening the server.

```bash
uv run python start_bedrock.py
```

Open [KnowledgeForge](http://127.0.0.1:8001) and check for **Mantle · GPT-OSS 20B**. Upload [atlas.md](atlas.md) if it is absent from the sidebar. Ask **Who approves a rollback?** Expect the release captain and a citation to page 1 of `atlas.md`. Expand the source to verify it. Press Control-C to stop the server.

For an existing authorized role or a differently named user, set the same region and model with your own profile, verify the identity, then run `uv run uvicorn app:app --host 127.0.0.1 --port 8001`. This skips the launcher check. Upload `atlas.md` manually.

## Search and mention documents

Type **@** or click **@** beside the question field. Filter the list by filename and choose with a click or the arrow keys and Enter. Repeat to include up to four files. Remove a selection with **×**. Recognized follow-ups inherit the selected files. An explicit change of selection starts a new topic.

For example, upload `atlas.md` and ask `@atlas.md Who authorizes a reversal?`. For a comparison, select two documents before asking what changed. Selecting a filename includes every indexed revision with that name.

The browser sends the selected names separately from the question. API clients can send the same JSON to `POST /chat`.

```json
{"question": "Who approves a rollback?", "documents": ["atlas.md"]}
```

With no selection or inherited scope, the app searches the active collection. A missing selection yields HTTP 404 and never falls back to other files. Each selected file gets one passage before the remaining slots are filled by relevance. Explicit selections can include weak matches, so check the cited excerpts.

## Chat memory and evidence verification

Upload [atlas.md](atlas.md), leave **Chat memory** on and try these questions in order.

| Question | Expected behavior |
|---|---|
| `@atlas.md When does Atlas deploy?` | The answer identifies Thursdays and cites the source. |
| `Who approves its rollback?` | The app uses the Atlas context and retrieves the release captain passage again. |
| `How much does its hosting cost?` | The file gives no price. The app should withhold an unsupported answer. |

**Memory.** [Conversation handling](conversation.py) recognizes common English follow-up cues such as “its”, “they” and “what about”. It expands retrieval with the current topic and recent context. A fresh search supplies the evidence on every turn. Short prior exchanges may be sent to Bedrock for reference. This can increase input tokens. Cues are heuristic, so name the subject and select the file explicitly if the app misunderstands. An independent question starts a new topic.

**Controls.** New chat clears the visible exchange and resets its context. Turning memory off discards the context while keeping visible messages. Reloading disconnects the tab. Index changes invalidate conversations across tabs. The single server process keeps up to 64 sessions with three turns each, truncated to 300 characters per question and accepted reply. Sessions expire after 30 minutes of inactivity and are pruned when a chat starts. Offline search remembers questions only.

**API.** Pass the returned opaque `chat_id` in the next `POST /chat` body. Omit it to start fresh, or send `"memory": false` to disable storage. Reset with `POST /chat/reset` and `{"chat_id":"<returned ID>"}`. HTTP 409 means the context is unavailable. Restate the question without the old ID and reselect any files.

**Evidence checks.** The [local verifier](evidence.py) expects one short sentence and a single citation per line. It checks the source ID, numeric values and whether the cited passage supports that sentence. It requires a model entailment score of at least 0.80. It checks up to 12 lines, withholding malformed, excessively long or weakly supported claims. A partial answer keeps only passing lines. If none pass, the app abstains. If the verifier fails, the server returns HTTP 503 without exposing the draft. This adds no separate Bedrock call.

These checks are fallible. The model can miss contradictions, reject valid paraphrases or accept an irrelevant statement. It checks support against the cited text, not the accuracy of the original document. Open citations to review them. Offline mode only returns matching passages. In Analytics, open a new chat trace to inspect **Resolve context** and **Verify claims** timings.

## Remove documents

Open **Documents** in the sidebar, or use the menu on a small screen. Click the trash icon beside a filename and confirm **Remove** to delete all its indexed versions. **Clear all** removes every indexed document in the active mode after confirmation. Cancel or press Escape to keep them.

Both actions remove passages and vectors from future searches. Original files, previous chat messages and other modes’ collections stay intact. Upload a file again to restore it. The Atlas startup check uses an isolated temporary collection, so the sample stays deleted after a restart.

The API supports `DELETE /documents/{filename}` and `DELETE /documents?confirm=true`. URL-encode the filename.

### Troubleshooting

| Symptom | What to check |
|---|---|
| Login expired or wrong identity | Repeat browser login with the intended profile and verify the STS ARN. |
| HTTP 401 | The knowledgeforge profile tries one CLI session refresh and repeats the request only if STS confirms knowledgeforge-dev. If needed, repeat browser login and verify model access. |
| HTTP 403 | Check the project ARN, region, model condition and `bedrock-mantle:CreateInference`. |
| HTTP 429 | Check the account’s Mantle quotas and retry later. |
| No matching passages | Upload a document in the active mode and use words from its text. Queries without matches stay local. |
| Port 8001 is in use | Stop the previous server or set `PORT=8002 uv run python start_bedrock.py` and open port 8002. |

## Try it without AWS

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root on macOS.

```bash
uv sync --locked
uv run pytest -q
unset BEDROCK_MODEL_ID
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the chat](http://127.0.0.1:8000), index [atlas.md](atlas.md), and ask **When does Atlas deploy?** The matching passage says Thursdays. Ask who approves a rollback to find the release captain.

Offline mode uses the same local semantic search as Mantle. It runs entirely on your machine and displays excerpts without generating an answer.

## Run with Amazon Bedrock Runtime (Titan and Nova)

The guided launcher expects an AWS CLI console-login profile called `knowledgeforge` and an IAM user named `knowledgeforge-dev`. The identity needs permission to sign in locally and `bedrock:InvokeModel` for Titan Text Embeddings V2, the Nova Lite inference profile and its destination models. See [AWS CLI login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html).

Bedrock receives document chunks, questions and retrieved text. Model requests incur usage charges. The default US inference profile can route requests across US regions. Use the sample document first.

```bash
export AWS_PROFILE=knowledgeforge AWS_REGION=us-east-1
export BEDROCK_MODEL_ID=us.amazon.nova-lite-v1:0
aws login --profile "$AWS_PROFILE" --region "$AWS_REGION" --remote
aws sts get-caller-identity
uv run python start_bedrock.py
```

Skip login if already authenticated. The launcher temporarily indexes Atlas, checks for a Thursday answer citing the sample, then serves [the Bedrock app](http://127.0.0.1:8001). If AWS reports pending account verification, use offline mode until verification finishes.

For another authorized identity, verify it with STS, then set `BEDROCK_MODEL_ID=us.amazon.nova-lite-v1:0` in your environment and run the uvicorn command above. This skips the guided check. Index documents again when switching modes.

## Observability

**Where did the time go?** Open **Analytics**, scroll to **Request traces**, and click the short ID in the rightmost column. On a narrow screen, scroll the table horizontally. If you see only **Legacy** rows, ask a new question and refresh Analytics. Requests recorded before tracing was added only have summary metrics.

![KnowledgeForge dashboard with request volume, token usage, latency percentiles, costs and feedback](docs/analytics.jpg)

*Both screenshots use synthetic events in an isolated database. The figures illustrate the interface and do not represent production traffic or benchmark results.*

### Reading a request trace

![Request waterfall showing 221 ms for retrieval and 1.72 seconds for the model request](docs/request-trace.jpg)

In this example, the model request accounts for **1.72 of 1.98 seconds**. Retrieval takes **221 ms**, including **214 ms** of reranking. Adding those last two numbers together would double-count reranking. For a slow answer, compare the model request with retrieval first, then inspect the individual search stages.

[FastAPI](app.py) assigns a random request ID to each chat and upload. [Retrieval](retrieval.py) records stage offsets and durations. [Telemetry](telemetry.py) stores the event in SQLite, and the [dashboard](static/analytics.js) reads the analytics API to render charts and waterfalls. Feedback attaches to the same ID.

### Analytics

Choose **Analytics** next to **Chat** on either the [Mantle app](http://127.0.0.1:8001/#analytics) or [offline demo](http://127.0.0.1:8000/#analytics). Upload a file and ask a question to populate the dashboard. No additional service or build step is required. The browser loads [Chart.js 4.5.1](static/Chart-LICENSE.md) locally.

The dashboard shows the current mode across sessions. Select the last 24 hours, 7 days or 30 days. Charts use hourly buckets for 24 hours and rolling 24-hour buckets for longer ranges. Turn **Auto · 30s** on or off to control refresh while visible. Refresh pauses while a trace is open. The API is `GET /api/analytics?days=1` (also accepts 7 or 30).

| Metric | Interpretation |
|---|---|
| Chat success | Share of chat responses below HTTP 400, including searches with no matches |
| P50, P95 and P99 | Nearest-rank percentiles of server-side chat duration, including failed requests |
| Stage timing | Average time for each stage across requests that reached it |
| Queries with matches | Share of completed retrievals with at least one passage |
| Valid citation IDs | Model responses with in-range citation numbers. This does not measure factual accuracy. |
| Reported tokens | Provider counts for chat and uploads. A plus sign indicates incomplete data. Local MiniLM runs do not generate AWS embedding tokens. |

[Telemetry](telemetry.py) stores numeric measurements, timestamps, mode and action in `.data/analytics.sqlite3` under the configured index directory. The analytics database excludes prompts, responses, filenames, chunks and credentials. Chroma separately retains indexed documents. Rows older than 30 days are pruned on the next recorded request. Startup checks, dashboard reads and activity before installation are excluded. Existing history is migrated in place. Older requests show as Legacy without a waterfall.

The **Request traces** table lists 20 events per page. Filter by chat, upload, errors or rated chats. These filters apply to the table only. Select a trace ID to inspect its model, HTTP status, provider status, token counts, estimated cost and timing waterfall. Hover a stage for its start offset. Retrieval total contains vector search, BM25, rank fusion and reranking. Nested durations overlap. Uploads show parsing and indexing. A request rejected before processing may have no spans. Error categories include authentication, permissions, throttling, timeouts and document parsing.

Choose **Helpful** or **Not helpful** below a reply. Optionally pick a reason, change your rating or click the selected button to remove it. The helpful percentage counts rated chats only. Feedback stores one fixed category per random request ID. The dashboard excludes free text and raw exception messages.

## Token usage and estimated cost

GPT-OSS 20B estimates use standard Mantle rates of $0.07 per million input tokens and $0.30 per million output tokens. See the AWS price lists for [Oregon](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-west-2/index.csv) and [Virginia](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.csv). Estimates exclude discounts, taxes and unpriced requests. Older events are never retroactively priced. The dashboard counts excluded requests separately. See AWS billing for actual charges.

The following example uses Titan and Nova.

The meter updates when each request finishes. It uses Titan's `inputTextTokenCount` and Nova's `usage.inputTokens` and `usage.outputTokens`. New chat clears messages while keeping usage. Reloading resets the tab's totals. The tracker excludes other tabs, startup checks and unrelated AWS activity.

| Model usage | USD per million tokens | Example tokens | Estimated USD |
|---|---:|---:|---:|
| Nova Lite input | 0.06 | 2,000 | 0.000120 |
| Nova Lite output | 0.24 | 500 | 0.000120 |
| Titan V2 question embedding | 0.02 | 50 | 0.000001 |
| **Example question** | | **2,550** | **0.000241** |

Titan uploads add embedding costs separately. Mantle and offline embeddings run locally. The API calculates in integer nanodollars. Missing counts or unsupported model pricing make the estimate unavailable. These example US on-demand rates are fixed in [app.py](app.py). Check [AWS pricing](https://aws.amazon.com/bedrock/pricing/) before relying on the estimate for budgeting.

## How retrieval works

1. FastAPI accepts a UTF-8 text or Markdown file or a PDF with selectable text. The defaults are 25 MB per file and 4,000 chunks (roughly 3.4 million characters of continuous text). Both limits apply. Set `MAX_UPLOAD_MB` and `MAX_DOCUMENT_CHUNKS` before starting the server to change them. Larger documents take longer to index in batches of 32. The optional Titan mode makes a paid embedding request per chunk.
2. Offline and Mantle uploads split on Markdown headings, pack paragraphs into passages up to 1,000 characters and prefer sentence boundaries for long text. Hard splits retain 150 characters of overlap. Each passage keeps its filename and page number. Existing passages remain searchable. Re-upload the identical file under its original name to replace its old boundaries.
3. Chroma ranks vectors combining 384 MiniLM dimensions and 640 hashed-word dimensions (85% and 15% by squared norm). A separate in-memory BM25 index scores keyword matches and preserves codes like `AC-710`. It rebuilds on the first search after an edit or restart. Use a single server worker per collection.
4. [Retrieval](retrieval.py) merges both rankings using reciprocal rank fusion (k = 60). Each selected file gets a turn in the 20-candidate pool. A [local cross-encoder](reranker.py) scores each question and passage together, then the app returns up to five passages. The analytics search time includes reranking.
5. Without @mentions, a single letter-prefix numeric code such as `ERR-5042` requires an exact match. Other unscoped searches keep candidates with vector similarity ≥ 0.32 or cross-encoder logit ≥ −5. These are heuristics. Similar topics can still produce irrelevant results.
6. Offline, Mantle and Titan use separate collections. Optional Titan/Nova mode retains fixed windows and four vector results. Both cloud modes run local claim checks. Readers should still review citations.

## RAG quality dashboard

Open **Quality** in the [Mantle app](http://127.0.0.1:8001/#quality) or [offline app](http://127.0.0.1:8000/#quality). Choose **Run evaluation**. Before the first run, the cards show the checked-in baseline. Each run starts a separate local Python process with a temporary Chroma index, one worker at a time and a five-minute timeout. It reads only the bundled synthetic corpus and makes no Bedrock calls. First use may download local models.

![Quality dashboard with baseline comparisons, run history and reranking changes](docs/quality.png)

*Two local runs over the bundled evaluation data. Latency varies by machine.*

| View | What to look for |
|---|---|
| Development and Holdout | 48 and 16 labeled questions respectively. A hit requires both the expected filename and evidence text. Both suites use the same 16 documents. |
| Hit@1, Hit@4 and MRR@4 | How often evidence appears first or within four results, and the average reciprocal rank with misses scored as zero. |
| Negative rejection | Share of the 8 development or 4 holdout negative questions that returned no passages. This measures retrieval behavior before answer generation. |
| Reranker impact | Compares fusion order with reranked order on the same eligible candidates. Ranks beyond five count as misses. This isolates ordering, not candidate selection. |
| Retrieval cases | Filter for misses, ranks below baseline, false hits or changes after reranking. |
| Evidence verifier | Expand each [fixed claim](evaluation/claims.json) to see its source, expected decision and actual result. These 10 checks include contradictions, wrong numbers and invalid citations. They do not estimate the hallucination rate of generated responses. |

The history menu selects a completed run. The chart includes the baseline and all retained runs for the current dataset. Build IDs fingerprint local code and dependencies. The [same comparison rule as CI](evaluation/check.py) flags retrieval regressions. [Quality history](quality.py) keeps the latest 30 completed runs in a separate SQLite table, with ranks, numeric summaries and decisions. Questions and labels come from the fixtures. Evaluation traffic stays out of chat analytics. Reproduce the full run with `uv run python benchmark.py --dashboard`.

## Retrieval benchmark

On 16 new questions over the same 16 synthetic Markdown files, the expected evidence ranked first **14/16 before and 16/16 after**. Median warm local request time increased from 29.1 to 86.0 ms. Both versions returned passages for two of four unanswerable questions. These are small local retrieval tests. They do not measure generated answer accuracy.

[Full results, limitations and baseline reproduction](evaluation/README.md)

```bash
uv run python benchmark.py
uv run python benchmark.py --holdout
```

## Security and upload limits

Keep KnowledgeForge on loopback with trusted files. The embedded Chroma backend and model choices are fixed by the application. Local model files are checked before use. Upload one PDF, Markdown or text file at a time. Encrypted PDFs are rejected. In addition to the byte and chunk limits, PDF extraction has a 30-second timeout and 1,500-page limit. All documents are limited to 8 million extracted characters.

See [SECURITY.md](SECURITY.md) for the eight unresolved dependency advisories, deployment assumptions and patch monitoring. The weekly Security job reports fixed versions when the advisory feed lists them.

## Continuous integration

The badges link to live GitHub Actions runs on `main`. All three workflows run on pull requests, pushes to `main` and manual dispatch. They use Python 3.13 on Linux. No AWS credentials or paid inference calls are required.

| Workflow | Checks | Results |
|---|---|---|
| [CI](.github/workflows/ci.yml) | Locked uv install, Ruff and pytest with mocked AWS calls | HTML and XML coverage artifact |
| [RAG evaluation](.github/workflows/rag-evaluation.yml) | Real local MiniLM and cross-encoder on 48 development and 16 holdout questions plus 12 negative queries | Comparison in the run summary and per-question JSON artifact |
| [Security](.github/workflows/security.yml) | Full-history Gitleaks scan, pip-audit of locked runtime dependencies and Python CodeQL | Dependency report and GitHub code scanning alerts |

**Reading the checks.** The retrieval job fails if either suite loses hits at rank 1 or 4, lowers MRR@4, or returns passages for more negative queries than its [recorded baseline](evaluation/README.md). Median latency is informational because hardware varies. Inspect failures before updating a baseline. These checks evaluate evidence retrieval, independent of generated answer quality.

**Security policy.** The security workflow also runs weekly. [Dependabot](.github/dependabot.yml) checks uv and Actions updates weekly. Minor and patch updates are grouped by ecosystem. Major updates get separate reviews. We skip automatic major version bumps for `tokenizers` while ChromaDB 1.5.9 requires the older API. GitHub also monitors dependency vulnerabilities and scans for leaked secrets. The [audit policy](.github/audit.py) reports eight existing advisory IDs on ChromaDB 1.5.9 and orjson 3.13.0 that had no listed fix at setup. A new finding, a listed fix, or an incomplete audit fails the dependency check. A passing run can still have outstanding advisories or CodeQL alerts. Review the job summary and repository Security tab. Gitleaks exceptions cover only the listed public tokenizer digests in their respective source files.

Reproduce the quality checks from the repository root. Actions retains the reports for 14 days.

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest -q --cov=app --cov=mantle --cov=retrieval --cov=reranker --cov=telemetry --cov=start_bedrock
reports=$(mktemp -d)
uv run --locked python benchmark.py > "$reports/run.json"
uv run --locked python benchmark.py --holdout > "$reports/holdout-run.json"
uv run --locked python evaluation/check.py "$reports"
```

## Development notes

- [app.py](app.py) contains the endpoints and retrieval logic. [index.html](index.html) renders the chat. Explore the [API docs](http://127.0.0.1:8000/docs) while the offline server runs.
- [test_app.py](test_app.py) tests an empty index, repeat uploads, retrieval and unrelated queries without AWS. The live check in [start_bedrock.py](start_bedrock.py) runs separately.
- Keep the server on loopback. This single-user demo has no authentication or OCR. Use trusted files only.
- Plaintext and vectors persist in `.data/`. Changed documents create new versions. Set `INDEX_PATH` to a fresh directory to start a separate index.
