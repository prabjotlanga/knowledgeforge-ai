# KnowledgeForge AI

Ask questions about PDFs, Markdown and text files. Expand a citation to check the original passage and page.

## V1 architecture

The live demo runs on a Mac and uses **GPT-OSS 20B on Amazon Bedrock Mantle** in Oregon. FastAPI indexes files locally and searches by keyword overlap. Only a question and its matching passages go to the model. AWS credentials stay on the server.

![KnowledgeForge architecture showing FastAPI and ChromaDB on the Mac, with IAM-authorized calls to Amazon Bedrock Mantle in Oregon](docs/architecture.svg)

[Open full-size diagram](docs/architecture.svg) · [AWS Architecture Icons](https://aws.amazon.com/architecture/icons/)

The diagram describes the locally tested Mantle integration. The published code below supports offline search and the separate Titan and Nova configuration.

## From upload to answer

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as FastAPI
    participant DB as Local ChromaDB
    participant M as Bedrock Mantle
    UI->>API: Upload atlas.md
    API->>API: Split text and hash words
    API->>DB: Store passages, vectors and page references
    API-->>UI: Show indexed files
    UI->>API: Who approves a rollback?
    API->>DB: Search with a hashed question
    DB-->>API: Return up to four matching passages
    alt Matching evidence
        API->>M: Sign and send question and numbered passages
        M-->>API: GPT-OSS 20B answer and token counts
        API->>API: Validate citation numbers
        API-->>UI: Show answer, sources and token usage
    else No matches
        API-->>UI: Report no matches without calling AWS
    end
```

## Token usage and estimated cost

The Mantle demo reports input and output tokens. Cost estimates below apply only to the Titan and Nova configuration.

The meter updates when each request finishes. It uses Titan's `inputTextTokenCount` and Nova's `usage.inputTokens` and `usage.outputTokens`. New chat clears messages while keeping usage. Reloading resets the tab's totals. The tracker excludes other tabs, startup checks and unrelated AWS activity.

| Model usage | USD per million tokens | Example tokens | Estimated USD |
|---|---:|---:|---:|
| Nova Lite input | 0.06 | 2,000 | 0.000120 |
| Nova Lite output | 0.24 | 500 | 0.000120 |
| Titan V2 question embedding | 0.02 | 50 | 0.000001 |
| **Example question** | | **2,550** | **0.000241** |

Uploads add embedding costs separately. The API calculates in integer nanodollars. Missing counts or unsupported model pricing make the estimate unavailable. These example US on-demand rates are fixed in [app.py](app.py). Check [AWS pricing](https://aws.amazon.com/bedrock/pricing/) before relying on the estimate for budgeting.

## Try it without AWS

With [uv](https://docs.astral.sh/uv/) installed, run these commands from the repository root on macOS.

```bash
uv sync --locked
uv run pytest -q
unset BEDROCK_MODEL_ID
uv run uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [the chat](http://127.0.0.1:8000), index [atlas.md](atlas.md), and ask **When does Atlas deploy?** The matching passage says Thursdays. Ask who approves a rollback to find the release captain.

Offline mode ranks passages by hashed word overlap. It runs entirely on your machine and displays excerpts without generating an answer.

## Run with Amazon Bedrock Runtime (Titan and Nova)

The guided launcher expects an AWS CLI console-login profile called `knowledgeforge` and an IAM user named `knowledgeforge-dev`. The identity needs permission to sign in locally and `bedrock:InvokeModel` for Titan Text Embeddings V2, the Nova Lite inference profile and its destination models. See [AWS CLI login](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html).

Bedrock receives document chunks, questions and retrieved text. Model requests incur usage charges. The default US inference profile can route requests across US regions. Use the sample document first.

```bash
export AWS_PROFILE=knowledgeforge AWS_REGION=us-east-1
aws login --profile "$AWS_PROFILE" --region "$AWS_REGION" --remote
aws sts get-caller-identity
uv run python start_bedrock.py
```

Skip login if already authenticated. The launcher indexes Atlas, checks for a Thursday answer citing the sample, then serves [the Bedrock app](http://127.0.0.1:8001). If AWS reports pending account verification, use offline mode until verification finishes.

For another authorized identity, verify it with STS, then set `BEDROCK_MODEL_ID=us.amazon.nova-lite-v1:0` in your environment and run the uvicorn command above. This skips the guided check. Index documents again when switching modes.

## How retrieval works

1. FastAPI accepts a UTF-8 text or Markdown file or a PDF with selectable text. Uploads are limited to 2 MB and 40 chunks.
2. Each page becomes 1,000-character passages with 150 characters of overlap. The filename and page number travel with each passage.
3. Chroma stores the vectors locally. Offline and Titan vectors use separate collections.
4. The chat endpoint retrieves up to four passages. In the Bedrock Runtime configuration, Nova receives the question and these passages. The app checks that citation numbers refer to retrieved passages. Readers still need to verify that the cited text supports each claim.

## Development notes

- [app.py](app.py) contains the endpoints and retrieval logic. [index.html](index.html) renders the chat. Explore the [API docs](http://127.0.0.1:8000/docs) while the offline server runs.
- [test_app.py](test_app.py) tests an empty index, repeat uploads, retrieval and unrelated queries without AWS. The live check in [start_bedrock.py](start_bedrock.py) runs separately.
- Keep the server on loopback. This single-user demo has no authentication, OCR or conversational memory. Use trusted files only.
- Plaintext and vectors persist in `.data/`. Changed documents create new versions. Set `INDEX_PATH` to a fresh directory to start a separate index.
