# KnowledgeForge AI

Ask questions about PDFs, Markdown and text files from a local browser. The Bedrock version retrieves passages with Titan embeddings and asks Amazon Nova Lite to answer with numbered citations. Expand a citation to check the original text and page.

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

## Run with Amazon Bedrock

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
4. The chat endpoint retrieves up to four passages. In Bedrock mode, Nova receives the question and these passages. The app checks that citation numbers refer to retrieved passages. Readers still need to verify that the cited text supports each claim.

## Development notes

- [app.py](app.py) contains the endpoints and retrieval logic. [index.html](index.html) renders the chat. Explore the [API docs](http://127.0.0.1:8000/docs) while the offline server runs.
- [test_app.py](test_app.py) tests an empty index, repeat uploads, retrieval and unrelated queries without AWS. The live check in [start_bedrock.py](start_bedrock.py) runs separately.
- Keep the server on loopback. This single-user demo has no authentication, OCR or conversational memory. Use trusted files only.
- Plaintext and vectors persist in `.data/`. Changed documents create new versions. Set `INDEX_PATH` to a fresh directory to start a separate index.
