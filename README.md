# KnowledgeForge AI

Single-user document Q&A with FastAPI, ChromaDB, Titan Text Embeddings V2 and Bedrock Converse.

## Try the offline demo on macOS

Install uv, then run from the repository root with BEDROCK_MODEL_ID unset.

    uv sync --locked
    uv run pytest -q
    uv run uvicorn app:app --host 127.0.0.1 --port 8000

Open http://127.0.0.1:8000 and index atlas.md. Ask “When does Atlas deploy?” The excerpt should say Thursdays. Offline mode uses hashed words and shows passages without generating answers.

## Enable Bedrock

Stop the server with Control-C. For an AWS CLI console-login profile, replace PROFILE below with your profile name.

    export AWS_PROFILE=PROFILE AWS_REGION=us-east-1
    aws login --profile "$AWS_PROFILE" --region "$AWS_REGION"
    aws sts get-caller-identity
    export BEDROCK_MODEL_ID=us.amazon.nova-lite-v1:0
    uv run uvicorn app:app --host 127.0.0.1 --port 8000

Verify the example US inference profile is available to your account or select a supported Converse model in the Bedrock console. The role needs bedrock:InvokeModel on Titan V2 and the selected model, including the inference profile and its destination models when applicable. Requests can incur charges and US cross-region inference can route across US regions.

Reload and re-index atlas.md in the separate Bedrock collection. Ask the same question and check the citation against the displayed passage. Ask about Atlas pricing to test abstention.

## Pipeline and limitations

PDF pages or UTF-8 text → 1,000-character windows with 150-character overlap → embeddings → local Chroma → four nearest chunks → Converse → citation ID validation. IDs are checked for range only. Verify factual support manually.

Use trusted sample documents only. Bedrock receives document chunks, questions and retrieved text. Local plaintext and vectors persist in .data. Changed files add versions. Set INDEX_PATH to a fresh directory to start over. No authentication, OCR or conversational memory. Keep the server on loopback.

## Guided Bedrock launch for the development IAM user

If the browser callback fails, use `aws login --profile knowledgeforge --region us-east-1 --remote` and enter the code only in Terminal. Once signed in as knowledgeforge-dev, run `uv run python start_bedrock.py`. This invokes paid models using the sample, checks for Thursday and an Atlas citation, and starts http://127.0.0.1:8001 on success. The offline app can stay on port 8000.
