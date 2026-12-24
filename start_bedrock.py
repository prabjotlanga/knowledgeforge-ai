"""Run the Atlas smoke test before serving Bedrock Q&A on loopback."""
import os
from pathlib import Path
from uuid import uuid4

import chromadb

import boto3
import uvicorn
from botocore.exceptions import BotoCoreError, ClientError
from fastapi.testclient import TestClient


def check_response(response):
    if response.is_error:
        raise SystemExit(response.json().get("detail", "Bedrock smoke test failed."))
    print("Usage:", response.headers.get("X-Usage", "unavailable"))


def main():
    os.environ.setdefault("AWS_PROFILE", "knowledgeforge")
    os.environ.setdefault("AWS_REGION", "us-east-1")
    os.environ.setdefault("BEDROCK_MODEL_ID", "us.amazon.nova-lite-v1:0")
    arn = boto3.client("sts", region_name=os.environ["AWS_REGION"]).get_caller_identity()["Arn"]
    if not arn.endswith(":user/knowledgeforge-dev"):
        raise SystemExit("Expected the knowledgeforge-dev IAM user. Check AWS_PROFILE and credentials.")
    import app
    # Test only the bundled sample, never the user's persistent documents.
    persistent = app.index
    app.index = chromadb.EphemeralClient().create_collection(
        "startup_" + uuid4().hex, embedding_function=None)
    try:
        app.app.state.smoke_test = True
        check_atlas(app.app)
    finally:
        app.app.state.smoke_test = False
        app.index = persistent
    uvicorn.run(app.app, host="127.0.0.1", port=int(os.getenv("PORT", "8001")))


def check_atlas(app):
    sample = Path(__file__).with_name("atlas.md").read_bytes()
    with TestClient(app) as client:
        check_response(client.post("/upload", files={"file": ("atlas.md", sample)}))
        reply = client.post("/chat", json={"question": "When does Atlas deploy?"})
        check_response(reply)
        data = reply.json()
        print(data["answer"])
        if "thursday" not in data["answer"].lower() or not any(
            s["file"] == "atlas.md" and f"[{i}]" in data["answer"]
            for i, s in enumerate(data["sources"], 1)
        ):
            raise SystemExit("Atlas check failed. Expected Thursday and an Atlas citation.")


if __name__ == "__main__":
    try:
        main()
    except (BotoCoreError, ClientError) as error:
        raise SystemExit(str(error)) from None
