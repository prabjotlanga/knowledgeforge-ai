import json
import io
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from botocore.exceptions import ClientError


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.setenv("INDEX_PATH", str(tmp_path))
    import app
    import chromadb
    db = chromadb.EphemeralClient()
    monkeypatch.setattr(app, "index", db.create_collection(tmp_path.name[:40], embedding_function=None))
    with TestClient(app.app) as c:
        yield c


def usage(response):
    return json.loads(response.headers["X-Usage"])


def test_demo(client):
    c = client
    assert c.post("/chat", json={"question":"Atlas"}).status_code == 400
    for _ in range(2):
        response = c.post("/upload", files={"file":("atlas.md",b"Atlas deploys Thursdays")})
        assert response.json()["chunks"] == 1
        assert usage(response)["nanoUSD"] == 0
    assert c.post("/chat",json={"question":"Atlas"}).json()["sources"][0]["file"] == "atlas.md"
    assert not c.post("/chat",json={"question":"bananas"}).json()["sources"]


def test_bedrock_meter(client, monkeypatch):
    import app
    runtime = Mock()
    monkeypatch.setattr(app, "model", "us.amazon.nova-lite-v1:0")
    monkeypatch.setattr(app, "runtime", runtime, raising=False)
    runtime.invoke_model.side_effect = lambda **kw: {"body": io.BytesIO(
        b'{"embedding":[1.0,0.0],"inputTextTokenCount":50}')}
    runtime.converse.return_value = {"usage":{"inputTokens":2000,"outputTokens":500},
        "output":{"message":{"content":[{"text":"Thursday [1]"}]}}}
    upload = client.post("/upload",files={"file":("guide.md",b"x"*1200)})
    assert usage(upload)["nanoUSD"] == 2000
    response = client.post("/chat",json={"question":"When?"})
    assert response.json()["answer"] == "Thursday [1]"
    assert usage(response) == dict(input=2000,output=500,embedding=50,complete=True,nanoUSD=241000)
    del runtime.converse.return_value["usage"]
    assert usage(client.post("/chat",json={"question":"When?"}))["nanoUSD"] is None
    runtime.converse.side_effect = ClientError({"Error":{"Code":"AccessDeniedException"}},"Converse")
    error = client.post("/chat", json={"question":"When?"})
    assert error.status_code == 502 and not usage(error)["complete"]
