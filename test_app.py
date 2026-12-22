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


def test_mantle_local_search(client, monkeypatch):
    import app
    monkeypatch.setattr(app, "model", app.mantle.MODEL)
    monkeypatch.setattr(app, "use_mantle", True)
    session = Mock()
    monkeypatch.setattr(app.mantle.boto3, "Session", session)
    from botocore.credentials import Credentials
    session.return_value.get_credentials.return_value = Credentials("test", "test")
    post = Mock(return_value=app.mantle.httpx.Response(200, json={
        "choices": [{"message": {"content": "Thursday [1]"}}],
        "usage": {"prompt_tokens": 64, "completion_tokens": 5}}))
    monkeypatch.setattr(app.mantle.httpx, "post", post)
    client.post("/upload",files={"file":("atlas.md",b"Atlas deploys Thursdays")}).raise_for_status()
    client.post("/chat", json={"question":"bananas"}).raise_for_status()
    post.assert_not_called()
    res = client.post("/chat",json={"question":"When does Atlas deploy?"})
    assert res.json()["answer"] == "Thursday [1]"
    assert usage(res) == dict(input=64, output=5, embedding=0, complete=True, nanoUSD=None)
    assert post.call_args.args[0].endswith(".api.aws/v1/chat/completions")
    post.return_value = app.mantle.httpx.Response(401)
    assert client.post("/chat",json={"question":"Atlas"}).status_code == 502


def test_document_removal(client):
    name = "guide #1.md"
    for filename, data in [(name, b"zebra " * 200), (name, b"zebra revision"),
                           ("other.md", b"lemur")]:
        client.post("/upload", files={"file": (filename, data)}).raise_for_status()
    assert client.get("/status").json()["chunks"] == 4
    assert client.delete("/documents").status_code == 400
    assert client.delete("/documents/guide%20%231.md").json()["files"] == ["other.md"]
    assert client.delete("/documents/guide%20%231.md").status_code == 404
    assert client.get("/status").json()["chunks"] == 1
    assert not client.post("/chat", json={"question": "zebra"}).json()["sources"]
    assert client.post("/chat", json={"question": "lemur"}).json()["sources"]
    client.post("/upload", files={"file": ("second.md", b"otter")}).raise_for_status()
    for _ in range(2):
        state = client.delete("/documents?confirm=true").json()
        assert state["files"] == [] and state["chunks"] == 0
    assert client.post("/chat", json={"question": "lemur"}).status_code == 400
    assert client.post("/upload", files={"file": (name, b"zebra")}).json()["chunks"] == 1


def test_launcher_keeps_cleared_index_empty(client, monkeypatch):
    import app
    import start_bedrock as launcher
    persistent = app.index
    sts = Mock()
    sts.get_caller_identity.return_value = {"Arn": "arn:aws:iam::123456789012:user/knowledgeforge-dev"}
    monkeypatch.setattr(launcher.boto3, "client", lambda *a, **kw: sts)
    def check_sample(application):
        assert app.index is not persistent
        client.post("/upload", files={"file": ("atlas.md", b"Atlas")}).raise_for_status()
        assert app.index.count() == 1
    monkeypatch.setattr(launcher, "check_atlas", check_sample)
    monkeypatch.setattr(launcher.uvicorn, "run", Mock())
    launcher.main()
    assert app.index is persistent and persistent.count() == 0
