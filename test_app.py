import io
import json
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.setenv("INDEX_PATH", str(tmp_path))
    import chromadb

    import app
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
        "output":{"message":{"content":[{"text":"Atlas deploys on Thursday. [1]"}]}}}
    upload = client.post("/upload",files={"file":("guide.md",b"Atlas deploys on Thursday. " + b"x"*1173)})
    assert usage(upload)["nanoUSD"] == 2000
    response = client.post("/chat",json={"question":"When?"})
    assert response.json()["answer"] == "Atlas deploys on Thursday. [1]"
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
        "choices": [{"message": {"content": "Atlas deploys on Thursday. [1]"}}],
        "usage": {"prompt_tokens": 64, "completion_tokens": 5}}))
    monkeypatch.setattr(app.mantle.httpx, "post", post)
    client.post("/upload",files={"file":("atlas.md",b"Atlas deploys Thursdays")}).raise_for_status()
    client.post("/chat", json={"question":"bananas"}).raise_for_status()
    post.assert_not_called()
    res = client.post("/chat",json={"question":"When does Atlas deploy?"})
    assert res.json()["answer"] == "Atlas deploys on Thursday. [1]"
    assert usage(res) == dict(input=64, output=5, embedding=0, complete=True, nanoUSD=5980)
    assert post.call_args.args[0].endswith(".api.aws/v1/chat/completions")
    monkeypatch.setenv("AWS_PROFILE", "knowledgeforge")
    refresh = Mock(return_value=Mock(returncode=0, stdout="arn:aws:iam::123456789012:user/knowledgeforge-dev"))
    monkeypatch.setattr(app.mantle.subprocess, "run", refresh)
    denied = app.mantle.httpx.Response(401)
    post.side_effect = [denied, post.return_value]
    assert client.post("/chat",json={"question":"Atlas"}).status_code == 200
    refresh.assert_called_once()
    post.side_effect = None
    post.return_value = denied
    post.reset_mock()
    assert client.post("/chat",json={"question":"Atlas"}).status_code == 502
    assert post.call_count == 2
    refresh.return_value.stdout = "arn:aws:iam::123456789012:root"
    post.reset_mock()
    assert client.post("/chat",json={"question":"Atlas"}).status_code == 502
    assert post.call_count == 1
    post.side_effect = app.httpx.ReadTimeout("test timeout")
    assert client.post("/chat", json={"question":"Atlas"}).status_code == 504
    latest = client.get("/api/analytics?scope=errors").json()["recent"]
    assert latest[0]["category"] == "Timeout" and latest[0]["cost"] is None
    assert latest[1]["category"] == "Authentication"
    assert any(k == "inference_ms" and failed for k, _, _, failed in latest[0]["spans"])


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


def test_semantics_and_document_scope(client, monkeypatch):
    import app
    for name, text in [("garage rules.md", "Automobiles belong in the underground garage."),
                       ("receipt.md", "Parking a car costs twenty dollars."),
                       ("garden.md", "Plant tulips during autumn.")]:
        client.post("/upload", files={"file": (name, text.encode())}).raise_for_status()
    question = "Where can I park my car?"
    def ask(names):
        return client.post("/chat", json={"question": question, "documents": names})
    assert "garage rules.md" in {s["file"] for s in ask([]).json()["sources"]}
    monkeypatch.setattr(app, "model", app.mantle.MODEL)
    monkeypatch.setattr(app, "use_mantle", True)
    generate = Mock(return_value="Garage [1]")
    monkeypatch.setattr(app.mantle, "generate", generate)
    assert ask(["missing.md"]).status_code == 404
    assert ask(["garden.md"]*5).status_code == 422
    generate.assert_not_called()
    for names in [["garage rules.md"], ["garden.md", "garage rules.md"]]:
        result = ask(names).json()
        assert {s["file"] for s in result["sources"]} == set(names)
        assert {s["file"] for s in generate.call_args.args[1]} == set(names)


def test_migrate_legacy_index(client):
    import app
    app.index.upsert(ids=["old"], embeddings=[[0.0]*1024],
                     documents=["Automobiles belong in the underground garage."],
                     metadatas=[{"file":"old.md","page":3}])
    app.migrate_local_vectors(app.index)
    app.migrate_local_vectors(app.index)
    result = client.post("/chat", json={"question":"Where can I park my car?"})
    assert result.json()["sources"][0]["page"] == 3
    assert app.index.get()["ids"] == ["old"]


def test_analytics(client):
    import telemetry
    assert client.get("/api/analytics").json()["recent"] == []
    assert client.get("/api/analytics?days=2").status_code == 422
    client.post("/chat",json={"question":"sensitive question"})
    client.post("/upload",files={"file":("private.md",b"private document")})
    client.post("/chat",json={"question":"private document"})
    res = client.get("/api/analytics?days=7")
    data = res.json()
    assert len(data["series"]) == 7
    assert (data["chats"], data["uploads"], data["errors"]) == (2, 1, 1)
    assert data["hits"] == 1 and data["answers"] == 0 and data["cost"] == 0
    assert data["stages"]["search_ms"] is not None and data["p95"] > 0
    assert len(client.get("/api/analytics").json()["recent"]) == 3
    assert not telemetry.report("mantle", 1)["recent"]
    with telemetry.database() as db:
        dump = " ".join(db.iterdump())
    assert "private" not in dump and "sensitive" not in dump


def test_history_window(client, monkeypatch):
    import app
    import telemetry
    now = 1800000000
    monkeypatch.setattr(telemetry.time, "time", lambda: now)
    usage = app.Meter()
    usage.add("input", 10)
    usage.add("output", 15)
    usage.cited = True
    usage.passages = 2
    for age in [31, 4, 2, 0]:
        usage.trace_id = app.uuid4().hex
        now = 1800000000 - age * 86400
        telemetry.record("mantle", "chat", 200, 100, usage)
    for days, expected in [(1,1),(7,3),(30,3)]:
        data = telemetry.report("mantle", days)
        assert sum(b["input"] for b in data["series"]) == 10 * expected
        assert data["answers"] == data["cited"] == expected
        assert data["p95"] == 100
    with telemetry.database() as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 3


def test_analytics_excludes_smoke_and_survives_restart(client, monkeypatch):
    import app
    monkeypatch.setattr(app.app.state, "smoke_test", True, raising=False)
    client.post("/chat", json={"question": "startup"})
    assert client.get("/api/analytics").json()["recent"] == []
    app.app.state.smoke_test = False
    client.post("/chat", json={"question": "one user request"})
    with TestClient(app.app) as restarted:
        assert restarted.get("/api/analytics").json()["chats"] == 1
        assert restarted.get("/static/chart.umd.min.js").status_code == 200


def test_large_upload(client, monkeypatch):
    import app
    vectors = Mock(side_effect=lambda docs: [[1., 0.]] * len(docs))
    monkeypatch.setattr(app, "local_vectors", vectors)
    data = b" " * 2_000_000 + b"word " * 8000
    result = client.post("/upload", files={"file": ("large.txt", data)}).json()
    assert result["chunks"] > 40
    assert vectors.call_count == 2
    assert all(len(call.args[0]) <= 32 for call in vectors.call_args_list)
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 1)
    assert client.post("/upload", files={"file": ("big.txt", data)}).status_code == 413
    monkeypatch.setattr(app, "MAX_DOCUMENT_CHUNKS", 1)
    assert client.post("/upload", files={"file": ("long.md", b"x"*1001)}).status_code == 413
    assert client.get("/status").json()["files"] == ["large.txt"]


def test_failed_batch_cleanup(client, monkeypatch):
    import app
    monkeypatch.setattr(app, "local_vectors", Mock(side_effect=[
        [[1., 0.]] * 32, app.HTTPException(503, "embedding unavailable")]))
    result = client.post("/upload", files={"file": ("long.txt", b"x"*30000)})
    assert result.status_code == 503
    assert client.get("/status").json()["chunks"] == 0


def test_structure_and_bounds():
    from retrieval import split_page
    text = "## One\n" + "A sentence. " * 120 + "\n\n## Two\nNext topic."
    chunks = list(split_page(text))
    assert len(chunks) == 3
    assert all(c.startswith("## One\n") and c.endswith(".") for c in chunks[:2])
    assert sum(c.count("A sentence.") for c in chunks) == 120
    assert chunks[-1] == "## Two\nNext topic."
    assert max(map(len, split_page("## Header\n" + "x"*3000))) <= 1000


def test_bm25_fusion_and_codes(client):
    import app
    from retrieval import BM25, fuse
    assert fuse(["a", "b"], ["c", "b"])[0] == "b"
    for code in ("AC-120", "AC-102"):
        client.post("/upload", files={"file": (code+".md", f"{code} motor cover")}).raise_for_status()
    corpus = BM25(app.index)
    assert corpus.rank("AC-120", "AC-102.md") == []
    assert len(corpus.rank("AC-120", None)) == 1

    def ask(code):
        return client.post("/chat", json={"question": f"Describe {code}"}).json()["sources"]

    assert [s["file"] for s in ask("AC-120")] == ["AC-120.md"]
    assert not ask("AC-999")
    client.delete("/documents/AC-120.md").raise_for_status()
    assert not ask("AC-120")
    client.post("/upload", files={"file": ("new.md", "AC-120 new cover")}).raise_for_status()
    assert ask("AC-120")[0]["file"] == "new.md"


def test_reupload_replaces_only_identical_v1_revision(client):
    import app
    data = b"## Section\nAtlas release policy"
    key = app.hashlib.sha256(b"atlas.md"+data).hexdigest()
    app.index.upsert(ids=[key+"-0", key+"-1", "different-0"],
                     embeddings=[[0.0]*1024]*3, documents=["old"]*3,
                     metadatas=[{"file": "atlas.md", "page": 1}]*3)
    for _ in range(2):
        client.post("/upload", files={"file": ("atlas.md", data)}).raise_for_status()
    assert set(app.index.get()["ids"]) == {"different-0", f"v2-{key}-0"}


def test_rerank_pool_and_mentions(client, monkeypatch):
    import retrieval
    for name in ["one.md", "two.md"]:
        text = "\n".join(f"## Topic {i}\nAtlas policy {i}" for i in range(25))
        client.post("/upload", files={"file": (name, text)}).raise_for_status()
    scores = Mock(side_effect=lambda q, passages: list(range(len(passages))))
    monkeypatch.setattr(retrieval.reranker, "scores", scores)
    sources = client.post("/chat", json={"question": "Atlas", "documents": ["one.md", "two.md"]}).json()["sources"]
    pool = scores.call_args.args[1]
    assert len(pool) == 20 and len(sources) == 5
    assert [s["file"] for s in sources[:2]] == ["one.md", "two.md"]
    assert sources[1]["excerpt"] == pool[-1]


def test_trace_feedback_and_privacy(client):
    import telemetry
    client.post("/upload", files={"file": ("confidential.md", b"Secret Atlas content")}).raise_for_status()
    result = client.post("/chat", json={"question": "Atlas"})
    trace = result.headers["X-Trace-ID"]
    assert trace == result.json()["trace_id"]
    url = "/api/feedback/" + trace
    for rating in ["Helpful", "Unhelpful", "Wrong citation"]:
        client.put(url, json={"rating": rating}).raise_for_status()
    report = client.get("/api/analytics?scope=rated").json()
    assert report["feedback"] == {"Wrong citation": 1}
    assert report["matched"] == 1
    row = report["recent"][0]
    assert {s[0] for s in row["spans"]} >= {"embed_ms", "search_ms", "vector_ms", "bm25_ms", "fusion_ms", "rerank_ms"}
    assert all(0 <= start <= start+duration <= row["duration"] for _, start, duration, _ in row["spans"])
    assert client.put(url, json={"rating": "free text"}).status_code == 422
    assert client.put("/api/feedback/missing", json={"rating": "Slow"}).status_code == 404
    assert not telemetry.feedback("mantle", trace, "Helpful")
    client.put(url, json={"rating": None}).raise_for_status()
    assert client.get("/api/analytics?scope=rated").json()["matched"] == 0
    with telemetry.database() as db:
        dump = " ".join(db.iterdump())
    assert all(x not in dump for x in ("confidential", "Secret Atlas", "free text"))


def test_percentiles_errors_and_paging(client):
    import app
    import telemetry
    for n in range(1, 101):
        meter = app.Meter()
        meter.upstream = 429 if n == 1 else 200
        telemetry.record("offline", "chat", 502 if n == 1 else 200, n, meter)
    data = client.get("/api/analytics?page=2").json()
    assert (data["p50"], data["p95"], data["p99"]) == (50, 95, 99)
    assert (data["pages"], data["recent"][0]["duration"]) == (5, 80)
    assert data["categories"] == {"Throttling": 1}
    assert client.get("/api/analytics?scope=errors").json()["matched"] == 1
    assert client.get("/api/analytics?scope=invalid").status_code == 422


def test_old_analytics_migration(client):
    import time

    import telemetry
    with telemetry.database() as db:
        db.execute("""CREATE TABLE old AS SELECT ts,mode,action,status,duration,input,output,
            embedding,complete,cost,passages,cited,upstream,embed_ms,search_ms,inference_ms FROM events""")
        db.execute("DROP TABLE events")
        db.execute("ALTER TABLE old RENAME TO events")
        db.execute("INSERT INTO events VALUES (?, 'offline','chat',200,7,1,2,0,1,NULL,1,NULL,NULL,2,3,NULL)", (int(time.time()),))
    client.post("/chat", json={"question":"Atlas"})
    data = client.get("/api/analytics").json()
    assert data["chats"] == 2 and data["unpriced"] == 1
    assert data["recent"][1]["spans"] == [] and data["stages"]["search_ms"] == 3


def test_mantle_trace_and_failure(client, monkeypatch):
    import app
    monkeypatch.setattr(app, "model", app.mantle.MODEL)
    monkeypatch.setattr(app, "use_mantle", True)
    client.post("/upload", files={"file": ("atlas.md", b"Atlas deploys Thursday")})
    def generate(question, context, meter):
        meter.add("input", 100)
        meter.add("output", 20)
        return "Atlas deploys on Thursday. [1]"
    monkeypatch.setattr(app.mantle, "generate", generate)
    client.post("/chat", json={"question": "Atlas"}).raise_for_status()
    report = client.get("/api/analytics").json()
    assert report["cost"] == 13000
    assert {"inference_ms", "prompt_ms", "citation_ms"} <= set(report["stages"])
    monkeypatch.setattr(app.mantle, "generate", Mock(side_effect=app.HTTPException(502, "hidden")))
    assert client.post("/chat", json={"question": "Atlas"}).status_code == 502
    assert client.get("/api/analytics").json()["categories"] == {"Model request": 1}


def test_local_storage_only(client, monkeypatch, tmp_path):
    from chromadb.api.rust import RustBindingsAPI

    import app
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")
    store = app.local_store(str(tmp_path / "isolated"))
    assert isinstance(store._server, RustBindingsAPI)
    assert store.get_settings().is_persistent
    assert not store.get_settings().anonymized_telemetry
    assert app.index._embedding_function is None
    assert client.post("/chat", json={"question": "Atlas", "embedding_function": "custom"}).status_code == 422
    result = client.post("/upload", files={"file": ("a.txt", b"Atlas")}, data={"model": "custom"})
    assert result.status_code == 400 and app.index.count() == 0


def test_unverified_encoder_rejected(monkeypatch, tmp_path):
    import app
    fake = Mock(DOWNLOAD_PATH=tmp_path, EXTRACTED_FOLDER_NAME="onnx")
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx/model.onnx").write_bytes(b"invalid cache")
    monkeypatch.setattr(app, "ONNXMiniLM_L6_V2", lambda: fake)
    with pytest.raises(app.HTTPException) as error:
        app.encoder.__wrapped__()
    assert error.value.status_code == 503
    fake.assert_not_called()


@pytest.mark.parametrize("name,data,status", [
    ("bad.exe", b"text", 415), ("notes.txt", b"a\0b", 400), ("a.md", b"\xff", 400),
    ("bad.pdf", b"plain", 400), ("bad.pdf", b"%PDF-broken", 400),
    ("bad.md", b"%PDF-test", 400), ("../a.txt", b"text", 400),
    ("a"*252+".txt", b"text", 400), ("a\u202etxt.md", b"text", 400),
])
def test_invalid_documents(client, name, data, status):
    assert client.post("/upload", files={"file": (name, data)}).status_code == status
    assert not client.get("/status").json()["files"]


def test_stream_budget_and_single_file(client, monkeypatch):
    import app
    monkeypatch.setattr(app, "MAX_UPLOAD_MB", 1)
    headers = {"Content-Type": "multipart/form-data; boundary=example"}
    stream = iter([b"--example\r\n", b"x"*1_100_000])
    assert client.post("/upload", content=stream, headers=headers).status_code == 413
    files = [("file", ("a.md", b"one")), ("file", ("b.md", b"two"))]
    assert client.post("/upload", files=files).status_code == 400
    assert app.index.count() == 0


def test_pdf_limits_and_page_numbers(client, monkeypatch):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    import upload_guard
    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 200 Td (Atlas deploys Thursdays) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    def send():
        out = io.BytesIO()
        writer.write(out)
        return client.post("/upload", files={"file": ("guide.pdf", out.getvalue())})
    with monkeypatch.context() as m:
        m.setattr(upload_guard, "MAX_PAGES", 1)
        assert send().status_code == 413
    with monkeypatch.context() as m:
        m.setattr(upload_guard, "MAX_TEXT", 5)
        assert send().status_code == 413
    with monkeypatch.context() as m:
        m.setattr(upload_guard.subprocess, "run", Mock(side_effect=upload_guard.subprocess.TimeoutExpired("pdf",30)))
        assert send().status_code == 413
    assert not client.get("/status").json()["files"]
    assert send().status_code == 200
    assert client.post("/chat", json={"question":"Atlas"}).json()["sources"][0]["page"] == 2
    writer.encrypt("test-only")
    assert send().status_code == 400


def test_upload_capacity(client):
    import app
    with app.upload_slots, app.upload_slots:
        assert client.post("/upload", files={"file": ("a.txt", b"Atlas")}).status_code == 429
    assert client.post("/upload", files={"file": ("a.txt", b"Atlas")}).status_code == 200


def test_patch_notification(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    audit = Path(__file__).parent / ".github" / "audit.py"
    report = tmp_path / "scan.json"
    issue = {"id": "PYSEC-2026-311", "fix_versions": []}
    for fixes, expected in [([], 0), (["99.0.0"], 1)]:
        issue["fix_versions"] = fixes
        report.write_text(json.dumps({"dependencies": [
            {"name": "chromadb", "version": "1.5.9", "vulns": [issue]}]}))
        result = subprocess.run([sys.executable, str(audit), str(report)], check=False,
                                text=True, capture_output=True)
        assert result.returncode == expected
        assert ("fixed in 99.0.0" in result.stdout) == bool(fixes)


@pytest.mark.parametrize("draft,expected", [
    ("Atlas deploys on Thursdays. [1]", "supported"),
    ("Atlas deploys on Fridays. [1]", "abstained"),
    ("Atlas does not deploy on Thursdays. [1]", "abstained"),
    ("Atlas deploys on Thursdays and is free [1]", "abstained"),
    ("Atlas deploys on Thursdays. [2]", "abstained"),
    ("Atlas deploys on Thursdays. [3]", "abstained"),
    ("Atlas deploys on Thursdays.", "abstained"),
    ("Atlas deploys on Thursdays [1]. Atlas costs $99 [1].", "partial"),
    ("Atlas deploys on Thursdays [1]\nAtlas costs $99", "partial"),
])
def test_claim_support(draft, expected):
    import evidence
    passages = [{"excerpt": "The Atlas service deploys on Thursdays."},
                {"excerpt": "The garden grows tulips."}]
    answer, status = evidence.verify(draft, passages)
    assert status == expected and "$99" not in answer
    if status == "abstained":
        assert answer == evidence.ABSTAIN


def test_chat_context_and_scope(client, monkeypatch):
    import app
    import telemetry
    for file, doc in [("atlas.md", "Atlas deploys on Thursdays. The release captain approves rollbacks."),
                      ("orion.md", "Orion ships on Tuesdays.")]:
        client.post("/upload", files={"file": (file, doc)}).raise_for_status()
    monkeypatch.setattr(app, "model", app.mantle.MODEL)
    monkeypatch.setattr(app, "use_mantle", True)
    generate = Mock(side_effect=["Atlas deploys on Thursdays [1]", "The release captain approves rollbacks [1]",
                                 "Orion ships on Tuesdays [1]"])
    monkeypatch.setattr(app.mantle, "generate", generate)
    first = client.post("/chat", json={"documents": ["atlas.md"], "question": "When does Atlas deploy?"}).json()
    token = first["chat_id"]
    assert token and token != first["trace_id"] and not first["context_used"]
    follow = client.post("/chat", json={"chat_id": token, "question": "Who approves its rollback?"}).json()
    assert follow["context_used"] and follow["verification"] == "supported"
    assert {s["file"] for s in follow["sources"]} == {"atlas.md"}
    assert "Atlas" in generate.call_args.args[0]
    changed = client.post("/chat", json={"chat_id": token, "question": "When does it ship?",
                                          "documents": ["orion.md"]}).json()
    assert not changed["context_used"] and "Atlas" not in generate.call_args.args[0]
    assert {s["file"] for s in changed["sources"]} == {"orion.md"}
    with telemetry.database() as db:
        dump = " ".join(db.iterdump())
    assert token not in dump and "Atlas" not in dump
    assert {"context_ms", "verify_ms"} <= set(client.get("/api/analytics").json()["stages"])


def test_expiry_and_bounded_memory(monkeypatch):
    import conversation as memory
    memory.invalidate()
    monkeypatch.setattr(memory, "TTL", 10)
    clock = Mock(return_value=10)
    monkeypatch.setattr(memory, "time", Mock(monotonic=clock))
    token = None
    for i in range(6):
        ctx = memory.begin(token, "What about it?", [])
        token = memory.remember(ctx, str(i), "response")
    assert len(memory.begin(token, "Explain it", []).turns) == 3
    assert not memory.begin(token, "Where is Paris?", []).turns
    clock.return_value = 21
    with pytest.raises(memory.HTTPException) as error:
        memory.begin(token, "What about it?", [])
    assert error.value.status_code == 409


def test_reset_disable_and_edit_invalidate_memory(client):
    for name in ["atlas.md", "other.md"]:
        client.post("/upload", files={"file": (name, "Atlas deploys Thursdays")}).raise_for_status()
    def ask(**extra):
        return client.post("/chat", json={"question": "Atlas", **extra})
    assert ask(memory=False).json()["chat_id"] is None
    one, two = ask().json()["chat_id"], ask().json()["chat_id"]
    assert one and two and one != two
    client.post("/chat/reset", json={"chat_id": one}).raise_for_status()
    assert ask(chat_id=one).status_code == 409
    assert ask(chat_id=two).status_code == 200
    client.delete("/documents/atlas.md").raise_for_status()
    assert ask(chat_id=two).status_code == 409


def test_evidence_failure_withholds_draft(client, monkeypatch):
    import app
    monkeypatch.setattr(app, "model", app.mantle.MODEL)
    monkeypatch.setattr(app, "use_mantle", True)
    client.post("/upload", files={"file": ("atlas.md", "Atlas deploys Thursdays")}).raise_for_status()
    monkeypatch.setattr(app.mantle, "generate", Mock(return_value="Unverified statement [1]"))
    monkeypatch.setattr(app.evidence, "supported", Mock(side_effect=ValueError("cache failed")))
    response = client.post("/chat", json={"question": "Atlas"})
    assert response.status_code == 503 and "Unverified statement" not in response.text


def sample_quality():
    import quality
    report = quality.reference()
    for suite in report.values():
        for row in suite["results"]:
            row["before"] = row["rank"]
        suite["negatives"] = suite["false_hits"] + ["unused"]*(suite["negative_queries"]-len(suite["false_hits"]))
    report["decisions"] = [True]*4+[False]*6
    return report


def test_quality_history_isolated(client):
    import quality
    import telemetry
    assert client.get("/api/quality").json()["runs"] == []
    report = sample_quality()
    report["development"]["hits_at_4"] -= 1
    quality.save(report)
    quality.save(sample_quality())
    data = client.get("/api/quality").json()
    new, old = data["runs"]
    assert old["development"]["regressed"] and not old["holdout"]["regressed"]
    assert not new["development"]["regressed"]
    assert new["development"]["results"][0] == [data["reference"]["development"]["results"][0]["rank"]] * 2
    assert client.get("/api/analytics").json()["recent"] == []
    assert client.get("/status").json()["chunks"] == 0
    with telemetry.database() as db:
        assert "Atlas" not in " ".join(db.iterdump())


def test_quality_single_run(client, monkeypatch):
    from threading import Event

    import quality
    entered, release = Event(), Event()
    def run():
        entered.set()
        release.wait(5)
        return sample_quality()
    monkeypatch.setattr(quality, "execute", run)
    assert client.post("/api/quality").status_code == 403
    headers = {"X-KnowledgeForge": "evaluate"}
    with monkeypatch.context() as m:
        real = quality.Thread
        jobs = []
        def thread(**kwargs):
            jobs.append(real(**kwargs))
            return jobs[-1]
        m.setattr(quality, "Thread", thread)
        try:
            assert client.post("/api/quality", headers=headers).status_code == 202
            assert entered.wait(2)
            assert client.get("/api/quality").json()["running"]
            assert client.post("/api/quality", headers=headers).status_code == 409
        finally:
            release.set()
            jobs[0].join(5)
    result = client.get("/api/quality").json()
    assert not result["running"] and len(result["runs"]) == 1


def test_quality_failure_and_recovery(client, monkeypatch):
    import quality
    monkeypatch.setattr(quality, "execute", Mock(side_effect=ValueError("private detail")))
    quality.worker()
    data = client.get("/api/quality").json()
    assert not data["running"] and "failed" in data["error"] and "private detail" not in data["error"]
    monkeypatch.setattr(quality, "execute", sample_quality)
    quality.worker()
    assert client.get("/api/quality").json()["error"] is None


def test_quality_worker_drops_cloud_and_index(monkeypatch):
    import quality
    monkeypatch.setenv("AWS_PROFILE", "test")
    monkeypatch.setenv("BEDROCK_MODEL_ID", "test")
    monkeypatch.setenv("INDEX_PATH", "private")
    run = Mock(return_value=Mock(stdout='{}'))
    monkeypatch.setattr(quality.subprocess, "run", run)
    quality.execute()
    env = run.call_args.kwargs["env"]
    assert not set(env).intersection({"AWS_PROFILE","BEDROCK_MODEL_ID","INDEX_PATH"})
    assert env["AWS_EC2_METADATA_DISABLED"] == "true"


def test_rerank_comparison(client, monkeypatch):
    import app
    import retrieval
    observed = []
    monkeypatch.setattr(app.app.state, "observe_ranking", observed.extend, raising=False)
    client.post("/upload", files={"file": ("guide.md", "## Atlas\nAtlas release\n## Orion\nOrion release")})
    monkeypatch.setattr(retrieval.reranker, "scores", lambda q, passages: [1., 2.])
    result = client.post("/chat", json={"question": "Atlas release"}).json()
    assert len(observed)==2 and result["sources"] == observed[::-1]


def test_verifier_dashboard_fixtures():
    import evidence
    import quality
    for passage, claim, expected in json.loads((quality.DATA / "claims.json").read_text()):
        _, status = evidence.verify(claim, [{"excerpt": passage}])
        assert (status == "supported") == expected, claim


def test_quality_history_limit(client, monkeypatch):
    import quality
    for _ in range(31):
        quality.save(sample_quality())
    runs = client.get("/api/quality").json()["runs"]
    assert len(runs) == 30 and runs[0]["id"] == 31 and runs[-1]["id"] == 2
    monkeypatch.setattr(quality, "dataset", lambda: "different")
    assert client.get("/api/quality").json()["runs"] == []



def test_citation_punctuation_consistency():
    import evidence
    sources = [{"excerpt": "The release captain approves the rollback."}]
    for suffix in (" [1]", " [1].", ". [1]"):
        assert evidence.verify("Rollback requires the release captain's approval" + suffix,
                               sources)[1] == "supported"
