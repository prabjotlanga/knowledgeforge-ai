from fastapi.testclient import TestClient

def test_demo(tmp_path, monkeypatch):
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    monkeypatch.setenv("INDEX_PATH", str(tmp_path))
    from app import app
    c = TestClient(app)
    assert c.post("/chat", json={"question":"Atlas"}).status_code == 400
    for _ in range(2):
        assert c.post("/upload", files={"file":("atlas.md",b"Atlas deploys Thursdays")}).json()["chunks"] == 1
    assert c.post("/chat",json={"question":"Atlas"}).json()["sources"][0]["file"] == "atlas.md"
    assert not c.post("/chat",json={"question":"bananas"}).json()["sources"]
