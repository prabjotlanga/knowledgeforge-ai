import asyncio
import hashlib
import json
import os
import re
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal
from uuid import uuid4

import boto3
import chromadb
import httpx
from botocore.exceptions import BotoCoreError, ClientError
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

import conversation
import evidence
import mantle
import quality
import retrieval
import telemetry
import upload_guard


@asynccontextmanager
async def lifespan(_app):
    if not model or use_mantle:
        migrate_local_vectors(index)
    yield


app = FastAPI(lifespan=lifespan)
app.include_router(quality.router)
app.mount("/static", StaticFiles(directory=Path(__file__).with_name("static")), name="static")
upload_slots = BoundedSemaphore(2)
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_DOCUMENT_CHUNKS = int(os.getenv("MAX_DOCUMENT_CHUNKS", "4000"))
if min(MAX_UPLOAD_MB, MAX_DOCUMENT_CHUNKS) < 1:
    raise ValueError("Upload limits must be positive integers")

model = os.getenv("BEDROCK_MODEL_ID")
use_mantle = model == mantle.MODEL
collection = "mantle_local_words" if use_mantle else ("titan_v2" if model else "offline_demo")
def local_store(path):
    settings = chromadb.config.Settings(
        chroma_api_impl="chromadb.api.rust.RustBindingsAPI", anonymized_telemetry=False)
    return chromadb.PersistentClient(path=path, settings=settings)


db = local_store(os.getenv("INDEX_PATH", ".data"))
index = db.get_or_create_collection(collection,
                                    embedding_function=None)
if model and not use_mantle:
    runtime = boto3.client("bedrock-runtime", region_name=os.getenv("AWS_REGION", "us-east-1"))


NOVA_IDS = {"us.amazon.nova-lite-v1:0", "amazon.nova-lite-v1:0"}


class Meter:
    def __init__(self):
        self.started = time.perf_counter()
        self.trace_id = uuid4().hex
        self.model = model or "Local MiniLM"
        self.spans = []
        self.failed_stage = self.error = None
        self.tokens = {"input": 0, "output": 0, "embedding": 0}
        self.complete = True
        self.times = {}
        self.passages = self.cited = self.upstream = None

    def add(self, kind, count):
        if count is None:
            self.complete = False
        else:
            self.tokens[kind] += count

    def report(self):
        # Integer nanodollars per token at standard US on-demand rates.
        t = self.tokens
        cost = 60*t["input"] + 240*t["output"] + 20*t["embedding"]
        priced = self.complete and (not model or model in NOVA_IDS)
        if use_mantle:
            cost = 70*t["input"] + 300*t["output"]
            priced = self.complete
        return {**t, "complete": self.complete, "nanoUSD": cost if priced else None}


@app.middleware("http")
async def meter_requests(request: Request, call_next):
    request.state.meter = Meter()
    started = request.state.meter.started
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
    finally:
        path = request.url.path
        if (request.method == "POST" and path in {"/chat", "/upload"}
                and not getattr(app.state, "smoke_test", False)):
            if status_code >= 500:
                request.state.meter.complete = False
            await asyncio.to_thread(telemetry.record, analytics_mode(), path[1:], status_code,
                                    (time.perf_counter() - started) * 1000, request.state.meter)
    response.headers["X-Trace-ID"] = request.state.meter.trace_id
    response.headers["X-Usage"] = json.dumps(request.state.meter.report())
    return response


@app.exception_handler(BotoCoreError)
@app.exception_handler(ClientError)
async def bedrock_error(request: Request, exc):
    request.state.meter.complete = False
    code = exc.response["Error"]["Code"] if isinstance(exc, ClientError) else type(exc).__name__
    request.state.meter.error = {
        "ThrottlingException": "Throttling", "AccessDeniedException": "Access denied",
        "ReadTimeoutError": "Timeout", "ConnectTimeoutError": "Timeout",
        "ModelTimeoutException": "Timeout", "EndpointConnectionError": "Network",
    }.get(code, "Authentication" if any(k in code for k in ("Token", "Credential", "Login", "Signature")) else "Model request")
    if code == "ThrottlingException":
        return JSONResponse({"detail": "Bedrock throttled this request. Retry later or check model quotas."}, status_code=502)
    if isinstance(exc, ClientError) and "account is currently being verified" in str(exc):
        return JSONResponse({"detail": "AWS account verification is pending. Try again later."}, status_code=502)
    return JSONResponse({"detail": f"Bedrock request failed ({code}). Check AWS login and model access."}, status_code=502)


def embed(text, meter):
    if model and not use_mantle:
        result = runtime.invoke_model(
            modelId="amazon.titan-embed-text-v2:0",
            body=json.dumps({"inputText": text, "normalize": True}),
            contentType="application/json")
        data = json.load(result["body"])
        meter.add("embedding", data.get("inputTextTokenCount"))
        return data["embedding"]
    return local_vectors([text])[0]


@lru_cache(maxsize=1)
def encoder():
    model = ONNXMiniLM_L6_V2()
    model._download_model_if_not_exists()
    directory = model.DOWNLOAD_PATH / model.EXTRACTED_FOLDER_NAME
    for filename, expected in (
        ("model.onnx", "4f148ba8ae9c2c7fbee4af2b132db8d06c6a6545b47fc83bbb98c3d22b8393e6"),
        ("tokenizer.json", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0"),
    ):
        with (directory / filename).open("rb") as asset:
            if hashlib.file_digest(asset, "sha256").hexdigest() != expected:
                raise HTTPException(503, "MiniLM cache integrity check failed.")
    return model


def local_vectors(texts):
    # Preserve the existing Chroma width. Squared L2 ranks unit vectors
    # by 85% semantic cosine similarity and 15% hashed word similarity.
    dense = encoder()(texts)
    vectors = []
    for text, semantic in zip(texts, dense):
        words = [0.0] * 640
        for word in re.findall(r"\w+", text.casefold()):
            words[int(hashlib.sha256(word.encode()).hexdigest(), 16) % len(words)] += 1
        norm = sum(x*x for x in words)**0.5 or 1
        vectors.append((semantic * 0.85**0.5).tolist() + [x * 0.15**0.5 / norm for x in words])
    return vectors


VECTOR_VERSION = "minilm-hybrid-v1"


def migrate_local_vectors(store):
    # Unmarked chunks came from the legacy word-only index. Keep IDs,
    # text and page references, and resume safely after interruption.
    snapshot = store.get(include=["metadatas"])
    pending = [key for key, meta in zip(snapshot["ids"], snapshot["metadatas"])
               if meta.get("encoder") != VECTOR_VERSION]
    for start in range(0, len(pending), 32):
        batch = store.get(ids=pending[start:start+32], include=["documents", "metadatas"])
        store.update(ids=batch["ids"], embeddings=local_vectors(batch["documents"]),
                     metadatas=[dict(m, encoder=VECTOR_VERSION) for m in batch["metadatas"]])


@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))


def analytics_mode():
    return "mantle" if use_mantle else ("runtime" if model else "offline")


@app.get("/api/analytics")
def analytics(days: Literal["1", "7", "30"] = "1",
              scope: Literal["all", "chat", "upload", "errors", "rated"] = "all", page: int = 1):
    return telemetry.report(analytics_mode(), int(days), scope, max(1, page))


class Rating(BaseModel):
    rating: Literal["Helpful", "Incorrect", "Incomplete", "Wrong citation", "Irrelevant", "Unsupported", "Slow", "Unhelpful"] | None


@app.put("/api/feedback/{trace_id}")
def rate(trace_id: str, body: Rating):
    if not telemetry.feedback(analytics_mode(), trace_id, body.rating):
        raise HTTPException(404, "Chat request unavailable or expired.")
    return {"rating": body.rating}


@app.get("/status")
def status():
    metadata = index.get(include=["metadatas"])["metadatas"]
    return {"mode": model or "Offline · matching excerpts only", "model": model,
            "max_upload_mb": MAX_UPLOAD_MB, "max_document_chunks": MAX_DOCUMENT_CHUNKS,
            "files": sorted({item["file"] for item in metadata}), "chunks": len(metadata)}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    # Each sidebar entry groups all indexed revisions of a filename.
    where = {"file": filename}
    if not index.get(where=where, limit=1, include=[])["ids"]:
        raise HTTPException(404, "Document already removed. Refresh the page.")
    with retrieval.lock:
        index.delete(where=where)
        retrieval.invalidate()
        conversation.invalidate()
    return status()


@app.delete("/documents")
def clear_documents(confirm: bool = False):
    if not confirm:
        raise HTTPException(400, "Confirm clearing this document index.")
    # Every uploaded chunk has a positive page number. Keep the collection
    # itself so the running server can accept new uploads immediately.
    with retrieval.lock:
        index.delete(where={"page": {"$gte": 1}})
        retrieval.invalidate()
        conversation.invalidate()
    return status()


@app.post("/upload", openapi_extra={"requestBody": {"required": True, "content": {
    "multipart/form-data": {"schema": {"type": "object", "required": ["file"],
    "properties": {"file": {"type": "string", "format": "binary"}}}}}}})
async def upload(request: Request):
    limit = MAX_UPLOAD_MB * 1_000_000
    if not upload_slots.acquire(blocking=False):
        raise HTTPException(429, "Two uploads are already running. Try again shortly.")
    try:
        file = await upload_guard.read_upload(request, limit)
        try:
            return await run_in_threadpool(index_upload, file, request, limit)
        finally:
            await file.close()
    finally:
        upload_slots.release()


def index_upload(file: UploadFile, request: Request, limit: int):
    name = upload_guard.validate(file)
    if file.size is not None and file.size > limit:
        raise HTTPException(413, f"Maximum file size is {MAX_UPLOAD_MB} MB")
    digest = hashlib.sha256(name.encode())
    while block := file.file.read(1_000_000):
        if file.file.tell() > limit:
            raise HTTPException(413, f"Maximum file size is {MAX_UPLOAD_MB} MB")
        digest.update(block)
    file.file.seek(0)
    with telemetry.stage(request.state.meter, "parse_ms"):
        chunks = []
        try:
            pages = upload_guard.pages(file, name)
            for page, text in enumerate(pages, 1):
                passages = (retrieval.split_page(text) if not model or use_mantle else
                            (text[i:i+1000].strip() for i in range(0, len(text), 850)))
                for chunk in passages:
                    if chunk:
                        chunks.append((page, chunk))
                        if len(chunks) > MAX_DOCUMENT_CHUNKS:
                            raise HTTPException(413, f"Document exceeds {MAX_DOCUMENT_CHUNKS:,} text chunks. Split it into smaller files.")
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(400, "Use a readable PDF or UTF-8 Markdown/text file")
        if not chunks:
            raise HTTPException(400, "Use a document with selectable text")

    key = digest.hexdigest()
    local = not model or use_mantle
    # Stage new boundaries separately so a failed re-upload preserves v1 passages.
    prefix = f"v2-{key}" if local else key
    with telemetry.stage(request.state.meter, "index_ms"):
        with retrieval.lock:
            retrieval.invalidate()
            conversation.invalidate()
            existing = set(index.get(where={"file": name}, include=[])["ids"])
            added = []
            try:
                for start in range(0, len(chunks), 32):
                    batch = chunks[start:start+32]
                    docs = [text for _, text in batch]
                    ids = [f"{prefix}-{start+i}" for i in range(len(batch))]
                    vectors = local_vectors(docs) if local else [embed(t, request.state.meter) for t in docs]
                    index.upsert(ids=ids, documents=docs, embeddings=vectors,
                                 metadatas=[{"file": name, "page": page,
                                             "encoder": VECTOR_VERSION if local else "titan"} for page, _ in batch])
                    added.extend(i for i in ids if i not in existing)
            except Exception:
                # Keep previously indexed copies if a later batch fails.
                for start in range(0, len(added), 32):
                    index.delete(ids=added[start:start+32])
                raise
            if local:
                legacy = [i for i in existing if i.startswith(key + "-")]
                for start in range(0, len(legacy), 32):
                    index.delete(ids=legacy[start:start+32])
    return status()


class Question(BaseModel, extra="forbid"):
    memory: bool = True
    chat_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{32}$")
    documents: list[str] = Field(default_factory=list, max_length=4)
    question: str = Field(min_length=1, max_length=1500)


@app.post("/chat/reset")
def reset_chat(body: dict[str, str]):
    conversation.forget(body.get("chat_id"))
    return {"reset": True}


@app.post("/chat")
def chat(body: Question, request: Request):
    if not body.memory and body.chat_id:
        raise HTTPException(400, "Disable history by omitting the chat ID.")
    if not index.count():
        raise HTTPException(400, "Upload a document first.")
    names = list(dict.fromkeys(body.documents))
    meter = request.state.meter
    with telemetry.stage(meter, "context_ms"):
        ctx = conversation.begin(body.chat_id, body.question, names)
        names = list(ctx.names)
        query, prompt = ctx.resolve(body.question)
    if names and not set(names).issubset(status()["files"]):
        raise HTTPException(404, "A selected document is missing. Refresh and select it again.")
    with telemetry.stage(meter, "embed_ms"):
        vector = embed(query, meter)
    with telemetry.stage(meter, "search_ms"):
        if not model or use_mantle:
            try:
                sources = retrieval.search(index, query, vector, names, meter,
                                           observe=getattr(request.app.state, "observe_ranking", None))
            except (httpx.HTTPError, OSError, ValueError) as exc:
                raise HTTPException(503, "Local search unavailable. Check the reranker download and cache.") from exc
        else:
            # Reserve one position per mention before filling remaining slots by distance.
            groups = []
            for name in names or [None]:
                hits = index.query(query_embeddings=[vector], n_results=min(4, index.count()),
                                   where={"file": name} if name else None)
                group = [(d, dict(meta, excerpt=text)) for meta, text, d in zip(
                    hits["metadatas"][0], hits["documents"][0], hits["distances"][0])]
                if group:
                    groups.append(group)
            ranked = [g[0] for g in groups]
            ranked.extend(sorted([pair for g in groups for pair in g[1:]], key=lambda pair: pair[0]))
            sources = [source for _, source in ranked[:4]]
    meter.passages = len(sources)
    answer = "Matching passages" if sources else "No matching passages."
    verification = "no_matches" if not sources else "search_only"
    if model and sources:
        with telemetry.stage(meter, "prompt_ms"):
            context = [{"id": i, "file": s["file"], "text": s["excerpt"]} for i,s in enumerate(sources,1)]
        with telemetry.stage(meter, "inference_ms"):
            if use_mantle:
                answer = mantle.generate(prompt, context, request.state.meter)
            else:
                response = runtime.converse(modelId=model,
                    system=[{"text": evidence.INSTRUCTIONS}],
                    messages=[{"role":"user","content":[{"text":json.dumps(
                        {"question": prompt, "evidence": context})}]}],
                    inferenceConfig={"maxTokens":500})
                usage = response.get("usage") or {}
                for kind in ("input", "output"):
                    request.state.meter.add(kind, usage.get(kind + "Tokens"))
                answer = "".join(b.get("text","") for b in response["output"]["message"]["content"])
        with telemetry.stage(meter, "citation_ms"):
            ids = re.findall(r"\[(\d+)\]", answer)
            meter.cited = bool(ids) and all(1 <= int(i) <= len(sources) for i in ids)
        with telemetry.stage(meter, "verify_ms"):
            try:
                answer, verification = evidence.verify(answer, sources)
            except Exception as exc:
                meter.error = "Evidence verification"
                raise HTTPException(503, "Evidence check unavailable. Answer withheld.") from exc
    chat_id = body.chat_id
    if body.memory and verification in ("supported", "partial", "search_only"):
        chat_id = conversation.remember(ctx, body.question, answer if model else "")
    elif not ctx.turns:
        conversation.forget(chat_id)
        chat_id = None
    return {"answer": answer, "sources": sources, "trace_id": meter.trace_id,
            "verification": verification, "chat_id": chat_id,
            "context_used": bool(ctx.turns), "scope": names}
