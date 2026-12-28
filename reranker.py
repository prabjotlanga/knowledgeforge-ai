"""Pinned MS MARCO cross-encoder. Only public model assets cross the network."""
from functools import lru_cache
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

BASE = ("https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/"
        "resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a/")
CACHE = Path(__file__).parent / ".data" / "reranker"


def asset(name, expected, base=None, cache=None):
    base, cache = base or BASE, cache or CACHE
    path = cache / Path(name).name
    if path.exists():
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() == expected:
                return path
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256()
    with TemporaryDirectory(dir=cache) as directory:
        temp = Path(directory) / path.name
        with httpx.stream("GET", base + name, follow_redirects=True, timeout=90) as response, temp.open("wb") as output:
            response.raise_for_status()
            for block in response.iter_bytes():
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != expected:
            raise ValueError("Unexpected reranker checksum")
        temp.replace(path)
    return path


@lru_cache(maxsize=1)
def load():
    tokenizer = Tokenizer.from_file(str(asset(
        "tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66")))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(asset(
        "onnx/model.onnx", "5d3e70fd0c9ff14b9b5169a51e957b7a9c74897afd0a35ce4bd318150c1d4d4a")),
        sess_options=options, providers=["CPUExecutionProvider"])
    return tokenizer, session


def scores(question, passages):
    tokenizer, session = load()
    result = []
    for start in range(0, len(passages), 8):
        pairs = tokenizer.encode_batch([(question, p) for p in passages[start:start+8]])
        inputs = {name: np.asarray([getattr(p, field) for p in pairs], dtype=np.int64)
                  for name, field in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                      ("token_type_ids", "type_ids"))}
        result.extend(session.run(None, inputs)[0].ravel().tolist())
    return result
