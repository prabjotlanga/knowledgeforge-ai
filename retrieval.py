"""Local passage segmentation, BM25, reciprocal rank fusion and reranking."""
import math
import re
from collections import Counter, defaultdict
from itertools import zip_longest
from threading import RLock

import reranker
from telemetry import stage

POOL = 20
LIMIT = 5
# A single-user server has one active Chroma collection. Serialize index edits
# with candidate selection so the lexical snapshot never outlives a deletion.
lock = RLock()
_snapshot = None


def invalidate():
    global _snapshot
    _snapshot = None


def split_page(text):
    """Preserve paragraphs and Markdown sections, splitting long runs near sentences."""
    text = text.replace("\r\n", "\n").strip()
    for section in re.split(r"(?m)(?=^#{1,6}[ \t]+)", text):
        heading, sep, body = section.partition("\n")
        prefix = ""
        if sep and re.match(r"^#{1,6}\s", heading) and len(heading) <= 150 and body.strip():
            prefix = heading + "\n"
            section = body
        size = 1000 - len(prefix)
        pending = ""
        for para in re.split(r"\n[ \t]*\n+", section):
            para = para.strip()
            if not para:
                continue
            if pending and len(pending) + len(para) + 2 > size:
                yield prefix + pending
                pending = ""
            start = 0
            while len(para) - start > size:
                window = para[start:start+size]
                ends = [m.end() for m in re.finditer(r"[.!?](?=\s)", window) if m.end() >= size//2]
                cut = ends[-1] if ends else window.rfind(" ")
                if cut < size * 0.8 and not ends:
                    cut = size
                yield prefix + window[:cut].strip()
                start += cut if ends else cut - 150
            pending = (pending + "\n\n" + para[start:]).strip()
        if pending:
            yield prefix + pending


def terms(text):
    return re.findall(r"\w+(?:[.\-/]\w+)*", text.casefold())


class BM25:
    def __init__(self, store):
        self.store = store
        self.docs = {}
        self.lengths = {}
        self.postings = defaultdict(list)
        data = store.get(include=["documents", "metadatas"])
        for key, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            self.docs[key] = dict(meta, excerpt=text)
            counts = Counter(terms(text))
            self.lengths[key] = sum(counts.values())
            for term, count in counts.items():
                self.postings[term].append((key, count))
        self.avg = sum(self.lengths.values()) / max(1, len(self.docs)) or 1

    def rank(self, question, name):
        scores = Counter()
        for term in dict.fromkeys(terms(question)):
            hits = self.postings.get(term, ())
            idf = math.log((len(self.docs) + 1) / (len(hits) + 0.5))
            for key, tf in hits:
                if not name or self.docs[key]["file"] == name:
                    norm = 0.25 + 0.75 * self.lengths[key] / self.avg
                    scores[key] += idf * tf * 2.5 / (tf + 1.5 * norm)
        return [k for k, _ in scores.most_common(POOL)]


def fuse(*lists):
    scores = Counter()
    for keys in lists:
        for rank, key in enumerate(keys, 1):
            scores[key] += 1 / (60 + rank)
    return [k for k, _ in scores.most_common(POOL)]


def search(store, question, vector, names, meter=None, *, observe=None):
    global _snapshot
    with lock:
        if _snapshot is None or _snapshot.store is not store:
            with stage(meter, "lexicon_ms"):
                _snapshot = BM25(store)
        corpus = _snapshot
        if not corpus.docs:
            return []
        groups = []
        strong = set()
        # An explicit ticket or part number must not silently match a near miss.
        codes = {t for t in terms(question) if re.fullmatch(r"[a-z]{2,}-[0-9]+", t)}
        exact = None
        if len(codes) == 1 and not names:
            exact = {key for key, _ in corpus.postings.get(codes.pop(), ())}
        for name in names or [None]:
            with stage(meter, "vector_ms"):
                hits = store.query(query_embeddings=[vector], n_results=min(POOL, len(corpus.docs)),
                                   where={"file": name} if name else None, include=["distances"])
            dense = hits["ids"][0]
            with stage(meter, "bm25_ms"):
                lexical = corpus.rank(question, name)
            strong.update(k for k, d in zip(dense, hits["distances"][0]) if d <= 1.36)
            if exact is not None:
                dense = [k for k in dense if k in exact]
                lexical = [k for k in lexical if k in exact] or sorted(exact)[:POOL]
            with stage(meter, "fusion_ms"):
                groups.append(fuse(dense, lexical))
        # Round-robin candidate slots keep each @mention represented.
        keys = [k for row in zip_longest(*groups) for k in row if k is not None][:POOL]
        candidates = [corpus.docs[k] for k in keys]
    if not candidates:
        return []
    with stage(meter, "rerank_ms"):
        scores = reranker.scores(question, [c["excerpt"] for c in candidates])
    # Keep semantic matches even when the cross-encoder underrates a paraphrase.
    eligible = [(score, key) for score, key in zip(scores, keys)
                if names or exact is not None or key in strong or score >= -5]
    if observe is not None:
        observe([corpus.docs[key] for _, key in eligible[:LIMIT]])
    ranked = [corpus.docs[k] for _, k in sorted(eligible, key=lambda x: -x[0])]
    reserved = [next(c for c in ranked if c["file"] == name)
                for name in names if any(c["file"] == name for c in ranked)]
    return (reserved + [c for c in ranked if c not in reserved])[:LIMIT]
