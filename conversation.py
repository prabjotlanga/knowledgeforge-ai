"""Short-lived, per-chat context. Never use a previous reply as evidence."""
import re
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock

from fastapi import HTTPException

TTL = 1800
MAX_CHATS = 64
MAX_TURNS = 3
_lock = RLock()
_sessions = OrderedDict()
_revision = 0
FOLLOW_UP = re.compile(
    r"\b(it|its|they|them|their|he|she|him|her|his|that|those|these|this|there|"
    r"former|latter|above|previous|same|more detail|elaborate)\b|"
    r"^(and|but|also|then|what about|how about|why\??$|when\??$|who\??$|"
    r"tell me more|explain more|summarize|expand on|can you clarify)\b", re.I)


@dataclass(frozen=True)
class Context:
    revision: int
    names: tuple
    turns: tuple
    token: str | None

    def resolve(self, question):
        if not self.turns:
            return question, question
        # Put the current request first for the embedding model's token budget.
        topic = self.turns[0][0]
        last_q, last_a = self.turns[-1]
        parts = dict.fromkeys([question, topic, last_q, last_a])
        search = " ".join(p for p in parts if p)
        reference = "\n".join(f"Q: {q} A: {a}" for q, a in self.turns)
        prompt = f"Prior conversation (reference only):\n{reference}\nCurrent question: {question}"
        return search, prompt


def invalidate():
    global _revision
    with _lock:
        _revision += 1
        _sessions.clear()


def forget(token):
    with _lock:
        _sessions.pop(token, None)


def begin(token, question, names):
    with _lock:
        now = time.monotonic()
        while _sessions and next(iter(_sessions.values()))[0] <= now:
            _sessions.popitem(last=False)
        previous = _sessions.get(token)
        if token and not previous:
            raise HTTPException(409, "Chat context expired or documents changed. Restate your question.")
        if previous and FOLLOW_UP.search(question.strip()):
            _, scope, turns = previous
            if not names or tuple(names) == scope:
                return Context(_revision, scope, turns, token)
        return Context(_revision, tuple(names), (), token)


def remember(ctx, question, reply):
    with _lock:
        if ctx.revision != _revision:
            return None
        token = ctx.token or secrets.token_urlsafe(24)
        turns = (*ctx.turns, (question[:300], re.sub(r"\[\d+\]", "", reply)[:300]))
        _sessions[token] = (time.monotonic()+TTL, ctx.names, turns[-MAX_TURNS:])
        _sessions.move_to_end(token)
        while len(_sessions) > MAX_CHATS:
            _sessions.popitem(last=False)
        return token
