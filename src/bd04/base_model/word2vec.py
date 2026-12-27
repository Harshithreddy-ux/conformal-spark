"""Word2Vec tokenization and skip-gram embedding for plan node text (ARCHITECTURE.md §2.1).

[VERIFY-2024]: Default tokenization drops alias suffixes, expression IDs, and file paths,
and maps literals to <num>, <str>, <date>.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from gensim.models import Word2Vec

_EXPR_ID_RE = re.compile(r"#\d+")
_PLAN_ID_RE = re.compile(r"\bplan_id=\d+\b")
_FILE_PATH_RE = re.compile(r"(?:file:|hdfs:|s3a?:)?/[a-zA-Z0-9_.\-/]+")
_DATE_RE = re.compile(r"['\"]?\b\d{4}-\d{2}-\d{2}\b['\"]?")
_QUOTED_STR_RE = re.compile(r"'[^']*'|\"[^\"]*\"")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_ALIAS_PREFIX_RE = re.compile(r"\b[a-zA-Z]{1,3}\d*\.")
_TOKEN_RE = re.compile(r"<date>|<str>|<num>|[a-zA-Z_][a-zA-Z0-9_]*")


def tokenize_node_text(text: str) -> list[str]:
    """Normalize and tokenize a Spark physical plan node string.

    Drops expression IDs, plan IDs, file paths, and short alias prefixes;
    maps dates, quoted strings, and numbers to <date>, <str>, <num>.
    """
    if not text:
        return []
    s = _EXPR_ID_RE.sub(" ", text)
    s = _PLAN_ID_RE.sub(" ", s)
    s = _FILE_PATH_RE.sub(" ", s)
    s = _DATE_RE.sub(" <date> ", s)
    s = _QUOTED_STR_RE.sub(" <str> ", s)
    s = _ALIAS_PREFIX_RE.sub(" ", s)
    s = _NUM_RE.sub(" <num> ", s)
    tokens = [tok.lower() for tok in _TOKEN_RE.findall(s)]
    return tokens


def train_word2vec(
    plan_records: Iterable[dict],
    *,
    dim: int = 64,
    window: int = 5,
    min_count: int = 1,
    epochs: int = 30,
    seed: int = 2026,
) -> Word2Vec:
    """Fit a gensim skip-gram Word2Vec model on TRAIN-fold plan records only."""
    corpus: list[list[str]] = []
    for rec in plan_records:
        for node in rec.get("nodes", []):
            toks = tokenize_node_text(str(node.get("text", "")))
            if toks:
                corpus.append(toks)
    if not corpus:
        raise ValueError("Cannot train Word2Vec on an empty corpus")
    model = Word2Vec(
        sentences=corpus,
        vector_size=dim,
        window=window,
        min_count=min_count,
        sg=1,  # skip-gram
        epochs=epochs,
        seed=seed,
        workers=1,
    )
    return model


def embed_node_tokens(tokens: list[str], w2v: Word2Vec, dim: int = 64) -> np.ndarray:
    """Mean word2vec embedding for a node's tokens. <unk> / empty maps to zeros."""
    vecs = [w2v.wv[tok] for tok in tokens if tok in w2v.wv]
    if not vecs:
        return np.zeros((dim,), dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)
