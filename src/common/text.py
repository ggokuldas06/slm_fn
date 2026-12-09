"""Text normalisation, n-gram helpers and MinHash near-duplicate detection."""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable

_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def words(text: str) -> list[str]:
    return normalize(text).split()


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def shingles(text: str, n: int = 3) -> set[str]:
    toks = words(text)
    # Short texts (benchmark behaviours) use unigrams + bigrams so they still hash meaningfully.
    if len(toks) < 8:
        return {" ".join(g) for k in (1, 2) for g in ngrams(toks, k)}
    return {" ".join(g) for g in ngrams(toks, n)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(len(a | b), 1)


class NearDupIndex:
    """MinHash-LSH index (datasketch). Falls back to exact-normalised matching if unavailable."""

    def __init__(self, threshold: float = 0.8, num_perm: int = 64, ngram: int = 3) -> None:
        self.threshold = threshold
        self.num_perm = num_perm
        self.ngram = ngram
        self._exact: dict[str, str] = {}
        try:
            from datasketch import MinHash, MinHashLSH

            self._MinHash = MinHash
            self._lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
            self.approximate = True
        except ImportError:
            self._lsh = None
            self.approximate = False

    def _mh(self, text: str):
        mh = self._MinHash(num_perm=self.num_perm)
        for s in shingles(text, self.ngram):
            mh.update(s.encode("utf8"))
        return mh

    def add(self, key: str, text: str) -> None:
        self._exact.setdefault(normalize(text), key)
        if self._lsh is not None and key not in self._lsh:
            self._lsh.insert(key, self._mh(text))

    def query(self, text: str) -> list[str]:
        hits = []
        n = normalize(text)
        if n in self._exact:
            hits.append(self._exact[n])
        if self._lsh is not None:
            hits.extend(k for k in self._lsh.query(self._mh(text)) if k not in hits)
        return hits

    def add_many(self, items: Iterable[tuple[str, str]]) -> None:
        for k, t in items:
            self.add(k, t)
