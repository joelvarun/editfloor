"""Minimal unique anchors for positions in a file.

An *anchor* for position p of file F is a substring of F that ends at p and
occurs exactly once in F. An applier resolves it by searching for its single
occurrence, so a unique anchor names p with no ambiguity and no line numbers.

The shortest anchor for p is the shortest unique substring of F ending at p.
Reverse F and that becomes the shortest unique substring *starting* at the
mirrored position, which a suffix array answers for every position at once:
a substring starting at q is unique exactly when it is longer than the
longest prefix q shares with either of its neighbours in suffix order, so

    minlen(q) = max(lcp[rank[q]], lcp[rank[q] + 1]) + 1

and q has no unique substring at all when that exceeds the suffix length,
which happens only when the suffix is a prefix of another suffix.

Computing the whole table costs one O(n log n) pass. Answering one position
by scanning for each candidate length costs O(n log n) by itself, which is
why `anchor_table` is the primitive and `minimal_anchor` the convenience.
"""

from __future__ import annotations

import numpy as np

__all__ = ["suffix_array", "lcp_array", "shortest_unique_prefix", "anchor_table",
           "minimal_anchor", "is_unique_anchor", "count_occurrences"]


def count_occurrences(text: str, sub: str, limit: int | None = None) -> int:
    """Occurrences of ``sub`` in ``text``, counting overlapping ones.

    ``str.count`` skips overlaps, so it calls "aaa" unique in "aaaa" when it
    starts at two different positions. An anchor has to rule out every
    position it could resolve to, overlapping or not, or the applier can
    splice at the wrong one.

    ``limit`` stops counting early. Callers that only need to know whether
    something is unique pass 2, which matters: a one-character probe occurs
    thousands of times in a real file and counting them all is the difference
    between a scan to the second hit and a scan of the whole file.
    """
    if not sub:
        return 0
    n = 0
    start = 0
    while True:
        i = text.find(sub, start)
        if i < 0:
            return n
        n += 1
        if limit is not None and n >= limit:
            return n
        start = i + 1


def suffix_array(data: bytes) -> np.ndarray:
    """Suffix array of ``data`` by prefix doubling.

    Each round sorts the suffixes by their first 2k characters using the
    previous round's ranks as the key, which numpy does in C with one lexsort.
    """
    n = len(data)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    rank = np.frombuffer(data, dtype=np.uint8).astype(np.int64)
    sa = np.lexsort((rank,))
    k = 1
    while True:
        # Rank by the pair (rank[i], rank[i + k]), with -1 past the end.
        second = np.full(n, -1, dtype=np.int64)
        if k < n:
            second[: n - k] = rank[k:]
        sa = np.lexsort((second, rank))
        pair_changed = np.empty(n, dtype=bool)
        pair_changed[0] = True
        pair_changed[1:] = (rank[sa[1:]] != rank[sa[:-1]]) | (second[sa[1:]] != second[sa[:-1]])
        new_rank = np.empty(n, dtype=np.int64)
        new_rank[sa] = np.cumsum(pair_changed) - 1
        rank = new_rank
        if rank[sa[-1]] == n - 1:
            break
        k *= 2
        if k >= n:
            break
    return sa


def lcp_array(data: bytes, sa: np.ndarray) -> np.ndarray:
    """Kasai's algorithm: ``lcp[i]`` is the LCP of ``sa[i - 1]`` and ``sa[i]``.

    ``lcp[0]`` is 0 by convention and one extra 0 is appended, so the
    neighbour lookup in `shortest_unique_prefix` never needs a bounds check.
    """
    n = len(sa)
    lcp = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        return lcp
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.arange(n)
    h = 0
    for i in range(n):
        r = rank[i]
        if r == 0:
            h = 0
            continue
        j = sa[r - 1]
        while i + h < n and j + h < n and data[i + h] == data[j + h]:
            h += 1
        lcp[r] = h
        if h:
            h -= 1
    return lcp


def shortest_unique_prefix(data: bytes) -> np.ndarray:
    """For every q, the shortest length L with ``data[q:q + L]`` unique.

    Entries where no such L exists (the suffix is a prefix of another suffix)
    are set to 0, which callers read as "no anchor".
    """
    n = len(data)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    sa = suffix_array(data)
    lcp = lcp_array(data, sa)
    rank = np.empty(n, dtype=np.int64)
    rank[sa] = np.arange(n)
    neighbour = np.maximum(lcp[rank], lcp[rank + 1])
    minlen = neighbour + 1
    suffix_len = n - np.arange(n)
    minlen[minlen > suffix_len] = 0
    return minlen


def anchor_table(text: str) -> np.ndarray:
    """``table[p]`` is the length of the shortest anchor ending at position p.

    Index p runs from 0 to len(text); ``table[0]`` is 0 because the start of
    the file needs no anchor. A 0 anywhere else means no unique substring
    ends there, so that position cannot be anchored.
    """
    data = text.encode("utf-8", "surrogatepass")
    if len(data) != len(text):
        # Non-ASCII: the suffix array is over bytes, so fall back to a
        # per-position search to keep character indices honest.
        return _anchor_table_chars(text)
    rev = data[::-1]
    minlen = shortest_unique_prefix(rev)
    n = len(data)
    table = np.zeros(n + 1, dtype=np.int64)
    if n:
        # A substring ending at p in text starts at n - p in the reversal.
        table[1:] = minlen[np.arange(n - 1, -1, -1)]
    return table


def _anchor_table_chars(text: str) -> np.ndarray:
    n = len(text)
    table = np.zeros(n + 1, dtype=np.int64)
    for p in range(1, n + 1):
        a = minimal_anchor(text, p)
        table[p] = 0 if a is None else len(a)
    return table


def minimal_anchor(text: str, pos: int) -> str | None:
    """Shortest substring of ``text`` ending at ``pos`` that occurs once.

    Binary search over the length: occurrence count is non-increasing in the
    length, so the shortest unique length is the first one that reaches 1.
    Returns ``""`` for ``pos == 0`` (the start of the file is already named)
    and ``None`` when no unique substring ends at ``pos``.
    """
    if pos == 0:
        return ""
    lo, hi, best = 1, pos, None
    while lo <= hi:
        mid = (lo + hi) // 2
        probe = text[pos - mid:pos]
        if count_occurrences(text, probe, limit=2) == 1:
            best = probe
            hi = mid - 1
        else:
            lo = mid + 1
    return best


def is_unique_anchor(text: str, anchor: str) -> bool:
    """An anchor is usable only when it still resolves to exactly one place."""
    return count_occurrences(text, anchor, limit=2) == 1
