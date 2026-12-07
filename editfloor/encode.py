"""Minimum-cost encoding of one edit.

The input is a file, a region of it to replace, and the replacement. The
output is the cheapest script in `editfloor.editfmt` that produces the same
result, under the token cost model in `editfloor.cost`.

Two nested shortest paths:

*Which hunks.* A line diff of the replaced region against the replacement
gives the runs that actually changed. Covering each run with its own hunk
pays an anchor per run; merging neighbouring runs pays for the untouched
text between them instead. Which grouping wins is a one-dimensional DP over
the runs, so every grouping is priced rather than guessed, where diff tools
settle it with a fixed context constant.

*What goes inside a hunk.* The filler is a sequence of records, and each
record is either literal text or a citation of a run of the file. A citation
costs its own anchor plus a length no matter how much it copies, so long
retained blocks are nearly free and short ones are not worth naming. The
cheapest sequence is a shortest path over line boundaries of the filler.

Both are exact for the cost model and the search space stated in
`SEARCH_SPACE`. They are not exact over all conceivable scripts: citations
are line-aligned and hunks begin at diff opcode boundaries.

The cost the DP minimises is separable, charging a literal record the sum of
its lines' token counts. A BPE can only merge tokens across a line boundary,
never split them, so the script that is actually emitted never costs more
than the DP thought it would. `scripts/run_bench.py` prices every reported
script by encoding what it emits, and reports that gap.
"""

from __future__ import annotations

import difflib
from collections import defaultdict

from .anchors import anchor_table, minimal_anchor
from .cost import RECORD_OVERHEAD
from .editfmt import Cite, Hunk, Literal, script_tokens

SEARCH_SPACE = (
    "hunks start at line-diff opcode boundaries; citations copy whole lines "
    "and are located by the shortest unique anchor of their source line"
)

#: Most consecutive changed runs one hunk may swallow. Merging further means
#: absorbing more untouched text, which the citation parse already handles
#: cheaply, so the optimum stops well short of this. Raising it is a
#: sensitivity knob rather than a correctness one.
MAX_MERGE = 8

INF = float("inf")


def common_prefix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def common_suffix(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[len(a) - 1 - i] == b[len(b) - 1 - i]:
        i += 1
    return i


class FileIndex:
    """Per-file structures the encoder reuses across every candidate hunk."""

    def __init__(self, text: str, max_candidates: int = 128):
        self.text = text
        self.max_candidates = max_candidates
        self.lines = text.splitlines(keepends=True)
        self.offsets = [0]
        for line in self.lines:
            self.offsets.append(self.offsets[-1] + len(line))
        self.by_line: dict[str, list[int]] = defaultdict(list)
        for i, line in enumerate(self.lines):
            self.by_line[line].append(i)
        self._table = None
        self._anchors: dict[int, str | None] = {}

    def build_table(self) -> None:
        """Precompute every position's anchor length with one suffix array pass.

        Worth it when the caller wants anchors for the whole file, such as
        annotating a file listing. One edit touches too few positions to pay
        for it, so the encoder leaves this alone and searches per position.
        """
        self._table = anchor_table(self.text)

    def anchor(self, pos: int) -> str | None:
        """Shortest anchor ending at character ``pos``, or None if there is none."""
        if pos in self._anchors:
            return self._anchors[pos]
        if self._table is not None and len(self._table) == len(self.text) + 1:
            length = int(self._table[pos])
            if pos == 0:
                value: str | None = ""
            else:
                value = None if length == 0 else self.text[pos - length:pos]
        else:
            value = minimal_anchor(self.text, pos)
        self._anchors[pos] = value
        return value


def _parse_filler(index: FileIndex, filler: str, tok) -> tuple:
    """Cheapest record sequence producing ``filler``. Shortest path over lines."""
    lines = filler.splitlines(keepends=True)
    m = len(lines)
    if m == 0:
        return 0.0, []
    best = [INF] * (m + 1)
    choice: list = [None] * (m + 1)
    best[m] = 0.0

    # Per-line token counts, so the cost of a literal run of any length is a
    # difference of two prefix sums instead of a fresh encode.
    prefix = [0]
    for line in lines:
        prefix.append(prefix[-1] + tok(line))
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))

    for i in range(m - 1, -1, -1):
        # One literal record covering lines i..j, so a run of typed lines
        # pays the record overhead once rather than once per line.
        for j in range(i, m):
            if best[j + 1] == INF:
                continue
            cost = RECORD_OVERHEAD + (prefix[j + 1] - prefix[i]) + best[j + 1]
            if cost < best[i]:
                best[i] = cost
                choice[i] = ("lit", j + 1, filler[starts[i]:starts[j + 1]])

        # One citation copying a run of the file that matches from here. The
        # length is free to vary: a shorter copy can win when it leaves the
        # rest to a cheaper record.
        for p in index.by_line.get(lines[i], ())[:index.max_candidates]:
            span = 0
            while (i + span < m and p + span < len(index.lines)
                   and index.lines[p + span] == lines[i + span]):
                span += 1
            if span == 0:
                continue
            anchor = index.anchor(index.offsets[p])
            if anchor is None:
                continue
            head = RECORD_OVERHEAD + tok(anchor)
            for length in range(span, 0, -1):
                if best[i + length] == INF:
                    continue
                nchars = index.offsets[p + length] - index.offsets[p]
                cost = head + tok(str(nchars)) + best[i + length]
                if cost < best[i]:
                    best[i] = cost
                    choice[i] = ("cite", i + length, anchor, nchars)

    if best[0] == INF:
        return INF, []
    records: list = []
    i = 0
    while i < m:
        step = choice[i]
        if step[0] == "lit":
            records.append(Literal(step[2]))
        else:
            records.append(Cite(step[2], step[3]))
        i = step[1]
    return best[0], records


def encode_edit(text: str, start: int, old: str, new: str, tok, index=None,
                detail: dict | None = None) -> tuple:
    """Cheapest script replacing ``text[start:start + len(old)]`` with ``new``.

    Returns the hunks and the cost of the script actually emitted. The cost is
    ``inf`` when no position involved can be anchored, which leaves the caller
    to fall back to a search/replace edit.

    Pass a dict as ``detail`` to also receive ``surrogate``, the cost the DP
    minimised, and ``runs``, how many changed runs the diff found.
    """
    index = index or FileIndex(text)

    # Strip what the replacement keeps at each end: untouched text needs no
    # record at all, which is strictly cheaper than citing or retyping it.
    pre = common_prefix(old, new)
    tail = common_suffix(old[pre:], new[pre:])
    region = old[pre:len(old) - tail]
    target = new[pre:len(new) - tail]
    base = start + pre

    if not region and not target:
        if detail is not None:
            detail.update(surrogate=0.0, runs=0)
        return [], 0.0

    region_lines = region.splitlines(keepends=True)
    target_lines = target.splitlines(keepends=True)
    roff = [0]
    for line in region_lines:
        roff.append(roff[-1] + len(line))
    toff = [0]
    for line in target_lines:
        toff.append(toff[-1] + len(line))

    matcher = difflib.SequenceMatcher(None, region_lines, target_lines, autojunk=False)
    runs = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            runs.append((roff[i1], roff[i2], target[toff[j1]:toff[j2]]))
    if not runs:
        # A line diff found nothing, but the ends did not cancel: the change
        # is inside a line, so treat the whole region as one run.
        runs = [(0, len(region), target)]
    if detail is not None:
        detail["runs"] = len(runs)

    k = len(runs)
    best = [INF] * (k + 1)
    choice = [0] * (k + 1)
    plans: dict = {}
    best[0] = 0.0

    for j in range(1, k + 1):
        for i in range(max(0, j - MAX_MERGE), j):
            if best[i] == INF:
                continue
            lo, hi = runs[i][0], runs[j - 1][1]
            anchor = index.anchor(base + lo)
            if anchor is None:
                continue
            # Merging runs means the untouched text between them falls inside
            # the hunk, so it has to be reproduced; the inner parse decides
            # whether citing it is cheaper than typing it.
            parts = []
            cursor = lo
            for run in runs[i:j]:
                parts.append(region[cursor:run[0]])
                parts.append(run[2])
                cursor = run[1]
            filler = "".join(parts)
            inner, records = _parse_filler(index, filler, tok)
            if inner == INF:
                continue
            cost = RECORD_OVERHEAD + tok(anchor) + tok(str(hi - lo)) + inner + best[i]
            if cost < best[j]:
                best[j] = cost
                choice[j] = i
                plans[(i, j)] = Hunk(anchor=anchor, delete=hi - lo, records=records)

    if best[k] == INF:
        if detail is not None:
            detail["surrogate"] = INF
        return [], INF
    if detail is not None:
        detail["surrogate"] = best[k]

    hunks: list = []
    j = k
    while j > 0:
        i = choice[j]
        hunks.insert(0, plans[(i, j)])
        j = i
    return hunks, script_tokens(hunks, tok)
