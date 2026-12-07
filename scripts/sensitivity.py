"""Check that the encoder's search bounds are not what is limiting it.

Two constants bound the search: how many changed runs one hunk may swallow
(`encode.MAX_MERGE`) and how many source positions a citation may consider
per line (`FileIndex.max_candidates`). Both exist for speed. If raising them
finds cheaper scripts, the reported numbers are an artefact of the bound
rather than the optimum, so this re-encodes a sample with both relaxed and
reports any edit whose cost moved.

Run: python scripts/sensitivity.py --limit 400
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from editfloor import encode as enc
from editfloor.cost import counter
from editfloor.encode import FileIndex, encode_edit
from editfloor.recover import DEFAULT_ROOT, iter_corpus


def total(root, limit, max_bytes, merge, candidates, tok) -> tuple:
    enc.MAX_MERGE = merge
    cost_sum = 0.0
    seen = 0
    improved = []
    per_edit = []
    for case in iter_corpus(root, limit=limit):
        if len(case.text) > max_bytes:
            continue
        index = FileIndex(case.text, max_candidates=candidates)
        _, cost = encode_edit(case.text, case.start, case.old, case.new, tok, index)
        if cost == float("inf"):
            continue
        cost_sum += cost
        per_edit.append(cost)
        seen += 1
    return cost_sum, seen, per_edit, improved


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--max-bytes", type=int, default=400_000)
    ap.add_argument("--encoding", default="o200k_base")
    args = ap.parse_args()

    tok = counter(args.encoding)
    base_merge, base_cand = enc.MAX_MERGE, 128

    tight, n1, per1, _ = total(args.root, args.limit, args.max_bytes,
                               base_merge, base_cand, tok)
    loose, n2, per2, _ = total(args.root, args.limit, args.max_bytes,
                               base_merge * 4, base_cand * 8, tok)
    enc.MAX_MERGE = base_merge

    print("sample: %d edits" % n1)
    print("  MAX_MERGE=%-3d max_candidates=%-5d  %9.0f tokens"
          % (base_merge, base_cand, tight))
    print("  MAX_MERGE=%-3d max_candidates=%-5d  %9.0f tokens"
          % (base_merge * 4, base_cand * 8, loose))
    if n1 != n2:
        print("  edit counts differ (%d vs %d), cannot compare" % (n1, n2))
        return 1
    moved = [(a, b) for a, b in zip(per1, per2) if a != b]
    print("  edits whose cost moved: %d of %d" % (len(moved), n1))
    if moved:
        worst = max(moved, key=lambda ab: ab[0] - ab[1])
        print("  largest improvement: %.0f -> %.0f tokens" % worst)
        print("  total improvement: %.4f%%" % (100 * (tight - loose) / tight))
    else:
        print("  the bounds are not binding on this sample")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
