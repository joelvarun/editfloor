"""Walk one realistic edit through the encoder, with no transcripts needed.

Run: python examples/demo_edit.py

The file below is the kind of thing an agent edits: a module with two similar
functions, so short quotes are ambiguous and a model has to quote a whole
block to make a search/replace match unique. The demo prints what that costs
and what naming the position costs instead.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from editfloor import (apply_script, baseline_tokens, counter, minimal_anchor,
                       parse, serialize)
from editfloor.encode import FileIndex, encode_edit

SOURCE = '''import json
import time


def fetch_user(client, user_id, retries=3):
    """Fetch one user, retrying on transport errors."""
    for attempt in range(retries):
        try:
            return client.get("/users/%s" % user_id)
        except TransportError:
            time.sleep(2 ** attempt)
    raise RuntimeError("giving up on user %s" % user_id)


def fetch_order(client, order_id, retries=3):
    """Fetch one order, retrying on transport errors."""
    for attempt in range(retries):
        try:
            return client.get("/orders/%s" % order_id)
        except TransportError:
            time.sleep(2 ** attempt)
    raise RuntimeError("giving up on order %s" % order_id)


def summarise(records):
    return json.dumps({"count": len(records)})
'''

# The edit: add jitter to the backoff in fetch_order only. The loop body is
# identical in both functions, so a search/replace has to quote enough of the
# surrounding function to be unique.
OLD = '''    for attempt in range(retries):
        try:
            return client.get("/orders/%s" % order_id)
        except TransportError:
            time.sleep(2 ** attempt)
'''
NEW = '''    for attempt in range(retries):
        try:
            return client.get("/orders/%s" % order_id)
        except TransportError:
            time.sleep(2 ** attempt + random.random())
'''


def main() -> int:
    tok = counter()
    start = SOURCE.index(OLD)
    assert SOURCE.count(OLD) == 1, "the demo edit must be unambiguous"

    index = FileIndex(SOURCE)
    hunks, cost = encode_edit(SOURCE, start, OLD, NEW, tok, index)
    script = serialize(hunks)

    expected = SOURCE[:start] + NEW + SOURCE[start + len(OLD):]
    got = apply_script(SOURCE, parse(script))

    before = baseline_tokens(OLD, NEW, tok)
    print("file: %d chars, %d lines" % (len(SOURCE), SOURCE.count("\n")))
    print()
    print("search/replace  %4d output tokens  (%d quoted + %d replacement)"
          % (before, tok(OLD), tok(NEW)))
    print("editfloor       %4d output tokens  %.2fx cheaper"
          % (cost, before / cost))
    print("byte identical result: %s" % (got == expected))
    print()
    print("the script it emits:")
    print("-" * 62)
    print(script, end="")
    print("-" * 62)
    print()

    # Why the baseline is expensive: the shortest unique way to name the same
    # position is far shorter than the block a model has to quote.
    anchor = minimal_anchor(SOURCE, start)
    print("shortest unique anchor for that position: %r (%d tokens)"
          % (anchor, tok(anchor)))
    print("the quote a search/replace needs:          %d tokens" % tok(OLD))
    print()

    # A shorter anchor is genuinely ambiguous, which is the thing the model is
    # working around by quoting so much.
    shorter = anchor[1:] if len(anchor) > 1 else anchor
    print("one character shorter (%r) occurs %d times, so it cannot be used"
          % (shorter, SOURCE.count(shorter)))
    return 0 if got == expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
