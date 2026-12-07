"""Tests for editfloor. Run with: python -m pytest tests -q"""

import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from editfloor.anchors import (anchor_table, count_occurrences, is_unique_anchor,
                               minimal_anchor, suffix_array)
from editfloor.cost import counter
from editfloor.editfmt import (Cite, EditError, Hunk, Literal, apply_script,
                               parse, serialize)
from editfloor.encode import FileIndex, encode_edit

SAMPLE = """def load(path):
    with open(path) as fh:
        return fh.read()

def save(path, body):
    with open(path, "w") as fh:
        fh.write(body)
"""


def test_overlapping_occurrences_counted():
    # str.count says 1 because it skips overlaps; uniqueness must not.
    assert "aaaa".count("aaa") == 1
    assert count_occurrences("aaaa", "aaa") == 2
    assert count_occurrences("abc", "zz") == 0


def test_suffix_array_matches_sorted_suffixes():
    for text in ["abracadabra", "aaaa", "a", SAMPLE]:
        data = text.encode()
        got = list(suffix_array(data))
        assert got == sorted(range(len(data)), key=lambda i: data[i:])


def test_anchor_table_agrees_with_search_everywhere():
    for text in ["abracadabra", "aaaa", "ab\nab\nab\n", SAMPLE]:
        table = anchor_table(text)
        assert len(table) == len(text) + 1
        for pos in range(len(text) + 1):
            found = minimal_anchor(text, pos)
            assert int(table[pos]) == (0 if found is None else len(found))


def test_anchors_are_unique_and_minimal():
    table = anchor_table(SAMPLE)
    for pos in range(1, len(SAMPLE) + 1):
        length = int(table[pos])
        if length == 0:
            continue
        assert is_unique_anchor(SAMPLE, SAMPLE[pos - length:pos])
        if length > 1:
            # One character shorter must be ambiguous, or it was not minimal.
            assert count_occurrences(SAMPLE, SAMPLE[pos - length + 1:pos]) > 1


def test_empty_text_has_no_anchors():
    assert list(anchor_table("")) == [0]
    assert minimal_anchor("", 0) == ""


def test_apply_and_wire_format_round_trip():
    hunks = [Hunk(anchor="def save", delete=0, records=[Literal("X")])]
    out = apply_script(SAMPLE, hunks)
    assert out == SAMPLE.replace("def save", "def saveX")
    assert apply_script(SAMPLE, parse(serialize(hunks))) == out


def test_citation_copies_the_pre_edit_file():
    hunks = [Hunk(anchor="fh.write(body)\n", delete=0,
                  records=[Cite("def load(path):\n", len("    with open(path) as fh:\n"))])]
    out = apply_script(SAMPLE, hunks)
    assert out.endswith("    with open(path) as fh:\n")


def test_ambiguous_anchor_refuses():
    text = "x = 1\nx = 1\n"
    try:
        apply_script(text, [Hunk(anchor="x = 1", delete=0, records=[])])
    except EditError as exc:
        assert "occurs 2 times" in str(exc)
    else:
        raise AssertionError("an ambiguous anchor must not resolve")


def test_missing_anchor_refuses():
    try:
        apply_script(SAMPLE, [Hunk(anchor="nope!", delete=0, records=[])])
    except EditError as exc:
        assert "not found" in str(exc)
    else:
        raise AssertionError("a missing anchor must not resolve")


def test_overlapping_hunks_refuse():
    hunks = [Hunk(anchor="def load", delete=10, records=[]),
             Hunk(anchor="def load(", delete=5, records=[])]
    try:
        apply_script(SAMPLE, hunks)
    except EditError as exc:
        assert "overlapping" in str(exc)
    else:
        raise AssertionError("overlapping hunks must not apply")


def test_malformed_scripts_refuse():
    for bad in ["@ 3\n", "+ 2\nab\n", "? 1 1\nx\n", "@ 99 0\nshort\n", "@ x y\n"]:
        try:
            parse(bad)
        except EditError:
            continue
        raise AssertionError("parse accepted %r" % bad)


def test_encoder_is_exact_on_random_edits():
    tok = counter()
    rng = random.Random(11)
    index = FileIndex(SAMPLE)
    for _ in range(60):
        start = rng.randrange(0, len(SAMPLE) - 12)
        old = SAMPLE[start:start + rng.randrange(1, 40)]
        if SAMPLE.count(old) != 1:
            continue
        new = rng.choice(["", "z", old + "\n# note\n", old.upper(),
                          "    return fh.read()\n"])
        hunks, cost = encode_edit(SAMPLE, start, old, new, tok, index)
        if cost == float("inf"):
            continue
        want = SAMPLE[:start] + new + SAMPLE[start + len(old):]
        assert apply_script(SAMPLE, parse(serialize(hunks))) == want


def test_encoder_beats_search_replace_on_a_long_quote():
    """The real pattern: a big block quoted to be unique, one line changed."""
    from editfloor.editfmt import baseline_tokens
    tok = counter()
    text = SAMPLE + "# tail" + chr(10) + SAMPLE.replace("def load", "def reload")
    old = SAMPLE
    new = SAMPLE.replace("return fh.read()", "return fh.read().strip()")
    start = text.index(old)
    hunks, cost = encode_edit(text, start, old, new, tok, FileIndex(text))
    assert apply_script(text, parse(serialize(hunks))) == (
        text[:start] + new + text[start + len(old):])
    # Quoting the whole block twice costs more than twice what naming the
    # one changed line and typing its replacement costs.
    assert cost * 2 < baseline_tokens(old, new, tok)


def test_no_op_edit_encodes_to_nothing():
    tok = counter()
    hunks, cost = encode_edit(SAMPLE, 0, "def load", "def load", tok)
    assert hunks == [] and cost == 0.0
