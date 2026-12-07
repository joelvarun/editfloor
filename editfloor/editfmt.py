"""The compact edit format, and an applier that refuses to guess.

A script is a sequence of hunks. Each hunk names a position by an anchor,
deletes a run of characters there, and fills the gap with a program of two
record kinds: literal text the model types, and citations that copy a run of
the file the model has already read. Payloads are length-prefixed in
characters, so no byte of them needs escaping and a payload costs exactly the
tokens of the text itself.

    @ <alen> <dlen>     open a hunk: anchor is the next alen chars,
    <anchor>            delete dlen chars starting where the anchor ends
    + <ilen>            insert the next ilen chars literally
    <text>
    = <alen> <clen>     insert clen chars of the file, starting where this
    <anchor>            record's own anchor ends

Every anchor resolves against the file as it was *before* the edit, and must
occur there exactly once. That is the whole safety story: an ambiguous or
stale anchor raises instead of resolving to the wrong place, which is the
same failure mode a search/replace edit already has and no worse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .anchors import count_occurrences
from .cost import ENVELOPE_OVERHEAD, RECORD_OVERHEAD


class EditError(ValueError):
    """Raised when a script cannot be applied to the given text."""


@dataclass(frozen=True)
class Literal:
    """Text the model types out."""
    text: str

    def payload(self) -> str:
        return self.text


@dataclass(frozen=True)
class Cite:
    """A run of the pre-edit file, located by its own anchor."""
    anchor: str
    length: int

    def payload(self) -> str:
        return self.anchor


@dataclass
class Hunk:
    """One anchored splice."""
    anchor: str
    delete: int
    records: list = field(default_factory=list)


def resolve(text: str, anchor: str) -> int:
    """Character offset just past the single occurrence of ``anchor``.

    An empty anchor names the start of the file.
    """
    if anchor == "":
        return 0
    n = count_occurrences(text, anchor)
    if n == 0:
        raise EditError("anchor not found: %r" % anchor[:60])
    if n > 1:
        raise EditError("anchor occurs %d times, expected 1: %r" % (n, anchor[:60]))
    return text.index(anchor) + len(anchor)


def apply_script(text: str, hunks: list) -> str:
    """Apply ``hunks`` to ``text``.

    Anchors are resolved against ``text`` first and the splices are then made
    right to left, so one hunk can never move the position another names.
    """
    placed = []
    for h in hunks:
        start = resolve(text, h.anchor)
        end = start + h.delete
        if h.delete < 0 or end > len(text):
            raise EditError("hunk deletes past the end of the file")
        parts = []
        for rec in h.records:
            if isinstance(rec, Literal):
                parts.append(rec.text)
            elif isinstance(rec, Cite):
                at = resolve(text, rec.anchor)
                if at + rec.length > len(text):
                    raise EditError("citation reads past the end of the file")
                parts.append(text[at:at + rec.length])
            else:
                raise EditError("unknown record %r" % (rec,))
        placed.append((start, end, "".join(parts)))

    placed.sort()
    for (_, prev_end, _), (start, _, _) in zip(placed, placed[1:]):
        if start < prev_end:
            raise EditError("overlapping hunks")

    out = text
    for start, end, ins in reversed(placed):
        out = out[:start] + ins + out[end:]
    return out


def serialize(hunks: list) -> str:
    """Render a script in the wire format."""
    out = []
    for h in hunks:
        out.append("@ %d %d\n%s\n" % (len(h.anchor), h.delete, h.anchor))
        for rec in h.records:
            if isinstance(rec, Literal):
                out.append("+ %d\n%s\n" % (len(rec.text), rec.text))
            else:
                out.append("= %d %d\n%s\n" % (len(rec.anchor), rec.length, rec.anchor))
    return "".join(out)


def parse(script: str) -> list:
    """Inverse of `serialize`. Raises `EditError` on a malformed script."""
    hunks: list = []
    i = 0
    n = len(script)
    while i < n:
        nl = script.find("\n", i)
        if nl < 0:
            raise EditError("truncated header")
        header = script[i:nl].split()
        i = nl + 1
        if not header:
            raise EditError("empty header")
        sigil = header[0]
        try:
            nums = [int(x) for x in header[1:]]
        except ValueError:
            raise EditError("non-numeric header: %r" % (header,)) from None

        def take(count: int) -> str:
            nonlocal i
            if i + count + 1 > n or script[i + count] != "\n":
                raise EditError("payload of %d chars does not fit" % count)
            body = script[i:i + count]
            i += count + 1
            return body

        if sigil == "@":
            if len(nums) != 2:
                raise EditError("@ takes two numbers")
            hunks.append(Hunk(anchor=take(nums[0]), delete=nums[1]))
        elif sigil == "+":
            if len(nums) != 1:
                raise EditError("+ takes one number")
            if not hunks:
                raise EditError("record before any hunk")
            hunks[-1].records.append(Literal(take(nums[0])))
        elif sigil == "=":
            if len(nums) != 2:
                raise EditError("= takes two numbers")
            if not hunks:
                raise EditError("record before any hunk")
            hunks[-1].records.append(Cite(take(nums[0]), nums[1]))
        else:
            raise EditError("unknown sigil %r" % sigil)
    return hunks


def script_tokens(hunks: list, tok) -> int:
    """Output tokens of a script, counted on the text actually emitted."""
    total = ENVELOPE_OVERHEAD
    for h in hunks:
        total += RECORD_OVERHEAD + tok(str(h.delete)) + tok(h.anchor)
        for rec in h.records:
            total += RECORD_OVERHEAD + tok(rec.payload())
            if isinstance(rec, Cite):
                total += tok(str(rec.length))
    return total


def baseline_tokens(old: str, new: str, tok) -> int:
    """Output tokens of the same edit as a search/replace pair."""
    return ENVELOPE_OVERHEAD + tok(old) + tok(new)
