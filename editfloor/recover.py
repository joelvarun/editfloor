"""Recover ground-truth edits from Claude Code session transcripts.

A transcript records every tool call and result, which is enough to replay
what the files looked like. `Write` gives a file's full contents, a `Read`
result gives them in ``cat -n`` form, and each `Edit` mutates the state the
previous records established.

An edit is kept only when its ``old_string`` occurs exactly once in the
reconstructed file. That is the same condition the real tool enforces, so
meeting it certifies the reconstruction: a drifted state would almost never
contain the model's quoted text exactly once. Edits that fail the check are
dropped rather than repaired, because a wrong file state would silently
corrupt every anchor measured against it.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from glob import glob

CAT_N = re.compile(r"^\s*(\d+)\t(.*)$")

DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), ".claude", "projects")


@dataclass
class EditCase:
    """One validated edit: the file as it was, and the replacement made."""
    session: str
    path: str
    text: str
    start: int
    old: str
    new: str

    @property
    def expected(self) -> str:
        return self.text[:self.start] + self.new + self.text[self.start + len(self.old):]


def _strip_cat_n(body: str) -> str | None:
    """Undo the ``cat -n`` prefixes a Read result carries.

    Returns None when the body does not look like numbered file content, so
    truncated or diagnostic results do not become bogus file states.
    """
    out, good, bad = [], 0, 0
    for line in body.split("\n"):
        m = CAT_N.match(line)
        if m:
            out.append(m.group(2))
            good += 1
        else:
            bad += 1
    if good < 3 or bad > good * 0.3:
        return None
    return "\n".join(out)


def _result_text(block: dict) -> str:
    body = block.get("content")
    if isinstance(body, str):
        return body
    if isinstance(body, list):
        return " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    return ""


def iter_session(path: str):
    """Yield validated `EditCase` objects from one transcript file."""
    session = os.path.splitext(os.path.basename(path))[0]
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return

    state: dict[str, str] = {}
    pending: dict[str, tuple] = {}
    for raw in lines:
        if '"tool_use"' not in raw and '"tool_result"' not in raw:
            continue
        try:
            record = json.loads(raw)
        except ValueError:
            continue
        content = (record.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")

            if kind == "tool_use":
                name = block.get("name")
                args = block.get("input") or {}
                pending[block.get("id")] = (name, args)
                if name == "Write" and isinstance(args.get("content"), str):
                    state[args.get("file_path")] = args["content"]
                elif name == "Edit":
                    case = _take_edit(session, state, args)
                    if case is not None:
                        yield case

            elif kind == "tool_result":
                entry = pending.get(block.get("tool_use_id"))
                if not entry or entry[0] != "Read" or block.get("is_error"):
                    continue
                args = entry[1]
                path_ = args.get("file_path")
                if not isinstance(path_, str) or args.get("offset") or args.get("limit"):
                    continue
                if path_ in state:
                    # Trust the state already replayed over a re-read, whose
                    # line numbering may have been elided in the transcript.
                    continue
                body = _strip_cat_n(_result_text(block))
                if body is not None:
                    state[path_] = body


def _take_edit(session: str, state: dict, args: dict) -> EditCase | None:
    path = args.get("file_path")
    old = args.get("old_string")
    new = args.get("new_string")
    if not (isinstance(path, str) and isinstance(old, str) and isinstance(new, str)):
        return None
    text = state.get(path)
    if text is None:
        return None
    hits = text.count(old)
    if hits != 1:
        if hits > 1 and args.get("replace_all"):
            state[path] = text.replace(old, new)
        return None
    start = text.index(old)
    state[path] = text[:start] + new + text[start + len(old):]
    return EditCase(session=session, path=path, text=text, start=start, old=old, new=new)


def iter_corpus(root: str = DEFAULT_ROOT, limit: int | None = None):
    """Yield validated edits across every transcript under ``root``."""
    seen = 0
    for path in sorted(glob(os.path.join(root, "*", "*.jsonl"))):
        for case in iter_session(path):
            yield case
            seen += 1
            if limit is not None and seen >= limit:
                return
