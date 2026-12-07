"""editfloor: the token floor of an agent file edit, and an encoder that reaches it.

An agent specifies a file edit by emitting text. That text is output tokens,
the expensive and serially decoded half of an API call. The search/replace
format in wide use makes the model retype two things it is already looking
at: enough surrounding context for the match to be unique, and the unchanged
parts of whatever it is replacing. Both are already in context as cheap,
cacheable input tokens.

This package measures what that costs and removes it. `anchors` computes the
shortest substring that names a position uniquely, `encode` solves for the
cheapest script of anchored hunks and citations, and `editfmt` applies the
result or refuses to.
"""

from .anchors import anchor_table, count_occurrences, minimal_anchor
from .cost import TokenCounter, counter
from .editfmt import (Cite, EditError, Hunk, Literal, apply_script,
                      baseline_tokens, parse, script_tokens, serialize)
from .encode import FileIndex, encode_edit

__version__ = "1.0.0"

__all__ = [
    "anchor_table", "count_occurrences", "minimal_anchor",
    "TokenCounter", "counter",
    "Cite", "EditError", "Hunk", "Literal", "apply_script", "baseline_tokens",
    "parse", "script_tokens", "serialize",
    "FileIndex", "encode_edit",
]
