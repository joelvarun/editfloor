"""Token cost model for edit encodings.

Every number this project reports is a count of *output* tokens: the tokens a
model has to emit to specify an edit. Output tokens are the expensive half of
an API call and the only part that is produced one token at a time, so they
set both the price and the latency of an agent's edit loop. Input tokens are
cheaper and cacheable, which is the whole reason citing the file beats
retyping it.

There is no public BPE for the Claude models, so costs are measured with
tiktoken's o200k_base and re-checked against cl100k_base in the benchmark.
Byte counts are reported alongside so the result does not rest on one
tokenizer.
"""

from __future__ import annotations

import functools

#: Structural tokens a single record costs on top of its payload: the sigil,
#: the separating spaces and the newline that terminates the header.
RECORD_OVERHEAD = 4

#: Structural tokens charged once per edit for the tool-call envelope (the
#: field names and braces around the arguments). Charged to both the baseline
#: and the encoder, so it never moves the comparison.
ENVELOPE_OVERHEAD = 4


class TokenCounter:
    """Counts tokens with a bounded memo table.

    The benchmark asks for the token count of the same short strings many
    times (one anchor per candidate hunk per edit), so memoising is worth far
    more than the memory it costs. The cap keeps the table from growing into
    the file contents themselves.
    """

    def __init__(self, encoding: str = "o200k_base", cache_size: int = 300_000):
        import tiktoken

        self.name = encoding
        self._enc = tiktoken.get_encoding(encoding)
        self._cache: dict[str, int] = {}
        self._cache_size = cache_size

    def __call__(self, text: str) -> int:
        if not text:
            return 0
        hit = self._cache.get(text)
        if hit is not None:
            return hit
        n = len(self._enc.encode(text, disallowed_special=()))
        if len(self._cache) < self._cache_size:
            self._cache[text] = n
        return n

    def clear(self) -> None:
        self._cache.clear()


@functools.lru_cache(maxsize=4)
def counter(encoding: str = "o200k_base") -> TokenCounter:
    """Shared counter per encoding, so the BPE table is loaded once."""
    return TokenCounter(encoding)
