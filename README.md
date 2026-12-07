# editfloor

Agents pay output tokens to say where an edit goes. Measured on 3181 real edits, 7.9 out of every 8 of those tokens are not needed, and an exact encoder removes them.

## The problem

An agent changes a file by emitting text, and that text is **output tokens**: the
expensive half of an API call, and the only half produced one token at a time. So
the format an agent uses to express an edit sets both the price and the latency of
its edit loop.

The format in wide use is search/replace: send `old_string` and `new_string`, and
the tool swaps one for the other. It has a rule that makes it safe and expensive at
the same time. The quoted text must match **exactly once**, so a model that wants
to change one line inside a function that resembles another function has to quote
enough surrounding code to break the tie. It quotes that context blind, before
knowing how much is enough, so it over-quotes on purpose.

Then it pays a second time. The replacement repeats whatever the quoted block
keeps, which is usually most of it, so unchanged code is typed out again as output
tokens even though it is already sitting in the context window as input tokens that
were cheaper and very likely cached.

Nobody has measured what either of those costs, or what the floor is. The usual
alternative, a unified diff, is not obviously better: it repeats context lines too,
with a prefix character on every one.

## What it does

`editfloor` takes a file, a region to replace, and the replacement, and emits the
cheapest script that produces the same result.

- **`anchors`** computes the shortest substring of a file that ends at a given
  position and occurs there exactly once, which is the shortest unambiguous way to
  name that position. One suffix array pass answers every position in the file.
- **`encode`** solves two nested shortest paths: which changed runs should share a
  hunk, and whether each piece of the replacement should be typed out or cited from
  the file the model already read.
- **`editfmt`** applies a script, or refuses to. An anchor that is ambiguous or
  stale raises instead of resolving to the wrong place.
- **`recover`** rebuilds ground-truth edits from Claude Code session transcripts,
  and certifies each reconstruction by the same uniqueness rule the real tool uses.
- **`run_bench`** prices four formats against each other and verifies every encoded
  edit byte for byte.

## Why it is interesting

The usual framing of "diff formats for LLMs" is which format a model can be
persuaded to produce reliably. This asks a different question, which turns out to
have an exact answer: given the file, what is the cheapest unambiguous way to say
this edit at all, and how far above it is current practice.

The answer rests on two observations.

**Locating is nearly free and is being paid for anyway.** The shortest unique
anchor for a position is a short, exactly computable string: 8.7 tokens on average
across the corpus. Real edits spend 68.2 tokens on the same job. That is a 7.9x
over-quote, and it is not the model being careless: anything shorter is genuinely
ambiguous, and the model cannot know where the threshold is without computing it.
The tool can.

**The file is already in context, so retyping it is paying twice.** Any run of the
replacement that already exists in the file can be cited by its own anchor plus a
length, at a flat cost no matter how long the run is. That turns the second half of
the bill into a pointer. It fires on 23.5 percent of real edits.

Both pieces reduce to shortest paths, so the result is an optimum under a stated
cost model rather than a heuristic, and the model's own emitted edits are the
baseline rather than a straw man built for the occasion.

## Architecture

[FigJam board](https://www.figma.com/board/PR0ynmLgQxT7qRL9l3bAE4)

The diagram shows one edit travelling from a raw session transcript, through the
certification that makes it usable as ground truth, into the two nested dynamic
programs that price it, and out through the byte-exact check that decides whether
its saving counts.

```mermaid
graph TD
  A["file, old_string, new_string"] --> B["strip common prefix and suffix"]
  B --> C["line diff: changed runs"]
  C --> D["outer DP: group runs into hunks"]
  D --> E["inner DP: literal or citation"]
  E --> D
  F["suffix array: shortest unique anchor"] --> D
  F --> E
  D --> G["minimum cost script"]
  G --> H["apply and compare byte for byte"]
```

## Results

![Before vs After](docs/before_after.png)

The metric is **mean output tokens to specify one file edit**. The corpus is 3181
edits recovered from 105 Claude Code session transcripts on this machine, spanning
23 sessions. The baseline is not a reconstruction: it is the `old_string` and
`new_string` a frontier model actually emitted on real tasks, priced with
`o200k_base`.

| Format | Tokens per edit | Versus search/replace |
|---|---|---|
| Unified diff, 3 lines of context | 366.0 | 1.35x more |
| Search/replace, as emitted | 270.1 | baseline |
| Anchored hunk | 196.9 | 1.37x fewer |
| editfloor (anchored plus citations) | **172.9** | **1.56x fewer** |

Specifying the same 3181 edits costs 859,272 output tokens as search/replace and
549,924 as editfloor, a saving of 309,348 tokens, or 36.0 percent. Anchoring alone
accounts for most of it; citations add the rest.

The unified diff result is worth stating plainly, because it is the format most
often proposed as the cheaper alternative: it is **35.5 percent more expensive**
than search/replace, not less. Three lines of context above and below, each
carrying a prefix character, costs more than the quoting it was meant to replace.

Where the saving comes from, and what it is not:

- **Locating.** 68.2 tokens of `old_string` per edit do the work that 8.7 tokens of
  shortest unique anchor do, a 7.9x over-quote. This is the dominant term.
- **Citations** fire on 746 of 3181 edits (23.5 percent), copying 354 characters of
  the file on average when they fire.
- **Splitting an edit into several hunks almost never pays.** The outer DP is free
  to use as many hunks as it likes and chooses exactly one on 94.5 percent of
  edits. The flexibility is worth having, but the headline is not coming from it.

The right panel is the check that matters for a result averaged over a corpus: the
same ratio computed per session. All 23 sessions improve, the worst at 1.43x and
the best at 2.79x, with a median of 1.93x. The pooled 1.56x is lower than the
median because the largest sessions sit at the bottom of the range, so the headline
is the conservative number rather than the flattering one.

Three things were checked rather than assumed:

- **Correctness.** Every one of the 3181 encoded scripts was serialized, reparsed,
  applied to the pre-edit file, and compared against what the real search/replace
  produced. 3181 byte-identical, 0 failures, 1 edit where no position could be
  anchored and the encoder correctly declined.
- **Tokenizer.** Repeating the run under `cl100k_base` gives 1.561x against 1.563x,
  so the result is not an artefact of one BPE.
- **Search bounds.** The encoder bounds how many runs a hunk may merge and how many
  source positions a citation may consider. Raising both (8 to 32, and 128 to 1024)
  changed the cost of 0 of 600 edits, so the bounds are not what is limiting it.

One honest limit: the DP minimizes a separable cost that charges a literal record
the sum of its lines' token counts, while the script that gets emitted is priced by
encoding what it actually emits. A BPE can only merge tokens across a line
boundary, never split them, so the emitted script is never more expensive than the
DP predicted. Measured, it comes in at 0.998 of the predicted cost.

A second limit worth naming: this measures the floor and builds the encoder and
applier that reach it. It does not make a model emit minimal anchors unprompted.
The deployable path is the tool side, where the anchor is computable: resolve a
short anchor and report the minimal disambiguating extension instead of a bare
error, or annotate a file listing with each line's anchor so citing one is cheaper
than quoting it.

## How to run it

```bash
pip install -r requirements.txt

# One realistic edit, start to finish. Needs nothing but the repo.
python examples/demo_edit.py

# The test suite, including a brute-force check that every anchor is minimal.
python -m pytest tests -q

# The full benchmark over your own Claude Code transcripts.
python scripts/run_bench.py --out results/bench.json

# Redraw the chart from those results.
python scripts/make_chart.py

# Confirm the encoder's search bounds are not what is limiting it.
python scripts/sensitivity.py --limit 600
```

`run_bench.py` reads `~/.claude/projects/*/*.jsonl` by default. Point it elsewhere
with `--root`, cap the work with `--limit`, and skip the second tokenizer with
`--also none`. It needs no network beyond tiktoken's one-time BPE download, makes
no model calls, and writes nothing outside `results/`.

Using the encoder directly:

```python
from editfloor import apply_script, baseline_tokens, counter, serialize
from editfloor.encode import encode_edit

tok = counter()
text = open("some_file.py").read()
start = text.index(old)

hunks, cost = encode_edit(text, start, old, new, tok)
assert apply_script(text, hunks) == text[:start] + new + text[start + len(old):]
print(baseline_tokens(old, new, tok), "tokens becomes", cost)
print(serialize(hunks))
```

## Example output

`python examples/demo_edit.py` on a 26-line module with two near-identical
functions, changing the backoff in one of them:

```
file: 760 chars, 26 lines

search/replace    81 output tokens  (37 quoted + 40 replacement)
editfloor         32 output tokens  2.53x cheaper
byte identical result: True

the script it emits:
--------------------------------------------------------------
@ 74 0
der_id)
        except TransportError:
            time.sleep(2 ** attempt
+ 18
 + random.random()
--------------------------------------------------------------

shortest unique anchor for that position: 'der, retrying on transport errors."""' (8 tokens)
the quote a search/replace needs:          37 tokens

one character shorter ('er, retrying on transport errors."""') occurs 2 times, so it cannot be used
```

The last line is the whole argument in miniature. The model could not have used a
shorter quote, because a shorter one is genuinely ambiguous. It also could not have
known where that boundary was without computing it. The tool can compute it, in one
pass, for every position in the file at once.

`python scripts/run_bench.py` over the full corpus:

```
3181 edits from 23 sessions, 3181 verified byte exact, 0 failures
  str_replace    270.1 tokens/edit   1.00x
  unified3       366.0 tokens/edit   0.74x
  anchored       196.9 tokens/edit   1.37x
  editfloor      172.9 tokens/edit   1.56x
  locating: 68.2 tokens quoted vs 8.69 needed (7.9x over-quoted)
```

`python scripts/sensitivity.py --limit 600`:

```
sample: 600 edits
  MAX_MERGE=8   max_candidates=128        86068 tokens
  MAX_MERGE=32  max_candidates=1024       86068 tokens
  edits whose cost moved: 0 of 600
  the bounds are not binding on this sample
```

## Layout

```
editfloor/
  editfloor/
    anchors.py    suffix array, shortest unique substring, minimal anchors
    cost.py       the token cost model
    editfmt.py    the wire format, and an applier that refuses to guess
    encode.py     the two nested shortest paths
    recover.py    transcripts to certified ground-truth edits
  examples/
    demo_edit.py  one edit, start to finish, no transcripts needed
  scripts/
    run_bench.py     four formats, priced and verified
    sensitivity.py   are the search bounds binding
    make_chart.py    docs/before_after.png
  tests/
    test_editfloor.py
```

## License

MIT
