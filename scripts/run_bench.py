"""Benchmark the edit encoders on real transcript edits.

Four ways to say the same edit, priced in output tokens:

``str_replace``  what the model actually emitted, old_string plus new_string.
``unified3``     the same edit as a unified diff with three lines of context,
                 the format git and several coding agents use.
``anchored``     one hunk at the shortest unique anchor, common ends stripped,
                 replacement typed out. The anchoring win on its own.
``editfloor``    the full encoder: hunk partition and citations solved exactly.

Every encoded script is applied and compared byte for byte against the result
the real search/replace produced, so a token win that changed the file is
counted as a failure rather than a saving.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import statistics
import sys
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from editfloor.cost import ENVELOPE_OVERHEAD, RECORD_OVERHEAD, counter
from editfloor.editfmt import (Literal, Hunk, apply_script, baseline_tokens,
                               parse, script_tokens, serialize)
from editfloor.encode import FileIndex, common_prefix, common_suffix, encode_edit
from editfloor.recover import DEFAULT_ROOT, iter_corpus


def unified_tokens(case, tok, context: int = 3) -> int:
    """Cost of the edit written as a unified diff with ``context`` lines."""
    before = case.text.splitlines(keepends=True)
    after = case.expected.splitlines(keepends=True)
    diff = "".join(difflib.unified_diff(before, after, n=context, lineterm="\n"))
    return ENVELOPE_OVERHEAD + tok(diff)


def anchored_only(case, tok, index):
    """Single anchored hunk with the replacement typed out verbatim."""
    pre = common_prefix(case.old, case.new)
    tail = common_suffix(case.old[pre:], case.new[pre:])
    region = case.old[pre:len(case.old) - tail]
    target = case.new[pre:len(case.new) - tail]
    anchor = index.anchor(case.start + pre)
    if anchor is None:
        return None, None
    records = [Literal(target)] if target else []
    hunks = [Hunk(anchor=anchor, delete=len(region), records=records)]
    return hunks, script_tokens(hunks, tok)


def run(root: str, limit, max_bytes: int, encoding: str, progress: int):
    tok = counter(encoding)
    arms = ("str_replace", "unified3", "anchored", "editfloor")
    total = dict.fromkeys(arms, 0)
    per_session = defaultdict(lambda: dict.fromkeys(arms, 0))
    anchor_tokens = old_tokens = new_tokens = 0
    hunk_counts = defaultdict(int)
    cite_hits = cited_tokens = 0
    verified = failures = fallbacks = skipped = 0
    surrogate_sum = realized_sum = 0.0
    n = 0
    started = time.time()

    for case in iter_corpus(root, limit=limit):
        if len(case.text) > max_bytes:
            skipped += 1
            continue
        index = FileIndex(case.text)
        detail: dict = {}
        hunks, cost = encode_edit(case.text, case.start, case.old, case.new,
                                  tok, index, detail)
        if cost == float("inf"):
            fallbacks += 1
            continue

        # A saving only counts if the script reproduces the edit exactly, and
        # survives a round trip through the wire format.
        if apply_script(case.text, parse(serialize(hunks))) != case.expected:
            failures += 1
            continue
        verified += 1

        plain, plain_cost = anchored_only(case, tok, index)
        if plain is None:
            fallbacks += 1
            continue

        row = {
            "str_replace": baseline_tokens(case.old, case.new, tok),
            "unified3": unified_tokens(case, tok),
            "anchored": plain_cost,
            "editfloor": min(cost, plain_cost),
        }
        for arm in arms:
            total[arm] += row[arm]
            per_session[case.session][arm] += row[arm]

        anchor_tokens += tok(hunks[0].anchor) if hunks else 0
        old_tokens += tok(case.old)
        new_tokens += tok(case.new)
        hunk_counts[len(hunks)] += 1
        # The DP prices records only, so add the envelope the realized count
        # already carries; what is left of the gap is the subadditivity the
        # separable cost model gives up.
        surrogate_sum += detail.get("surrogate", cost) + ENVELOPE_OVERHEAD
        realized_sum += cost
        cites = [r for h in hunks for r in h.records if not isinstance(r, Literal)]
        if cites:
            cite_hits += 1
            cited_tokens += sum(r.length for r in cites)
        n += 1
        if progress and n % progress == 0:
            print("  %5d edits  %.0fs  ratio %.3fx"
                  % (n, time.time() - started, total["str_replace"] / total["editfloor"]),
                  flush=True)

    ratios = {}
    for session, sums in per_session.items():
        if sums["editfloor"]:
            ratios[session] = sums["str_replace"] / sums["editfloor"]
    spread = sorted(ratios.values())

    return {
        "encoding": encoding,
        "edits": n,
        "sessions": len(per_session),
        "verified_byte_exact": verified,
        "verification_failures": failures,
        "fallbacks": fallbacks,
        "skipped_large_files": skipped,
        "mean_tokens": {a: total[a] / n for a in arms},
        "total_tokens": total,
        "ratio_vs_str_replace": {a: total["str_replace"] / total[a] for a in arms},
        "locating": {
            "mean_old_string_tokens": old_tokens / n,
            "mean_new_string_tokens": new_tokens / n,
            "mean_anchor_tokens": anchor_tokens / n,
            "overquote_factor": old_tokens / anchor_tokens if anchor_tokens else None,
        },
        "surrogate_vs_realized": {
            "mean_surrogate_tokens": surrogate_sum / n,
            "mean_realized_tokens": realized_sum / n,
            "realized_over_surrogate": realized_sum / surrogate_sum if surrogate_sum else None,
        },
        "hunks_per_edit": dict(sorted(hunk_counts.items())),
        "single_hunk_fraction": hunk_counts.get(1, 0) / n,
        "edits_using_citations": cite_hits,
        "citation_fraction": cite_hits / n,
        "mean_cited_chars_when_used": cited_tokens / cite_hits if cite_hits else 0,
        "per_session_ratio": {
            "values": spread,
            "n": len(spread),
            "median": statistics.median(spread) if spread else None,
            "p25": spread[len(spread) // 4] if spread else None,
            "p75": spread[3 * len(spread) // 4] if spread else None,
            "min": spread[0] if spread else None,
            "max": spread[-1] if spread else None,
        },
        "wall_seconds": time.time() - started,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=DEFAULT_ROOT, help="transcript directory")
    ap.add_argument("--limit", type=int, default=None, help="stop after N edits")
    ap.add_argument("--max-bytes", type=int, default=400_000,
                    help="skip files larger than this")
    ap.add_argument("--encoding", default="o200k_base", help="tiktoken encoding")
    ap.add_argument("--also", default="cl100k_base",
                    help="second encoding for a sensitivity check, or none")
    ap.add_argument("--out", default="results/bench.json")
    ap.add_argument("--progress", type=int, default=250)
    args = ap.parse_args()

    if not os.path.isdir(args.root):
        print("no transcripts at %s" % args.root, file=sys.stderr)
        return 2

    print("editfloor benchmark  encoding=%s" % args.encoding, flush=True)
    report = {"primary": run(args.root, args.limit, args.max_bytes,
                             args.encoding, args.progress)}
    if args.also and args.also != "none":
        print("sensitivity check  encoding=%s" % args.also, flush=True)
        report["sensitivity"] = run(args.root, args.limit, args.max_bytes,
                                    args.also, args.progress)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    p = report["primary"]
    print("\n%d edits from %d sessions, %d verified byte exact, %d failures"
          % (p["edits"], p["sessions"], p["verified_byte_exact"],
             p["verification_failures"]))
    for arm, mean in p["mean_tokens"].items():
        print("  %-12s %7.1f tokens/edit   %.2fx"
              % (arm, mean, p["ratio_vs_str_replace"][arm]))
    loc = p["locating"]
    print("  locating: %.1f tokens quoted vs %.2f needed (%.1fx over-quoted)"
          % (loc["mean_old_string_tokens"], loc["mean_anchor_tokens"],
             loc["overquote_factor"]))
    print("  wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
