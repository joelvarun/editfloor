"""Render docs/before_after.png from results/bench.json.

Left panel is the headline: what one file edit costs in output tokens under
each format. Right panel is the honesty check: the same ratio computed per
session, so a single large session cannot be carrying the result.

Run: python scripts/make_chart.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e4e3df"
EXISTING = "#8a8a83"   # neutral: formats that already exist
OURS = "#2a78d6"       # accent: what this project encodes

ARMS = [
    ("unified3", "unified diff, 3 lines of context", EXISTING),
    ("str_replace", "search / replace, as emitted", EXISTING),
    ("anchored", "anchored hunk", OURS),
    ("editfloor", "editfloor: anchored plus citations", OURS),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/bench.json")
    ap.add_argument("--out", default="docs/before_after.png")
    args = ap.parse_args()

    if not os.path.exists(args.results):
        print("no results at %s; run scripts/run_bench.py first" % args.results,
              file=sys.stderr)
        return 2
    with open(args.results, encoding="utf-8") as fh:
        report = json.load(fh)
    p = report["primary"]
    means = p["mean_tokens"]
    sessions = sorted(p["per_session_ratio"]["values"])
    pooled = p["ratio_vs_str_replace"]["editfloor"]

    fig, (ax, bx) = plt.subplots(
        1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.5, 1.0]})
    fig.patch.set_facecolor(SURFACE)

    # ---- left: cost per edit under each format
    ax.set_facecolor(SURFACE)
    labels = [a[1] for a in ARMS]
    values = [means[a[0]] for a in ARMS]
    colors = [a[2] for a in ARMS]
    ypos = list(range(len(ARMS)))[::-1]

    ax.barh(ypos, values, height=0.58, color=colors, zorder=3)
    for y, v in zip(ypos, values):
        ax.text(v + 6, y, "%.0f" % v, va="center", ha="left",
                fontsize=11.5, color=INK, fontweight="bold", zorder=4)

    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    ax.set_xlabel("mean output tokens per edit", fontsize=10, color=INK_SOFT)
    ax.set_xlim(0, max(values) * 1.20)
    ax.set_ylim(-0.6, len(ARMS) - 0.4)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", colors=INK_SOFT, labelsize=9.5, length=0)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("What one file edit costs to specify",
                 fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=12)

    # The two arms that matter, called out where the eye already is.
    ax.text(means["editfloor"] * 1.26, 0,
            "%.2fx fewer output tokens\nthan search / replace" % pooled,
            fontsize=10.5, color=OURS, fontweight="bold",
            va="center", ha="left")

    # ---- right: the same ratio, one point per session
    bx.set_facecolor(SURFACE)
    yy = list(range(len(sessions)))
    bx.axvline(1.0, color=INK_SOFT, linewidth=1.4, zorder=2)
    bx.text(1.0, len(sessions) - 0.2, " no change", fontsize=9, color=INK_SOFT,
            va="top", ha="left")
    bx.axvline(pooled, color=OURS, linewidth=1.4, linestyle=(0, (4, 3)), zorder=2)
    bx.text(pooled, len(sessions) - 0.2, " pooled %.2fx" % pooled, fontsize=9,
            color=OURS, va="top", ha="left", fontweight="bold")

    bx.scatter(sessions, yy, s=46, color=OURS, zorder=4,
               edgecolors=SURFACE, linewidths=1.2)
    bx.set_xlim(0.9, max(sessions) * 1.07)
    bx.set_ylim(-0.8, len(sessions) - 0.2)
    bx.set_yticks([])
    bx.set_xlabel("tokens saved, as a factor", fontsize=10, color=INK_SOFT)
    bx.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    bx.set_axisbelow(True)
    bx.tick_params(axis="x", colors=INK_SOFT, labelsize=9.5, length=0)
    for side in ("top", "right", "left", "bottom"):
        bx.spines[side].set_visible(False)
    bx.set_title("One point per session, all %d of them" % len(sessions),
                 fontsize=12.5, color=INK, fontweight="bold", loc="left", pad=12)
    bx.annotate("worst session %.2fx" % min(sessions),
                xy=(min(sessions), 0), xytext=(min(sessions) + 0.12, 2.4),
                fontsize=9.5, color=INK_SOFT,
                arrowprops=dict(arrowstyle="-", color=INK_SOFT, linewidth=1.1,
                                shrinkA=2, shrinkB=3))

    fig.suptitle(
        "%d real agent edits from %d sessions, every encoded edit verified byte identical"
        % (p["edits"], p["sessions"]),
        fontsize=10.5, color=INK_SOFT, y=0.985, x=0.012, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=170, facecolor=SURFACE)
    print("wrote %s" % args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
