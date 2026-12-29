#!/usr/bin/env python3
"""Chart and table comparing the speed of each version, from version_speed.csv.

Usage:
    python visualizations/version_speed.py [--csv visualizations/version_speed.csv] \
        [--out visualizations/version_speed.png]

The CSV holds, per build and mode, every length that build solved from length 1 within its
10-minute run and the search time the program recorded for it. Prints the README tables
(Markdown) and writes the chart. Times past a run's end are estimated (marked ~); see extend().
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from generate_plots import apply_style  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))

# Builds in history order: label, commit, what changed, and which modes changed with it.
# A build whose algorithm did not change for a mode carries that mode's numbers forward.
BUILDS = [
    ("0.1.0", "01d5e42", "First full sweep with per-length timing", "cpu"),
    ("0.1.0 + is_complete", "837cabe", "Faster completeness check", "cpu"),
    ("0.1.0 + iterative", "04c5f15", "Iterative instead of recursive search", "cpu"),
    ("0.8.0", "dc54bc6", "Symmetry breaking", "cpu"),
    ("0.8.1", "9037ee8", "Efficiency improvements", "cpu"),
    ("0.9.0", "9dd198e", "Multi-threading", "cpu"),
    ("0.9.1", "4f5bcba", "GPU search", "gpu"),
    ("0.9.2", "bf2165e", "Larger GPU batches", "gpu"),
    ("0.9.3", "e3b44d0", "Keep only canonical rulers", "cpu gpu"),
    ("0.9.3 + GPU tuning", "b62e327", "GPU batch sizes per length", "gpu"),
    ("0.10.2", "cfa3370", "Bitset search with pruning on CPU and GPU", "cpu gpu"),
    ("0.10.2 + GPU split", "a1c5842", "Split the GPU tail into deeper prefixes", "gpu"),
    ("0.11.0", "03d6030", "Remaining efficiency improvements", "cpu gpu"),
    ("0.11.0 + GPU arrays", "fa351d8", "GPU arrays sized by segment count", "gpu"),
    ("0.11.0 + subgroups", "3abf559", "GPU subgroup operations", "gpu"),
    ("0.11.0 + multipliers", "b879270", "One ruler per multiplier orbit", "cpu gpu"),
    ("0.11.0 + residues", "e8f15fe", "Faster splitting, residue lower bound", "cpu gpu"),
    ("0.12.0", "e2f55cc", "Look-ahead bound", "cpu gpu"),
]
BUDGETS = [(6, "6 s"), (60, "1 min"), (600, "10 min")]
TARGETS = [85, 100]
RATIO_LENGTHS = 8  # estimate from the ratio to the next build over this many last lengths
MIN_RATIO_SECONDS = 0.2  # shorter lengths are dominated by fixed costs


def load(path):
    """{(commit, mode): sorted [(length, seconds)]}."""
    runs = defaultdict(list)
    with open(path) as fh:
        for row in csv.DictReader(fh):
            runs[(row["commit"], row["mode"])].append((int(row["length"]), float(row["seconds"])))
    return {k: sorted(v) for k, v in runs.items()}


def cumulative(lengths):
    """Lengths and the total search time to reach each, from length 1."""
    L = np.array([l for l, _ in lengths])
    return L, np.cumsum([t for _, t in lengths])


def reached(lengths, budget):
    """Largest length solved within `budget` seconds of search time."""
    L, cum = cumulative(lengths)
    ok = L[cum <= budget]
    return int(ok[-1]) if len(ok) else 0


def extend(runs, mode):
    """{commit: {length: (seconds, estimated)}} through max(TARGETS) for each run of a mode.

    Past the end of a run, each length takes the next measured build's time for it (itself
    measured or estimated) times the ratio between the two builds over their last
    RATIO_LENGTHS shared lengths. The newest build must measure every target length.
    """
    out, later = {}, None
    for _, commit, _, modes in reversed(BUILDS):
        if mode not in modes.split() or (commit, mode) not in runs:
            continue
        times = {l: (t, False) for l, t in runs[(commit, mode)]}
        last = max(times)
        if last < max(TARGETS):
            shared = [l for l, (t, _) in times.items() if t >= MIN_RATIO_SECONDS and l in later]
            shared = sorted(shared)[-RATIO_LENGTHS:]
            ratio = math.exp(np.mean([math.log(times[l][0] / later[l][0]) for l in shared]))
            for l in range(last + 1, max(TARGETS) + 1):
                times[l] = (later[l][0] * ratio, True)
        out[commit] = later = times
    return out


def time_to(times, target):
    """(seconds to solve lengths 1..target, whether any of it is estimated)."""
    parts = [v for l, v in times.items() if l <= target]
    return sum(t for t, _ in parts), any(e for _, e in parts)


def fmt_time(s, estimate):
    """Seconds as readable text; estimates get ~ and two significant figures."""
    units = [(365.25 * 86400, "years"), (86400, "days"), (3600, "h"), (60, "min"), (1, "s")]
    for size, name in units:
        if s >= size or name == "s":
            v = s / size
            text = f"{v:.2g}" if estimate else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
            if estimate and v >= 100:
                text = f"{v:,.0f}" if v < 1e6 else f"{v:.1e}"
            return ("~" if estimate else "") + f"{text} {name}"


def rows_for(runs, mode):
    """Table rows for a mode, carrying numbers forward for builds that left it unchanged."""
    rows, current, source, ext = [], None, None, extend(runs, mode)
    for label, commit, change, modes in BUILDS:
        measured = mode in modes.split()
        if measured and (commit, mode) in runs:
            current, source, times = runs[(commit, mode)], label, ext[commit]
        if current is None:
            continue
        cells = [str(reached(current, b)) for b, _ in BUDGETS]
        cells += [fmt_time(*time_to(times, t)) for t in TARGETS]
        if not measured:
            cells = [f"{c}†" for c in cells]
        rows.append([label, f"`{commit}`", change if measured else f"(same as {source})", *cells])
    return rows


def table(runs, mode):
    head = ["Build", "Commit", "Change", *[f"Length in {n}" for _, n in BUDGETS],
            *[f"1–{t}" for t in TARGETS]]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * 3 + ["---:"] * 5) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows_for(runs, mode)]
    return "\n".join(lines)


TICKS = [(0.01, "10 ms"), (1, "1 s"), (6, "6 s"), (60, "1 min"), (600, "10 min"), (3600, "1 h"),
         (86400, "1 day"), (30 * 86400, "1 month")]


def chart(runs, out):
    """Search time from length 1 against length reached; estimates to length 100 dashed."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for ax, mode, title in zip(axes, ["cpu", "gpu"], ["CPU (16 threads from 0.9.0)", "GPU"]):
        builds = [b for b in BUILDS if mode in b[3].split() and (b[1], mode) in runs]
        ext = extend(runs, mode)
        cmap = plt.get_cmap("plasma")
        for b, _ in BUDGETS:
            ax.axhline(b, color="#b0b0b0", lw=1, ls=":", zorder=1)
        for i, (label, commit, _, _) in enumerate(builds):
            color = cmap(0.05 + 0.88 * i / max(1, len(builds) - 1))
            L, cum = cumulative(runs[(commit, mode)])
            ax.plot(L, cum, color=color, lw=1.8, label=label)
            times = ext[commit]
            est = [l for l in sorted(times) if l >= L[-1] and l <= max(TARGETS)]
            if len(est) > 1:
                total = cum[-1] + np.cumsum([0] + [times[l][0] for l in est[1:]])
                ax.plot(est, total, color=color, lw=1.2, ls="--")
        ax.set_yscale("log")
        ax.set_xlim(30, 118)
        ax.set_ylim(1e-3, 1e7)
        ax.set_yticks([t for t, _ in TICKS], [n for _, n in TICKS])
        ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel("Length reached")
        ax.legend(loc="lower right", fontsize=8.5)
    axes[0].set_ylabel("Search time from length 1 (dashed: estimate)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=os.path.join(HERE, "version_speed.csv"))
    p.add_argument("--out", default=os.path.join(HERE, "version_speed.png"))
    args = p.parse_args()
    runs = load(args.csv)
    chart(runs, args.out)
    for mode in ["cpu", "gpu"]:
        print(f"\n{mode.upper()}\n\n{table(runs, mode)}")


main()
