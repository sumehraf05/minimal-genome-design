#!/usr/bin/env python3
"""
Score genomic regions for removability.

    python run_regions.py --labels results/gene_labels.csv --out results/

Takes the per-gene essentiality labels and asks the genome-design question:
which contiguous stretches of the genome could be removed together, how
confident are we, and what missing data limits the answer.

Three numbers come out of every window, and the gap between the optimistic
and strict counts is the point: it is the cost of admitting uncertainty.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.regions import (
    load_gene_coords, load_biotypes, filter_to_biotypes,
    score_windows, summarise,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", default="results/gene_labels.csv")
    ap.add_argument("--coords", default="data/ref/gene_coords.tsv")
    ap.add_argument("--biotypes", default="data/ref/biotypes.tsv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--window-kb", type=int, default=1000)
    args = ap.parse_args(argv)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    window_bp = args.window_kb * 1000

    labels = pd.read_csv(args.labels, index_col=0)
    coords = load_gene_coords(args.coords)
    print(f"genes with labels: {len(labels):,}")
    print(f"genes with coordinates: {len(coords):,}")

    # Restrict to what a CRISPR knockout screen can actually speak to.
    # Without this, pseudogenes and lncRNAs count as 'untested' and almost
    # every window looks unsafe for reasons that have nothing to do with the
    # evidence.
    if Path(args.biotypes).exists():
        coords = filter_to_biotypes(coords, load_biotypes(args.biotypes))
        print(f"protein-coding with coordinates: {len(coords):,}")
        gap = len(set(coords.index) - set(labels.index))
        print(f"protein-coding but unscreened: {gap:,}   <- the real data gap")
    else:
        print("WARNING: no biotype file; non-coding genes will count as "
              "untested and the strict call will be far too conservative.")

    windows = score_windows(labels, coords, window_bp=window_bp)
    s = summarise(windows)

    print(f"\n{args.window_kb} kb windows: {s['n_windows']:,}")
    print(f"  removable, ignoring uncertainty : {s['removable_optimistic']:,} "
          f"({s['removable_optimistic']/s['n_windows']:.1%})")
    print(f"  removable, with uncertainty     : {s['removable_strict']:,} "
          f"({s['removable_strict']/s['n_windows']:.1%})")
    print(f"  lost to uncertainty or data gaps: "
          f"{s['blocked_by_uncertainty_or_gaps']:,}")
    print(f"  windows holding unscreened genes: "
          f"{s['windows_with_unscreened_genes']:,}")

    windows.to_csv(out / f"windows_{args.window_kb}kb.csv", index=False)

    # Contiguous runs of removable windows are the candidate deletions; a
    # single isolated window is not a design.
    windows["_run"] = (~windows["removable"]).cumsum()
    runs = (windows[windows["removable"]]
            .groupby(["chrom", "_run"])
            .agg(n_windows=("window", "size"),
                 start=("start", "min"),
                 n_genes=("n_genes", "sum"))
            .reset_index(drop=False))
    runs["span_mb"] = runs["n_windows"] * args.window_kb / 1000
    runs["end"] = runs["start"] + runs["n_windows"] * window_bp
    runs = runs.sort_values("span_mb", ascending=False)
    runs[["chrom", "start", "end", "span_mb", "n_genes"]].to_csv(
        out / "candidate_regions.csv", index=False)

    print("\nlargest candidate removable regions:")
    for _, r in runs.head(10).iterrows():
        print(f"  chr{r.chrom}:{r.start/1e6:.0f}-{r.end/1e6:.0f} Mb"
              f"   {r.span_mb:.0f} Mb, {int(r.n_genes)} protein-coding genes")

    print(f"\nWrote {out}/windows_{args.window_kb}kb.csv and "
          f"{out}/candidate_regions.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
