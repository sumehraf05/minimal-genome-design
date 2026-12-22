#!/usr/bin/env python3
"""
End-to-end essentiality analysis.

    python run_analysis.py --data-dir data/raw --out results/

Steps:
  1. load the Chronos gene effect matrix and the expression matrix
  2. label each gene pan-essential / selective / non-essential
  3. check those labels against DepMap's own common-essential list
  4. build gene-level features that never touch the screen readout
  5. compare models against a majority and an expression-only baseline,
     scoring on held-out genes

Add --synthetic to run the whole thing on generated data, which is how the
pipeline is exercised without the DepMap download.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.load import load_matrix, load_common_essentials, align_cell_lines
from src.labels import build_labels, agreement_with_depmap
from src.features import build_features, join_features_and_labels
from src.model import run_comparison, report


def synthetic_data(n_genes: int = 800, n_lines: int = 150, seed: int = 0):
    """Generate a DepMap-shaped dataset with a real but noisy signal."""
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:04d}" for i in range(n_genes)]
    lines = [f"ACH-{i:06d}" for i in range(n_lines)]

    # Broadly expressed genes are more often essential, but imperfectly.
    breadth = rng.beta(1.5, 3.0, n_genes)
    p_essential = 1 / (1 + np.exp(-(6.0 * breadth - 3.2 + rng.normal(0, 0.8, n_genes))))

    effect = np.zeros((n_lines, n_genes))
    for j in range(n_genes):
        dependent = rng.random(n_lines) < p_essential[j]
        effect[:, j] = np.where(
            dependent, rng.normal(-1.0, 0.2, n_lines), rng.normal(0.0, 0.15, n_lines)
        )

    expression = (
        breadth[None, :] * 8.0 + rng.normal(0, 0.8, (n_lines, n_genes))
    ).clip(0)

    ge = pd.DataFrame(effect, index=pd.Index(lines, name="ModelID"), columns=genes)
    ex = pd.DataFrame(expression, index=pd.Index(lines, name="ModelID"), columns=genes)
    return ge, ex


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--synthetic", action="store_true",
                    help="Run on generated data instead of DepMap files.")
    ap.add_argument("--pan-threshold", type=float, default=0.90)
    args = ap.parse_args(argv)

    data_dir, out_dir = Path(args.data_dir), Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. load -----------------------------------------------------------
    if args.synthetic:
        print("Running on SYNTHETIC data -- results are not biology.\n")
        gene_effect, expression = synthetic_data()
        common_essentials = None
    else:
        ge_path = data_dir / "CRISPRGeneEffect.csv"
        ex_path = data_dir / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
        if not ge_path.exists():
            print(f"ERROR: {ge_path} not found. Run:\n"
                  f"  python -m src.download --out {data_dir}", file=sys.stderr)
            return 1
        print(f"Loading {ge_path.name} ...")
        gene_effect = load_matrix(ge_path)
        print(f"Loading {ex_path.name} ...")
        expression = load_matrix(ex_path)

        ce_path = data_dir / "CRISPRInferredCommonEssential.csv"
        common_essentials = load_common_essentials(ce_path) if ce_path.exists() else None

    print(f"  gene effect: {gene_effect.shape[0]} cell lines x "
          f"{gene_effect.shape[1]} genes")
    print(f"  expression : {expression.shape[0]} cell lines x "
          f"{expression.shape[1]} genes")

    # --- 1b. restrict both matrices to the same cell lines ----------------
    # Essentiality labels and expression features are both averages over cell
    # lines. Averaging them over *different* sets of lines would describe two
    # different cell populations and silently weaken the comparison, so the
    # analysis runs on the intersection. This also contains the damage if the
    # two files come from different DepMap releases.
    n_ge, n_ex = len(gene_effect.index), len(expression.index)
    gene_effect, expression = align_cell_lines(gene_effect, expression)
    shared = len(gene_effect.index)

    if shared == 0:
        print("ERROR: the two matrices share no cell lines. Check that both "
              "files come from the same DepMap release.", file=sys.stderr)
        return 1

    print(f"  shared     : {shared} cell lines "
          f"({shared / n_ge:.0%} of screened, {shared / n_ex:.0%} of profiled)")
    if shared < 0.5 * min(n_ge, n_ex):
        print("  WARNING: under half of either matrix is shared. This usually "
              "means the files come from different releases.")

    # --- 2. label ----------------------------------------------------------
    labels = build_labels(gene_effect, pan=args.pan_threshold)
    counts = labels["essentiality_class"].value_counts()
    print("\nEssentiality classes:")
    for cls in ("pan-essential", "selective", "non-essential"):
        n = int(counts.get(cls, 0))
        print(f"  {cls:<16} {n:>6}  ({n / len(labels):>5.1%})")
    labels.to_csv(out_dir / "gene_labels.csv")

    # --- 3. check labels against DepMap ------------------------------------
    if common_essentials:
        agree = agreement_with_depmap(labels, common_essentials)
        print(f"\nAgreement with DepMap's common essentials:")
        print(f"  ours {agree['n_ours']}, theirs {agree['n_depmap']}, "
              f"overlap {agree['n_overlap']}")
        print(f"  Jaccard {agree['jaccard']:.3f}, "
              f"recall of theirs {agree['recall_of_depmap']:.3f}")
        if agree["jaccard"] < 0.5:
            print("  WARNING: low agreement -- revisit the thresholds before "
                  "reading anything into the model.")

    # --- 4. features -------------------------------------------------------
    # Paralog buffering is the one feature here with a causal mechanism
    # behind it, so it is loaded whenever the table is present.
    paralog_path = Path("data/ref/paralogs.tsv")
    paralogs = None
    if paralog_path.exists():
        from src.load import load_paralogs
        paralogs = load_paralogs(paralog_path)
        print(f"\nparalog pairs loaded: {len(paralogs):,}")
    else:
        print("\nNOTE: no data/ref/paralogs.tsv -- running on expression "
              "features alone.")

    features = build_features(expression, paralogs=paralogs)
    data = join_features_and_labels(features, labels)
    print(f"\n{len(data)} genes with both features and labels")

    # --- 5. model ----------------------------------------------------------
    results = run_comparison(data)
    text = report(results)
    print(text)
    (out_dir / "model_comparison.txt").write_text(text + "\n")

    best, baseline = results[-1], next(
        (r for r in results if "expression only" in r.name), None
    )
    if baseline and best.average_precision <= baseline.average_precision + 0.01:
        print("\nNOTE: no model beat expression alone. That is a real result, "
              "not a bug -- report it as one.")

    print(f"\nWrote {out_dir}/gene_labels.csv and {out_dir}/model_comparison.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
