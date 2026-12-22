#!/usr/bin/env python3
"""
Per-lineage essentiality and removability.

    python run_cell_states.py --data-dir data/raw --out results/

Answers the second half of the question: how do a cell's genomic
requirements change across cell states?

Dependency fractions are recomputed within each lineage, so a lineage with
few screened lines carries wide uncertainty and makes fewer confident claims
rather than loud ones on thin evidence.

Produces:
    lineage_dependency_matrix.csv  genes x lineages dependency fractions
    lineage_selective_genes.csv    required in one lineage, not the rest
    region_agreement.csv           per window, how many lineages agree
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.load import load_matrix
from src.regions import (
    load_gene_coords, load_biotypes, filter_to_biotypes, score_windows,
)
from src.cell_states import (
    load_lineages, labels_by_lineage, dependency_matrix,
    lineage_selective_genes, region_agreement,
    min_lines_for_certainty, powered_lineages,
)

# Lineage dependencies that are established in the literature. Recovering
# them is a check that the lineage split is working, in the same spirit as
# the ribosome/olfactory-receptor controls on the genome-wide labels.
KNOWN_LINEAGE_DEPENDENCIES = {
    "SOX10": "Skin (melanoma)",
    "MITF": "Skin (melanoma)",
    "PAX8": "Ovary / Kidney",
    "GATA3": "Breast",
    "FOXA1": "Breast / Prostate",
    "CTNNB1": "Colorectal (WNT-driven)",
    "MYB": "Blood (leukaemia)",
    "SPI1": "Blood (myeloid)",
    "GATA1": "Blood (erythroid)",
    "TP63": "Squamous lineages",
    "NKX2-1": "Lung (adenocarcinoma)",
    "IRF4": "Blood (myeloma)",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="data/raw")
    ap.add_argument("--out", default="results")
    ap.add_argument("--coords", default="data/ref/gene_coords.tsv")
    ap.add_argument("--biotypes", default="data/ref/biotypes.tsv")
    ap.add_argument("--min-lines", type=int, default=20,
                    help="Minimum screened lines for a lineage to be used.")
    ap.add_argument("--window-kb", type=int, default=1000)
    args = ap.parse_args(argv)

    data_dir, out = Path(args.data_dir), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model_path = data_dir / "Model.csv"
    if not model_path.exists():
        print(f"ERROR: {model_path} not found. Download Model.csv from the "
              f"same DepMap release as your other files.")
        return 1

    print("Loading CRISPRGeneEffect.csv ...")
    gene_effect = load_matrix(data_dir / "CRISPRGeneEffect.csv")
    lineages = load_lineages(model_path, min_lines=args.min_lines)

    shared = set(gene_effect.index) & set(lineages.index)
    print(f"  {len(gene_effect):,} screened lines, "
          f"{len(shared):,} with a usable lineage")

    counts = lineages.loc[sorted(shared)].value_counts()
    print(f"\n{len(counts)} lineages with >= {args.min_lines} lines:")
    for name, n in counts.items():
        print(f"  {name:<34} {n:>4}")

    per_lineage = labels_by_lineage(gene_effect, lineages,
                                    min_lines=args.min_lines)

    mat = dependency_matrix(per_lineage)
    mat.to_csv(out / "lineage_dependency_matrix.csv")
    print(f"\ndependency matrix: {mat.shape[0]:,} genes x {mat.shape[1]} lineages")

    # --- lineage-selective genes ------------------------------------------
    selective = lineage_selective_genes(per_lineage)
    selective.to_csv(out / "lineage_selective_genes.csv")
    print(f"\nlineage-selective genes: {len(selective):,}")
    print("  strongest:")
    for gene, r in selective.head(12).iterrows():
        print(f"    {gene:<10} {r.top_lineage:<28} "
              f"{r.dependency_in_top:.2f} vs {r.median_dependency:.2f} median")

    found = [g for g in KNOWN_LINEAGE_DEPENDENCIES if g in selective.index]
    print(f"\n  known lineage dependencies recovered: "
          f"{len(found)}/{len(KNOWN_LINEAGE_DEPENDENCIES)}")
    for g in found:
        print(f"    {g:<8} -> {selective.loc[g, 'top_lineage']:<28} "
              f"(expected {KNOWN_LINEAGE_DEPENDENCIES[g]})")
    missing = [g for g in KNOWN_LINEAGE_DEPENDENCIES if g not in selective.index]
    if missing:
        print(f"    not recovered: {', '.join(missing)}")

    # --- per-lineage regions ----------------------------------------------
    coords = load_gene_coords(args.coords)
    if Path(args.biotypes).exists():
        coords = filter_to_biotypes(coords, load_biotypes(args.biotypes))

    print(f"\nscoring {args.window_kb} kb windows per lineage ...")
    windows = {name: score_windows(lab, coords, window_bp=args.window_kb * 1000)
               for name, lab in per_lineage.items()}

    # Only lineages with enough screened lines can certify anything. An
    # underpowered lineage is silent, not dissenting, and counting it as
    # disagreement would make every region look state-specific.
    need = min_lines_for_certainty()
    powered = powered_lineages(lineages.loc[sorted(shared)])
    print(f"\nA lineage needs >= {need} screened lines to certify a region "
          f"at the 5% threshold.")
    print(f"  {len(powered)} of {len(counts)} lineages qualify: "
          f"{', '.join(powered)}")
    underpowered = [c for c in counts.index if c not in set(powered)]
    if underpowered:
        print(f"  {len(underpowered)} cannot certify any region at any "
              f"confidence, whatever the biology:")
        print(f"    {', '.join(underpowered)}")

    agree = region_agreement(windows, powered=powered)
    agree.to_csv(out / "region_agreement.csv", index=False)

    n = len(agree)
    everywhere = int(agree["removable_everywhere"].sum())
    specific = int(agree["state_specific"].sum())
    never = n - everywhere - specific
    print(f"\n{n:,} windows scored in at least one powered lineage")
    print(f"  removable in EVERY lineage : {everywhere:,} ({everywhere/n:.1%})"
          "   <- the state-independent floor")
    print(f"  removable in SOME lineages : {specific:,} ({specific/n:.1%})"
          "   <- requirements that depend on cell state")
    print(f"  removable in NO lineage    : {never:,} ({never/n:.1%})")

    print(f"\nWrote lineage_dependency_matrix.csv, lineage_selective_genes.csv "
          f"and region_agreement.csv to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
