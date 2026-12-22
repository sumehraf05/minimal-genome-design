"""
Turning Chronos gene effect scores into essentiality labels.

DepMap's Chronos scores are scaled so that 0 means knocking the gene out had
no effect on growth and -1 is the median effect of a known common-essential
gene. A cell line is conventionally called dependent on a gene when its gene
effect drops below -0.5.

From that per-line call we derive, for each gene, the fraction of screened
cell lines that depend on it, and a three-way class:

    pan-essential  dependent in >= 90% of lines   (the human "core" gene set)
    selective      dependent in  1% - 90%         (context-specific)
    non-essential  dependent in  < 1%

The thresholds are arguments, not constants, because the pan-essential cutoff
is a convention rather than a fact and the results should be reported against
more than one value.
"""

from __future__ import annotations

import pandas as pd

DEPENDENCY_THRESHOLD = -0.5
PAN_ESSENTIAL_FRACTION = 0.90
NON_ESSENTIAL_FRACTION = 0.01


def dependency_fraction(
    gene_effect: pd.DataFrame,
    threshold: float = DEPENDENCY_THRESHOLD,
    min_lines: int = 50,
) -> pd.Series:
    """
    Fraction of screened cell lines dependent on each gene.

    NaNs are genuinely missing screens, not zeros, so the denominator is the
    number of lines actually screened for that gene. Genes screened in fewer
    than `min_lines` lines are dropped: a fraction over a handful of lines is
    too noisy to label.
    """
    screened = gene_effect.notna().sum(axis=0)
    dependent = (gene_effect < threshold).sum(axis=0)

    keep = screened >= min_lines
    frac = (dependent[keep] / screened[keep]).astype(float)
    frac.name = "dependency_fraction"
    return frac


def classify(
    frac: pd.Series,
    pan: float = PAN_ESSENTIAL_FRACTION,
    non: float = NON_ESSENTIAL_FRACTION,
) -> pd.Series:
    """Map dependency fractions onto the three-way essentiality class."""
    if not 0.0 <= non < pan <= 1.0:
        raise ValueError(f"need 0 <= non ({non}) < pan ({pan}) <= 1")

    out = pd.Series("selective", index=frac.index, dtype=object)
    out[frac >= pan] = "pan-essential"
    out[frac < non] = "non-essential"
    out.name = "essentiality_class"
    return out


def build_labels(
    gene_effect: pd.DataFrame,
    threshold: float = DEPENDENCY_THRESHOLD,
    pan: float = PAN_ESSENTIAL_FRACTION,
    non: float = NON_ESSENTIAL_FRACTION,
    min_lines: int = 50,
) -> pd.DataFrame:
    """
    Build the per-gene label table.

    Columns:
        dependency_fraction  fraction of lines dependent on the gene
        mean_gene_effect     mean Chronos score across screened lines
        sd_gene_effect       spread of the score across lines
        n_lines_screened     denominator behind dependency_fraction
        essentiality_class   pan-essential / selective / non-essential
        is_pan_essential     boolean form of the class, for binary models
    """
    frac = dependency_fraction(gene_effect, threshold, min_lines)
    genes = frac.index

    labels = pd.DataFrame({
        "dependency_fraction": frac,
        "mean_gene_effect": gene_effect[genes].mean(axis=0),
        "sd_gene_effect": gene_effect[genes].std(axis=0),
        "n_lines_screened": gene_effect[genes].notna().sum(axis=0),
    })
    labels["essentiality_class"] = classify(frac, pan, non)
    labels["is_pan_essential"] = labels["essentiality_class"] == "pan-essential"
    labels.index.name = "gene"
    return labels


def agreement_with_depmap(
    labels: pd.DataFrame, depmap_common_essentials: set[str]
) -> dict:
    """
    Compare our pan-essential calls against DepMap's own common-essential list.

    This is a sanity check on the labelling, not a performance metric: strong
    disagreement means the thresholds are wrong, not that we found something.
    """
    ours = set(labels.index[labels["is_pan_essential"]])
    theirs = {g for g in depmap_common_essentials if g in labels.index}

    overlap = ours & theirs
    union = ours | theirs
    return {
        "n_ours": len(ours),
        "n_depmap": len(theirs),
        "n_overlap": len(overlap),
        "jaccard": len(overlap) / len(union) if union else 0.0,
        "recall_of_depmap": len(overlap) / len(theirs) if theirs else 0.0,
        "ours_only": sorted(ours - theirs)[:25],
        "depmap_only": sorted(theirs - ours)[:25],
    }
