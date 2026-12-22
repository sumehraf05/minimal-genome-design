"""
Scoring genomic regions for removability.

Single-gene essentiality answers "can this gene go?". Genome design asks a
harder question: which *contiguous stretches* of the genome can be removed
together, and how confident are we? This module takes the per-gene labels and
rolls them up onto fixed-width genomic windows.

The logic that matters: a region is only as removable as its least
dispensable gene. One pan-essential gene anywhere in a window makes the whole
window undeletable, so the window's score is driven by its maximum
dependency, not its average. Averaging would let a window full of dispensable
genes hide a single lethal one.

Three quantities come out of each window, matching the three things a genome
design has to state:

    removability   can this region go?            max dependency across genes
    uncertainty    how sure are we?               Wilson upper bound on that max
    missing data   what would change the answer?  genes in the window never screened
"""

from __future__ import annotations

import math

import pandas as pd

# Standard human chromosomes. Scaffolds and patches are dropped: they are not
# coherent targets for deletion and would create meaningless windows.
STANDARD_CHROMOSOMES = [str(i) for i in range(1, 23)] + ["X", "Y"]

DEFAULT_WINDOW_BP = 1_000_000
REMOVABLE_MAX_DEPENDENCY = 0.05   # no gene required in more than 5% of lines


def load_gene_coords(path) -> pd.DataFrame:
    """
    Load a BioMart export of gene coordinates.

    Expects the default BioMart column titles. Genes on scaffolds, patches and
    alternative haplotypes are dropped, as are rows without a gene name.
    """
    df = pd.read_csv(path, sep="\t")
    rename = {
        "Gene name": "gene",
        "Chromosome/scaffold name": "chrom",
        "Gene start (bp)": "start",
        "Gene end (bp)": "end",
    }
    missing = set(rename) - set(df.columns)
    if missing:
        raise ValueError(
            f"gene coordinate file missing columns: {sorted(missing)}. "
            f"Found: {list(df.columns)}"
        )
    df = df.rename(columns=rename)[["gene", "chrom", "start", "end"]]

    df = df.dropna(subset=["gene", "chrom", "start", "end"])
    df["chrom"] = df["chrom"].astype(str)
    df = df[df["chrom"].isin(STANDARD_CHROMOSOMES)]
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)

    # A handful of gene names map to several loci; keep the longest span so
    # one gene lands in exactly one window.
    df["span"] = df["end"] - df["start"]
    df = (df.sort_values("span", ascending=False)
            .drop_duplicates(subset="gene", keep="first")
            .drop(columns="span"))
    return df.set_index("gene").sort_values(["chrom", "start"])


def load_biotypes(path) -> pd.Series:
    """
    Load a BioMart gene-biotype export as gene -> biotype.

    Biotype decides what counts as a data gap. A CRISPR knockout screen
    targets protein-coding genes, so a pseudogene or lncRNA with no screen
    data is out of the assay's scope, while a protein-coding gene with no
    screen data is a genuine hole in the evidence. Treating the two alike
    makes almost every window look untested and hides the real gap.
    """
    df = pd.read_csv(path, sep="\t")
    if df.shape[1] < 2:
        raise ValueError(f"biotype file needs two columns, found {list(df.columns)}")
    df = df.iloc[:, :2]
    df.columns = ["gene", "biotype"]
    df = df.dropna()
    return df.drop_duplicates(subset="gene").set_index("gene")["biotype"]


def filter_to_biotypes(coords: pd.DataFrame, biotypes: pd.Series,
                       keep=("protein_coding",)) -> pd.DataFrame:
    """Restrict gene coordinates to the biotypes the screen can speak to."""
    keep = set(keep)
    mapped = coords.index.map(biotypes)
    return coords[pd.Series(mapped, index=coords.index).isin(keep)]


def assign_windows(coords: pd.DataFrame, window_bp: int = DEFAULT_WINDOW_BP) -> pd.DataFrame:
    """
    Place each gene in a fixed-width window, keyed by its midpoint.

    The midpoint is used rather than the start so that a long gene is assigned
    to the window it mostly occupies.
    """
    if window_bp <= 0:
        raise ValueError("window_bp must be positive")

    out = coords.copy()
    midpoint = (out["start"] + out["end"]) // 2
    out["window_index"] = midpoint // window_bp
    out["window"] = (out["chrom"].astype(str) + ":"
                     + (out["window_index"] * window_bp).astype(str) + "-"
                     + ((out["window_index"] + 1) * window_bp).astype(str))
    return out


def wilson_upper_bound(successes: float, n: float, z: float = 1.96) -> float:
    """
    Upper bound of the Wilson score interval for a proportion.

    Used on a gene's dependency fraction so that "dispensable" claims carry
    their own uncertainty. A gene called dispensable across 1,100 cell lines
    and one called dispensable across 300 are not equally safe to delete, and
    a point estimate cannot tell them apart.
    """
    if n <= 0:
        return 1.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(max(p * (1 - p) / n + z * z / (4 * n * n), 0.0))
    return min(1.0, (centre + margin) / denom)


def score_windows(
    labels: pd.DataFrame,
    coords: pd.DataFrame,
    window_bp: int = DEFAULT_WINDOW_BP,
    removable_threshold: float = REMOVABLE_MAX_DEPENDENCY,
    min_genes: int = 1,
) -> pd.DataFrame:
    """
    Roll per-gene essentiality up onto genomic windows.

    `labels` is the table from labels.build_labels; `coords` comes from
    load_gene_coords. Genes with coordinates but no screen data are counted as
    unscreened rather than dropped, because they are exactly the genes that
    would invalidate a design.

    Returns one row per window:
        n_genes             genes located in the window
        n_scored            genes with screen data
        n_unscreened        genes with no screen data  (the missing-data term)
        max_dependency      highest dependency fraction in the window
        limiting_gene       which gene that was
        max_dependency_ub   Wilson upper bound on it  (the uncertainty term)
        n_pan_essential     pan-essential genes in the window
        removable           max_dependency below threshold AND nothing unscreened
        removable_optimistic  same, ignoring unscreened genes
    """
    placed = assign_windows(coords, window_bp)
    joined = placed.join(labels, how="left")

    rows = []
    for window, grp in joined.groupby("window", sort=False):
        if len(grp) < min_genes:
            continue

        scored = grp.dropna(subset=["dependency_fraction"])
        n_unscreened = len(grp) - len(scored)

        if scored.empty:
            rows.append({
                "window": window, "chrom": grp["chrom"].iloc[0],
                "start": int(grp["window_index"].iloc[0] * window_bp),
                "n_genes": len(grp), "n_scored": 0, "n_unscreened": n_unscreened,
                "max_dependency": float("nan"), "limiting_gene": None,
                "max_dependency_ub": 1.0, "n_pan_essential": 0,
                "removable": False, "removable_optimistic": False,
            })
            continue

        worst = scored["dependency_fraction"].idxmax()
        max_dep = float(scored.loc[worst, "dependency_fraction"])
        n_lines = float(scored.loc[worst, "n_lines_screened"])
        ub = wilson_upper_bound(max_dep * n_lines, n_lines)

        rows.append({
            "window": window,
            "chrom": grp["chrom"].iloc[0],
            "start": int(grp["window_index"].iloc[0] * window_bp),
            "n_genes": len(grp),
            "n_scored": len(scored),
            "n_unscreened": n_unscreened,
            "max_dependency": max_dep,
            "limiting_gene": worst,
            "max_dependency_ub": ub,
            "n_pan_essential": int(scored["is_pan_essential"].sum()),
            # Strict: the upper bound must clear the threshold, and every gene
            # in the window must actually have been tested.
            "removable": bool(ub < removable_threshold and n_unscreened == 0),
            "removable_optimistic": bool(max_dep < removable_threshold),
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["chrom", "start"]).reset_index(drop=True)


def summarise(windows: pd.DataFrame) -> dict:
    """Headline numbers for a window scoring run."""
    if windows.empty:
        return {"n_windows": 0}

    strict = int(windows["removable"].sum())
    optimistic = int(windows["removable_optimistic"].sum())
    return {
        "n_windows": len(windows),
        "removable_strict": strict,
        "removable_optimistic": optimistic,
        # The gap between the two is the price of uncertainty and untested
        # genes -- regions that look deletable until you ask how sure you are.
        "blocked_by_uncertainty_or_gaps": optimistic - strict,
        "total_bp_removable_strict": int(
            strict * (windows["start"].diff().dropna().mode().iloc[0]
                      if len(windows) > 1 else 0)
        ),
        "windows_with_unscreened_genes": int((windows["n_unscreened"] > 0).sum()),
        "median_genes_per_window": float(windows["n_genes"].median()),
    }
