"""
Essentiality and removability per cell state.

A single genome-wide label answers "what can any cell do without?". The
harder question is how that set changes between cell states: a region
dispensable in blood may be required in skin, and a design is only safe for
the states it was checked against.

Cell state here is lineage, from DepMap's Model.csv. Dependency fractions are
recomputed *within* each lineage, which means the denominator shrinks: a
lineage with 30 screened lines carries much wider uncertainty than one with
200. That is handled by the same Wilson bound used genome-wide, so a small
lineage simply makes fewer confident claims rather than making loud ones on
thin evidence.

Two things come out:

    lineage-selective genes   required in one lineage, dispensable elsewhere
    region agreement          how many lineages agree a region is removable
"""

from __future__ import annotations

import pandas as pd

from .labels import build_labels
from .regions import wilson_upper_bound

# A lineage needs enough screened lines for a within-lineage fraction to mean
# anything. Below this the Wilson bound is so wide that nothing is callable,
# and the lineage only adds noise to cross-lineage comparisons.
MIN_LINES_PER_LINEAGE = 20

LINEAGE_COLUMN_CANDIDATES = (
    "OncotreeLineage", "oncotree_lineage", "lineage",
    "primary_disease", "OncotreePrimaryDisease",
)


def load_lineages(
    model_path,
    min_lines: int = MIN_LINES_PER_LINEAGE,
    column: str | None = None,
) -> pd.Series:
    """
    Read Model.csv and return ModelID -> lineage for usable lineages only.

    DepMap has renamed the lineage column between releases, so it is resolved
    at runtime unless one is named explicitly.
    """
    df = pd.read_csv(model_path)
    if "ModelID" not in df.columns:
        raise ValueError(f"{model_path} has no ModelID column")

    if column is None:
        for cand in LINEAGE_COLUMN_CANDIDATES:
            if cand in df.columns:
                column = cand
                break
        else:
            raise ValueError(
                f"no lineage column found. Tried {LINEAGE_COLUMN_CANDIDATES}; "
                f"file has {list(df.columns)[:20]}"
            )

    s = df.set_index("ModelID")[column].dropna()
    counts = s.value_counts()
    keep = counts[counts >= min_lines].index
    return s[s.isin(keep)]


def labels_by_lineage(
    gene_effect: pd.DataFrame,
    lineages: pd.Series,
    min_lines: int = MIN_LINES_PER_LINEAGE,
    **label_kwargs,
) -> dict:
    """
    Build a separate label table for each lineage.

    `min_lines` is passed through to build_labels as the per-gene screening
    floor as well, so a gene barely screened inside a lineage is dropped from
    that lineage rather than being scored on a handful of lines.
    """
    shared = [m for m in gene_effect.index if m in lineages.index]
    if not shared:
        raise ValueError(
            "no cell lines shared between the gene effect matrix and the "
            "lineage table -- check that both come from the same release"
        )

    out = {}
    sub_lineages = lineages.loc[shared]
    for lineage, models in sub_lineages.groupby(sub_lineages):
        rows = [m for m in models.index if m in gene_effect.index]
        if len(rows) < min_lines:
            continue
        out[lineage] = build_labels(
            gene_effect.loc[rows], min_lines=min_lines, **label_kwargs
        )
    return out


def min_lines_for_certainty(threshold: float = 0.05, z: float = 1.96) -> int:
    """
    Smallest number of screened lines that can certify a region.

    Even a gene with zero observed dependencies carries a Wilson upper bound
    set by how many lines were screened. Below this count the bound exceeds
    the removability threshold no matter how clean the data, so the lineage
    cannot call anything removable -- not because the region is risky but
    because the evidence is too thin to tell.

    At a 5% threshold this is 73 lines, which most DepMap lineages do not
    reach. A lineage below it is statistically mute rather than cautious, and
    counting it as "disagreeing" would silently make every region look
    state-specific.
    """
    n = 2
    while wilson_upper_bound(0, n) >= threshold:
        n += 1
        if n > 100_000:
            raise ValueError(f"no attainable sample size for threshold {threshold}")
    return n


def powered_lineages(
    lineages: pd.Series, threshold: float = 0.05, z: float = 1.96
) -> list:
    """Lineages with enough screened lines to certify a region at all."""
    need = min_lines_for_certainty(threshold, z)
    counts = lineages.value_counts()
    return sorted(counts[counts >= need].index)


def dependency_matrix(per_lineage: dict) -> pd.DataFrame:
    """Genes x lineages matrix of within-lineage dependency fractions."""
    return pd.DataFrame(
        {name: lab["dependency_fraction"] for name, lab in per_lineage.items()}
    )


def lineage_selective_genes(
    per_lineage: dict, min_gap: float = 0.5, min_in_lineage: float = 0.6
) -> pd.DataFrame:
    """
    Genes required in one lineage and dispensable in the rest.

    Selectivity is the gap between a gene's strongest lineage and the median
    across lineages. The median, rather than the second-highest, keeps genes
    essential in two related lineages from being discarded.

    These are the clearest examples of a requirement that depends on cell
    state, and the known ones (SOX10 in skin, PAX8 in ovary) are a check that
    the lineage split is working.
    """
    mat = dependency_matrix(per_lineage).dropna(how="all")
    if mat.empty:
        return pd.DataFrame()

    top_lineage = mat.idxmax(axis=1)
    top_value = mat.max(axis=1)
    median_value = mat.median(axis=1)
    gap = top_value - median_value

    out = pd.DataFrame({
        "top_lineage": top_lineage,
        "dependency_in_top": top_value,
        "median_dependency": median_value,
        "selectivity_gap": gap,
        "n_lineages_scored": mat.notna().sum(axis=1),
    })
    out = out[(out["selectivity_gap"] >= min_gap)
              & (out["dependency_in_top"] >= min_in_lineage)]
    return out.sort_values("selectivity_gap", ascending=False)


def region_agreement(
    per_lineage_windows: dict, powered: list | None = None
) -> pd.DataFrame:
    """
    Combine per-lineage window scores into a cross-lineage view.

    `powered` restricts the comparison to lineages that have enough screened
    lines to certify a region (see min_lines_for_certainty). This matters:
    an underpowered lineage can never call anything removable, so including
    it makes "removable in every lineage" unreachable and labels the entire
    genome state-specific. Leaving it out of the agreement is not cherry
    picking -- it is declining to read silence as disagreement.

    Returns one row per window:
        n_lineages_scored     powered lineages that scored the window
        n_removable           of those, how many call it removable
        fraction_removable    n_removable / n_lineages_scored
        removable_everywhere  removable in every powered lineage
        state_specific        removable in some powered lineages but not all
    """
    if not per_lineage_windows:
        return pd.DataFrame()

    if powered is not None:
        per_lineage_windows = {k: v for k, v in per_lineage_windows.items()
                               if k in set(powered)}
        if not per_lineage_windows:
            return pd.DataFrame()

    frames = []
    for lineage, w in per_lineage_windows.items():
        if w.empty:
            continue
        frames.append(w.assign(lineage=lineage)[
            ["window", "chrom", "start", "lineage", "removable", "n_scored"]
        ])
    if not frames:
        return pd.DataFrame()

    long = pd.concat(frames, ignore_index=True)
    scored = long[long["n_scored"] > 0]

    agg = scored.groupby(["window", "chrom", "start"]).agg(
        n_lineages_scored=("lineage", "size"),
        n_removable=("removable", "sum"),
    ).reset_index()

    agg["fraction_removable"] = agg["n_removable"] / agg["n_lineages_scored"]
    agg["removable_everywhere"] = agg["n_removable"] == agg["n_lineages_scored"]
    agg["state_specific"] = (
        (agg["n_removable"] > 0)
        & (agg["n_removable"] < agg["n_lineages_scored"])
    )
    return agg.sort_values(["chrom", "start"]).reset_index(drop=True)
