"""
Gene-level features for predicting essentiality.

Every feature here describes a gene's properties independent of the CRISPR
screen. Nothing derived from gene effect scores may appear, since the screen
is what we are trying to predict -- see FORBIDDEN_FEATURES and
check_no_label_leakage below.

One row per gene. Because a gene appears exactly once, train/test splits are
held-out genes by construction, which is the evaluation this question needs:
the useful claim is "this model predicts the essentiality of a gene it has
never seen", not "it recognises a gene it memorised".
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Anything computed from gene effect scores. Allowing one of these into the
# feature table would make the model a restatement of its own target.
FORBIDDEN_FEATURES = {
    "dependency_fraction", "mean_gene_effect", "sd_gene_effect",
    "essentiality_class", "is_pan_essential", "n_lines_screened",
    "common_essential", "is_common_essential",
}

EXPRESSED_TPM_THRESHOLD = 1.0   # log2(TPM+1) >= 1  ->  TPM >= 1


def expression_features(expression: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise a cell-line x gene log2(TPM+1) matrix down to one row per gene.

    Captures how much a gene is expressed, how variable that is, and how
    broadly it is expressed across lines. Housekeeping genes tend to be high
    and flat; tissue-restricted genes are high in few lines and absent
    elsewhere.
    """
    expr = expression.astype(float)

    feats = pd.DataFrame(index=expr.columns)
    feats["expr_mean"] = expr.mean(axis=0)
    feats["expr_median"] = expr.median(axis=0)
    feats["expr_sd"] = expr.std(axis=0)
    feats["expr_min"] = expr.min(axis=0)
    feats["expr_max"] = expr.max(axis=0)

    expressed = expr >= EXPRESSED_TPM_THRESHOLD
    feats["frac_lines_expressed"] = expressed.mean(axis=0)

    # Coefficient of variation: breadth of expression independent of level.
    # Guarded because a gene expressed nowhere has mean 0.
    feats["expr_cv"] = np.where(
        feats["expr_mean"] > 0, feats["expr_sd"] / feats["expr_mean"], 0.0
    )

    feats.index.name = "gene"
    return feats


def paralog_features(paralogs: pd.DataFrame | None, genes: pd.Index) -> pd.DataFrame:
    """
    Features describing a gene's closest paralog.

    Paralog buffering is the best-established predictor of essentiality: a
    gene with a close duplicate is often dispensable because the duplicate
    covers for it. Reproducing that effect is this project's main sanity
    check against the literature.

    `paralogs` is expected to have columns [gene, paralog, identity], one row
    per pair, as exported from Ensembl BioMart. When it is None the features
    are emitted as zeros with a flag, so the pipeline still runs.
    """
    feats = pd.DataFrame(index=genes)
    feats.index.name = "gene"

    if paralogs is None or paralogs.empty:
        feats["n_paralogs_log"] = 0.0
        feats["max_paralog_identity"] = 0.0
        feats["has_close_paralog"] = 0
        feats["has_no_paralog"] = 0
        feats["paralog_data_available"] = 0
        return feats

    required = {"gene", "paralog", "identity"}
    missing = required - set(paralogs.columns)
    if missing:
        raise ValueError(f"paralog table missing columns: {sorted(missing)}")

    grouped = paralogs.groupby("gene")["identity"]
    counts = grouped.size().reindex(genes).fillna(0)
    best = grouped.max().reindex(genes).fillna(0.0).astype(float)

    # Counts are extremely skewed -- a few non-coding RNA families carry tens
    # of thousands of listed partners -- so the count enters on a log scale.
    feats["n_paralogs_log"] = np.log1p(counts)
    feats["max_paralog_identity"] = best

    # The 30% cutoff used earlier covers 78% of genes, which is too inclusive
    # to separate anything. At 50% the split is near even and tracks the
    # observed drop in essentiality.
    feats["has_close_paralog"] = (best >= 50.0).astype(int)

    # Having no paralogue at all is the strongest single signal in this
    # table: those genes are pan-essential about twice as often as average.
    feats["has_no_paralog"] = (counts == 0).astype(int)
    feats["paralog_data_available"] = 1
    return feats


def check_no_label_leakage(features: pd.DataFrame) -> None:
    """Raise if any label-derived column reached the feature table."""
    leaked = sorted(set(features.columns) & FORBIDDEN_FEATURES)
    if leaked:
        raise ValueError(
            f"label-derived columns found in features: {leaked}. These are "
            "computed from the CRISPR screen and would make the model "
            "predict its own target."
        )


def build_features(
    expression: pd.DataFrame,
    paralogs: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Assemble the gene-level feature table and verify it is leak-free."""
    expr_feats = expression_features(expression)
    para_feats = paralog_features(paralogs, expr_feats.index)

    feats = expr_feats.join(para_feats, how="left")
    check_no_label_leakage(feats)
    return feats


def join_features_and_labels(
    features: pd.DataFrame, labels: pd.DataFrame
) -> pd.DataFrame:
    """
    Inner-join features to labels on gene symbol.

    The intersection matters: the expression and CRISPR matrices do not cover
    the same gene sets, and an outer join would quietly introduce NaN labels.
    """
    check_no_label_leakage(features)
    joined = features.join(labels, how="inner")
    if joined.empty:
        raise ValueError(
            "no genes shared between features and labels -- check that both "
            "use the same gene symbol convention"
        )
    return joined
