"""Tests for gene-level feature construction and the leakage guard."""

import pandas as pd
import pytest

from src.load import load_matrix
from src.labels import build_labels
from src.features import (
    expression_features,
    paralog_features,
    build_features,
    check_no_label_leakage,
    join_features_and_labels,
    FORBIDDEN_FEATURES,
)


def test_expression_features_one_row_per_gene(expression):
    feats = expression_features(expression)
    assert len(feats) == expression.shape[1]
    assert feats.index.name == "gene"


def test_broadly_expressed_genes_scored_as_such(expression):
    feats = expression_features(expression)
    assert feats.loc["PANESS1", "frac_lines_expressed"] == pytest.approx(1.0)
    assert feats.loc["NONESS1", "frac_lines_expressed"] < 0.4


def test_patchy_genes_have_higher_variation(expression):
    feats = expression_features(expression)
    assert feats.loc["SELECT1", "expr_cv"] > feats.loc["PANESS1", "expr_cv"]


def test_expression_cv_is_safe_for_unexpressed_genes():
    """A gene expressed nowhere has mean 0; CV must not divide by it."""
    expr = pd.DataFrame({"SILENT": [0.0, 0.0, 0.0]})
    feats = expression_features(expr)
    assert feats.loc["SILENT", "expr_cv"] == 0.0


def test_paralog_features_from_a_table(expression, paralogs):
    feats = paralog_features(paralogs, expression.columns)
    assert feats.loc["NONESS1", "max_paralog_identity"] == pytest.approx(78.0)
    assert feats.loc["NONESS1", "has_close_paralog"] == 1      # 78% >= 50%
    assert feats.loc["NONESS1", "has_no_paralog"] == 0
    # SELECT1's best paralog is 41% identical -- a paralog, but not a close one.
    assert feats.loc["SELECT1", "has_close_paralog"] == 0
    assert feats.loc["SELECT1", "has_no_paralog"] == 0
    # A gene absent from the table has none at all, which is itself a signal.
    assert feats.loc["PANESS1", "has_no_paralog"] == 1
    assert feats.loc["PANESS1", "n_paralogs_log"] == pytest.approx(0.0)


def test_paralog_counts_are_log_scaled(expression):
    """
    A few non-coding RNA families list tens of thousands of partners, so raw
    counts are unusable as a feature.
    """
    import numpy as np
    big = pd.DataFrame({"gene": ["PANESS1"] * 1000,
                        "paralog": [f"P{i}" for i in range(1000)],
                        "identity": [20.0] * 1000})
    feats = paralog_features(big, expression.columns)
    assert feats.loc["PANESS1", "n_paralogs_log"] == pytest.approx(np.log1p(1000))


def test_paralog_features_degrade_without_a_table(expression):
    """The pipeline must still run when paralog data is unavailable."""
    feats = paralog_features(None, expression.columns)
    assert (feats["paralog_data_available"] == 0).all()
    assert (feats["n_paralogs_log"] == 0).all()
    assert (feats["has_no_paralog"] == 0).all()   # unknown, not "has none"
    assert len(feats) == expression.shape[1]


def test_paralog_table_missing_columns_is_an_error(expression):
    bad = pd.DataFrame({"gene": ["A"], "something_else": [1]})
    with pytest.raises(ValueError, match="missing columns"):
        paralog_features(bad, expression.columns)


# ---------------------------------------------------------------------------
# Leakage guard -- the point of the whole module
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_column", sorted(FORBIDDEN_FEATURES))
def test_every_label_derived_column_is_rejected(bad_column):
    feats = pd.DataFrame({"expr_mean": [1.0], bad_column: [0.5]})
    with pytest.raises(ValueError, match="label-derived"):
        check_no_label_leakage(feats)


def test_clean_features_pass_the_guard(expression, paralogs):
    check_no_label_leakage(build_features(expression, paralogs))


def test_build_features_rejects_a_leaked_column(expression):
    """Catch the realistic mistake: joining labels in before modelling."""
    feats = build_features(expression, None)
    feats["mean_gene_effect"] = 0.0
    with pytest.raises(ValueError, match="mean_gene_effect"):
        check_no_label_leakage(feats)


def test_join_keeps_only_shared_genes(expression, gene_effect_file, paralogs):
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    feats = build_features(expression, paralogs)

    joined = join_features_and_labels(feats, labels)
    assert len(joined) == 6
    assert "expr_mean" in joined.columns
    assert "is_pan_essential" in joined.columns


def test_join_errors_when_gene_names_do_not_match(expression, gene_effect_file):
    """
    Mismatched symbol conventions between matrices would otherwise produce an
    empty table and a confusing downstream failure.
    """
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    labels.index = ["ENSG" + str(i) for i in range(len(labels))]
    with pytest.raises(ValueError, match="no genes shared"):
        join_features_and_labels(build_features(expression, None), labels)
