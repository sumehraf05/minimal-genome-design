"""Tests for turning Chronos scores into essentiality labels."""

import numpy as np
import pandas as pd
import pytest

from src.load import load_matrix
from src.labels import (
    dependency_fraction,
    classify,
    build_labels,
    agreement_with_depmap,
)


def test_dependency_fraction_separates_the_three_groups(gene_effect_file):
    frac = dependency_fraction(load_matrix(gene_effect_file), min_lines=10)
    assert frac["PANESS1"] > 0.95
    assert frac["NONESS1"] < 0.05
    assert 0.15 < frac["SELECT1"] < 0.60


def test_dependency_fraction_denominator_excludes_unscreened_lines():
    """
    NaN means the gene was not screened in that line, not that the knockout
    had no effect. Counting NaNs as non-dependent would dilute the fraction.
    """
    df = pd.DataFrame({
        "G": [-1.0, -1.0, np.nan, np.nan, -1.0, 0.0] * 10,
    })
    frac = dependency_fraction(df, min_lines=10)
    # 60 rows: 30 dependent, 10 not, 20 unscreened. The fraction is 30/40,
    # not 30/60 -- unscreened lines leave the denominator.
    assert frac["G"] == pytest.approx(30 / 40)


def test_genes_screened_in_too_few_lines_are_dropped():
    df = pd.DataFrame({"RARE": [-1.0] * 5 + [np.nan] * 95})
    assert "RARE" not in dependency_fraction(df, min_lines=50).index


def test_classify_boundaries_are_inclusive_at_the_pan_threshold():
    frac = pd.Series({"a": 0.90, "b": 0.8999, "c": 0.01, "d": 0.0099})
    cls = classify(frac, pan=0.90, non=0.01)
    assert cls["a"] == "pan-essential"
    assert cls["b"] == "selective"
    assert cls["c"] == "selective"
    assert cls["d"] == "non-essential"


def test_classify_rejects_inverted_thresholds():
    with pytest.raises(ValueError):
        classify(pd.Series({"a": 0.5}), pan=0.1, non=0.9)


def test_build_labels_columns_and_classes(gene_effect_file):
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)

    assert set(labels.columns) == {
        "dependency_fraction", "mean_gene_effect", "sd_gene_effect",
        "n_lines_screened", "essentiality_class", "is_pan_essential",
    }
    assert labels.loc["PANESS1", "essentiality_class"] == "pan-essential"
    assert labels.loc["NONESS1", "essentiality_class"] == "non-essential"
    assert labels.loc["SELECT1", "essentiality_class"] == "selective"


def test_pan_essential_genes_have_more_negative_mean_effect(gene_effect_file):
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    pan = labels[labels["is_pan_essential"]]["mean_gene_effect"].mean()
    non = labels[labels["essentiality_class"] == "non-essential"]["mean_gene_effect"].mean()
    assert pan < -0.8
    assert non > -0.2


def test_selective_genes_vary_more_across_lines(gene_effect_file):
    """Spread across cell lines is what makes a dependency context-specific."""
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    assert labels.loc["SELECT1", "sd_gene_effect"] > labels.loc["PANESS1", "sd_gene_effect"]


def test_threshold_choice_changes_the_labels(gene_effect_file):
    """
    The pan-essential cutoff is a convention, so results should be reported
    against more than one value.
    """
    ge = load_matrix(gene_effect_file)
    strict = build_labels(ge, pan=0.99, min_lines=10)["is_pan_essential"].sum()
    loose = build_labels(ge, pan=0.25, min_lines=10)["is_pan_essential"].sum()
    assert loose > strict


def test_agreement_with_depmap_reports_overlap(gene_effect_file):
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    stats = agreement_with_depmap(labels, {"PANESS1", "PANESS2", "NOT_SCREENED"})

    assert stats["n_depmap"] == 2        # NOT_SCREENED is not in our labels
    assert stats["n_overlap"] == 2
    assert stats["recall_of_depmap"] == pytest.approx(1.0)


def test_agreement_handles_no_common_essentials(gene_effect_file):
    labels = build_labels(load_matrix(gene_effect_file), min_lines=10)
    stats = agreement_with_depmap(labels, set())
    assert stats["jaccard"] == 0.0
    assert stats["recall_of_depmap"] == 0.0
