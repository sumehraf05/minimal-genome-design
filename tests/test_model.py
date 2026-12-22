"""Tests for the model comparison, its baselines, and leakage protection."""

import numpy as np
import pandas as pd
import pytest

from src.model import cross_validate, run_comparison, make_models, report


def test_models_include_both_baselines():
    names = list(make_models())
    assert any("majority" in n for n in names)
    assert any("expression only" in n for n in names)


def test_comparison_runs_and_ranks_best_last(big_training_table):
    results = run_comparison(big_training_table, n_splits=5)
    aps = [r.average_precision for r in results]
    assert aps == sorted(aps)
    assert len(results) >= 3


def test_real_model_beats_the_majority_baseline(big_training_table):
    """
    The synthetic table has genuine signal, so a model that cannot beat
    'always predict the majority class' indicates a broken pipeline.
    """
    results = {r.name: r for r in run_comparison(big_training_table)}
    majority = next(r for n, r in results.items() if "majority" in n)
    forest = next(r for n, r in results.items() if "forest" in n)
    assert forest.average_precision > majority.average_precision


def test_label_columns_never_reach_the_features(big_training_table):
    """
    A perfect copy of the target added to the table must be stripped, not
    trained on. If it leaked, average precision would be ~1.0.
    """
    data = big_training_table.copy()
    data["dependency_fraction"] = data["is_pan_essential"].astype(float)

    results = run_comparison(data)
    best = results[-1]
    assert best.average_precision < 0.99, (
        "a label-derived column leaked into the features"
    )


def test_single_class_label_is_rejected(big_training_table):
    data = big_training_table.copy()
    data["is_pan_essential"] = True
    with pytest.raises(ValueError, match="one class"):
        run_comparison(data)


def test_missing_label_column_is_rejected(big_training_table):
    with pytest.raises(ValueError, match="not in data"):
        run_comparison(big_training_table, label_column="nope")


def test_feature_importance_is_reported_for_tree_models(big_training_table):
    results = {r.name: r for r in run_comparison(big_training_table)}
    forest = next(r for n, r in results.items() if "forest" in n)
    assert forest.feature_importance is not None
    assert "expr_mean" in forest.feature_importance.index


def test_expression_baseline_uses_only_expression(big_training_table):
    results = {r.name: r for r in run_comparison(big_training_table)}
    expr = next(r for n, r in results.items() if "expression only" in n)
    assert expr.feature_importance is not None
    assert list(expr.feature_importance.index) == ["expr_mean"]


def test_folds_are_recorded_so_variance_is_visible(big_training_table):
    """A single averaged number hides whether the result is stable."""
    results = run_comparison(big_training_table, n_splits=5)
    forest = next(r for r in results if "forest" in r.name)
    assert len(forest.average_precision_folds) == 5


def test_shuffled_labels_destroy_performance(big_training_table):
    """
    The negative control. With the target shuffled there is nothing to learn,
    so average precision must fall back to roughly the positive rate.
    """
    data = big_training_table.copy()
    rng = np.random.default_rng(7)
    data["is_pan_essential"] = rng.permutation(data["is_pan_essential"].values)

    results = run_comparison(data)
    best = results[-1]
    positive_rate = data["is_pan_essential"].mean()
    assert best.average_precision < positive_rate + 0.15


def test_report_mentions_every_model(big_training_table):
    text = report(run_comparison(big_training_table))
    assert "Model comparison" in text
    assert "random forest" in text
    assert "Best:" in text
