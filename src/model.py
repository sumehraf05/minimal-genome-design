"""
Predicting gene essentiality from gene-level features.

The question is whether a gene's own properties -- how broadly it is
expressed, whether it has a close paralog -- predict that knocking it out
kills human cells, for genes the model has never seen.

Every model is scored against two baselines, because a good-looking AUC on
an imbalanced problem is easy to get by accident:

    majority    always predict "not pan-essential". Fixes what accuracy is
                worth: with ~10% positives it scores 90% and is useless.
    expression  logistic regression on mean expression alone. Highly
                expressed genes tend to be essential, so this is the result
                any richer model has to beat to have earned its complexity.

Average precision is the headline metric rather than ROC AUC: with a small
positive class, ROC AUC flatters a model that ranks most of the negatives
correctly, while average precision tracks whether the genes it is most
confident about are genuinely essential.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0


@dataclass
class CVResult:
    """Cross-validated scores for one model."""
    name: str
    roc_auc: float
    average_precision: float
    roc_auc_folds: list = field(default_factory=list)
    average_precision_folds: list = field(default_factory=list)
    feature_importance: pd.Series | None = None

    def __str__(self) -> str:
        return (f"{self.name:<24} AP={self.average_precision:.3f}  "
                f"ROC-AUC={self.roc_auc:.3f}")


def make_models() -> dict:
    """The models to compare, baselines first."""
    return {
        "majority (baseline)": DummyClassifier(strategy="most_frequent"),
        "expression only (baseline)": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]),
        "logistic regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000,
                                       class_weight="balanced")),
        ]),
        "random forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                class_weight="balanced_subsample",
                random_state=RANDOM_STATE)),
        ]),
    }


def _scores(estimator, X):
    """Positive-class scores, whatever the estimator exposes."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X)


def cross_validate(
    X: pd.DataFrame,
    y: pd.Series,
    model,
    name: str,
    n_splits: int = 5,
    baseline_columns: list | None = None,
) -> CVResult:
    """
    Cross-validate one model over held-out genes.

    Each row of X is a gene, so a stratified split over rows is already a
    split over genes: no gene can appear in both the training and test side
    of a fold. Stratification keeps the small positive class present in
    every fold.
    """
    cols = baseline_columns if baseline_columns is not None else list(X.columns)
    Xv = X[cols].to_numpy(dtype=float)
    yv = y.to_numpy(dtype=int)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                         random_state=RANDOM_STATE)

    aucs, aps, importances = [], [], []
    for train_idx, test_idx in cv.split(Xv, yv):
        est = clone(model)
        est.fit(Xv[train_idx], yv[train_idx])

        s = _scores(est, Xv[test_idx])
        y_test = yv[test_idx]

        # A fold with one class present cannot be scored.
        if len(np.unique(y_test)) < 2:
            continue
        aucs.append(roc_auc_score(y_test, s))
        aps.append(average_precision_score(y_test, s))

        final = est[-1] if isinstance(est, Pipeline) else est
        if hasattr(final, "feature_importances_"):
            importances.append(final.feature_importances_)
        elif hasattr(final, "coef_"):
            importances.append(np.abs(final.coef_.ravel()))

    importance = None
    if importances:
        importance = pd.Series(
            np.mean(importances, axis=0), index=cols
        ).sort_values(ascending=False)

    return CVResult(
        name=name,
        roc_auc=float(np.mean(aucs)) if aucs else float("nan"),
        average_precision=float(np.mean(aps)) if aps else float("nan"),
        roc_auc_folds=aucs,
        average_precision_folds=aps,
        feature_importance=importance,
    )


def run_comparison(
    data: pd.DataFrame,
    label_column: str = "is_pan_essential",
    feature_columns: list | None = None,
    n_splits: int = 5,
) -> list:
    """
    Run every model against the same folds and return results, best last.

    `data` is the joined feature/label table. Label columns are excluded from
    the features automatically, so the caller cannot accidentally train on
    the target.
    """
    from .features import FORBIDDEN_FEATURES

    if label_column not in data.columns:
        raise ValueError(f"{label_column} not in data")

    if feature_columns is None:
        feature_columns = [c for c in data.columns
                           if c not in FORBIDDEN_FEATURES]
    if not feature_columns:
        raise ValueError("no feature columns left after removing labels")

    X = data[feature_columns]
    y = data[label_column].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            f"{label_column} has one class only -- check the label thresholds"
        )

    results = []
    for name, model in make_models().items():
        cols = ["expr_mean"] if name.startswith("expression only") else None
        if cols and "expr_mean" not in X.columns:
            continue
        results.append(
            cross_validate(X, y, model, name, n_splits, baseline_columns=cols)
        )

    results.sort(key=lambda r: (np.nan_to_num(r.average_precision, nan=-1)))
    return results


def report(results: list) -> str:
    """Format a comparison table, with the positive rate for context."""
    lines = ["", "Model comparison (5-fold, held-out genes)", "-" * 58]
    for r in results:
        lines.append(str(r))
    best = results[-1]
    lines.append("-" * 58)
    lines.append(f"Best: {best.name}")
    if best.feature_importance is not None:
        lines.append("")
        lines.append("Top features:")
        for gene, val in best.feature_importance.head(10).items():
            lines.append(f"  {gene:<28} {val:.4f}")
    return "\n".join(lines)
