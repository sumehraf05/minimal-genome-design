"""Synthetic DepMap-shaped data for the test suite."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RNG = np.random.default_rng(0)


@pytest.fixture
def gene_effect():
    """
    A small Chronos-like matrix: 120 cell lines x 6 genes.

    PANESS1/2  essential everywhere        (effect around -1.0)
    SELECT1/2  essential in ~30% of lines  (bimodal)
    NONESS1/2  no effect anywhere          (effect around 0)
    """
    n = 120
    lines = [f"ACH-{i:06d}" for i in range(n)]

    def pan():
        return RNG.normal(-1.0, 0.15, n)

    def non():
        return RNG.normal(0.0, 0.12, n)

    def selective(frac=0.30):
        vals = RNG.normal(0.0, 0.12, n)
        hit = RNG.choice(n, size=int(n * frac), replace=False)
        vals[hit] = RNG.normal(-1.1, 0.15, len(hit))
        return vals

    return pd.DataFrame(
        {
            "PANESS1 (1001)": pan(),
            "PANESS2 (1002)": pan(),
            "SELECT1 (2001)": selective(),
            "SELECT2 (2002)": selective(0.40),
            "NONESS1 (3001)": non(),
            "NONESS2 (3002)": non(),
        },
        index=pd.Index(lines, name="ModelID"),
    )


@pytest.fixture
def gene_effect_file(tmp_path, gene_effect):
    p = tmp_path / "CRISPRGeneEffect.csv"
    gene_effect.to_csv(p)
    return p


@pytest.fixture
def expression():
    """
    Expression matched to the gene_effect fixture.

    Pan-essential genes are high and flat, selective genes are patchy, and
    non-essential genes are low -- the signal the model should find.
    """
    n = 120
    lines = [f"ACH-{i:06d}" for i in range(n)]
    return pd.DataFrame(
        {
            "PANESS1": RNG.normal(7.0, 0.4, n).clip(0),
            "PANESS2": RNG.normal(6.6, 0.4, n).clip(0),
            "SELECT1": RNG.normal(3.0, 2.2, n).clip(0),
            "SELECT2": RNG.normal(2.6, 2.4, n).clip(0),
            "NONESS1": RNG.normal(0.4, 0.5, n).clip(0),
            "NONESS2": RNG.normal(0.3, 0.4, n).clip(0),
        },
        index=pd.Index(lines, name="ModelID"),
    )


@pytest.fixture
def paralogs():
    return pd.DataFrame(
        [
            {"gene": "NONESS1", "paralog": "NONESS2", "identity": 78.0},
            {"gene": "NONESS2", "paralog": "NONESS1", "identity": 78.0},
            {"gene": "SELECT1", "paralog": "SELECT2", "identity": 41.0},
        ]
    )


@pytest.fixture
def big_training_table():
    """
    A larger gene-level table for exercising the model code: 600 genes with
    a genuine but imperfect relationship between expression and essentiality.
    """
    n = 400
    rng = np.random.default_rng(42)
    expr_mean = rng.normal(3.0, 2.0, n).clip(0)
    logit = -6.0 + 0.9 * expr_mean + rng.normal(0, 1.0, n)
    is_ess = (1 / (1 + np.exp(-logit))) > 0.5

    return pd.DataFrame(
        {
            "expr_mean": expr_mean,
            "expr_sd": rng.normal(1.0, 0.3, n).clip(0.01),
            "frac_lines_expressed": rng.uniform(0, 1, n),
            "n_paralogs": rng.poisson(1.0, n),
            "max_paralog_identity": rng.uniform(0, 90, n),
            "is_pan_essential": is_ess,
        },
        index=pd.Index([f"GENE{i}" for i in range(n)], name="gene"),
    )
