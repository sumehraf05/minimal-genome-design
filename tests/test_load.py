"""Tests for parsing DepMap matrix files."""

import pandas as pd
import pytest

from src.load import (
    parse_gene_column,
    load_matrix,
    load_common_essentials,
    align_cell_lines,
)


@pytest.mark.parametrize("col,symbol,entrez", [
    ("TP53 (7157)", "TP53", "7157"),
    ("A1BG (1)", "A1BG", "1"),
    ("  BRCA1 (672)  ", "BRCA1", "672"),
    ("HLA-A (3105)", "HLA-A", "3105"),
])
def test_parse_gene_column(col, symbol, entrez):
    assert parse_gene_column(col) == (symbol, entrez)


def test_parse_gene_column_without_entrez_is_kept():
    """An unexpected header should survive rather than vanish."""
    assert parse_gene_column("WeirdHeader") == ("WeirdHeader", None)


def test_load_matrix_strips_entrez_ids(gene_effect_file):
    df = load_matrix(gene_effect_file)
    assert list(df.columns) == [
        "PANESS1", "PANESS2", "SELECT1", "SELECT2", "NONESS1", "NONESS2"
    ]
    assert df.index.name == "ModelID"
    assert df.shape == (120, 6)


def test_load_matrix_disambiguates_duplicate_symbols(tmp_path):
    """
    A few symbols map to two Entrez ids. Both columns must survive, because
    silently dropping one loses a gene from the analysis.
    """
    p = tmp_path / "m.csv"
    pd.DataFrame(
        {"TBCE (6905)": [0.1], "TBCE (110599564)": [0.2]},
        index=pd.Index(["ACH-000001"], name="ModelID"),
    ).to_csv(p)

    df = load_matrix(p)
    assert len(df.columns) == 2
    assert set(df.columns) == {"TBCE_6905", "TBCE_110599564"}


def test_load_common_essentials_strips_entrez(tmp_path):
    p = tmp_path / "ce.csv"
    pd.DataFrame({"Essentials": ["RPL5 (6125)", "POLR2A (5430)"]}).to_csv(p, index=False)
    assert load_common_essentials(p) == {"RPL5", "POLR2A"}


def test_align_cell_lines_takes_the_intersection():
    a = pd.DataFrame({"x": [1, 2, 3]}, index=["ACH-1", "ACH-2", "ACH-3"])
    b = pd.DataFrame({"y": [9, 8]}, index=["ACH-2", "ACH-3"])
    aa, bb = align_cell_lines(a, b)
    assert list(aa.index) == ["ACH-2", "ACH-3"]
    assert list(bb.index) == ["ACH-2", "ACH-3"]


def test_align_cell_lines_preserves_first_frame_order():
    a = pd.DataFrame({"x": [1, 2, 3]}, index=["ACH-3", "ACH-1", "ACH-2"])
    b = pd.DataFrame({"y": [1, 2, 3]}, index=["ACH-1", "ACH-2", "ACH-3"])
    aa, _ = align_cell_lines(a, b)
    assert list(aa.index) == ["ACH-3", "ACH-1", "ACH-2"]


def test_align_cell_lines_returns_empty_when_nothing_shared():
    """
    Two DepMap releases can have non-overlapping cell lines. The analysis
    must notice rather than averaging over two different cell populations.
    """
    a = pd.DataFrame({"x": [1, 2]}, index=["ACH-1", "ACH-2"])
    b = pd.DataFrame({"y": [1, 2]}, index=["ACH-9", "ACH-8"])
    aa, bb = align_cell_lines(a, b)
    assert len(aa) == 0 and len(bb) == 0


def test_align_cell_lines_partial_overlap_keeps_only_shared():
    a = pd.DataFrame({"x": range(4)}, index=["ACH-1", "ACH-2", "ACH-3", "ACH-4"])
    b = pd.DataFrame({"y": range(3)}, index=["ACH-3", "ACH-4", "ACH-5"])
    aa, bb = align_cell_lines(a, b)
    assert list(aa.index) == ["ACH-3", "ACH-4"]
    assert list(bb.index) == ["ACH-3", "ACH-4"]
