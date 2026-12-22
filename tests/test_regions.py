"""
Tests for rolling per-gene essentiality up onto genomic regions.

The behaviour that matters: one essential gene vetoes its whole window,
uncertainty is propagated rather than discarded, and untested genes block a
region instead of being silently treated as dispensable.
"""

import pandas as pd
import pytest

from src.regions import (
    load_gene_coords,
    assign_windows,
    wilson_upper_bound,
    score_windows,
    summarise,
    STANDARD_CHROMOSOMES,
)


@pytest.fixture
def coords_file(tmp_path):
    p = tmp_path / "coords.tsv"
    pd.DataFrame({
        "Gene name": ["A", "B", "C", "D", "E", "SCAFF", "NOPOS"],
        "Chromosome/scaffold name": ["1", "1", "1", "2", "2",
                                     "KI270728.1", "1"],
        "Gene start (bp)": [100, 200_000, 1_500_000, 50_000, 60_000, 10, None],
        "Gene end (bp)": [5_000, 260_000, 1_600_000, 55_000, 65_000, 900, None],
    }).to_csv(p, sep="\t", index=False)
    return p


@pytest.fixture
def coords(coords_file):
    return load_gene_coords(coords_file)


def make_labels(spec):
    """spec: {gene: (dependency_fraction, n_lines_screened)}"""
    return pd.DataFrame(
        {
            "dependency_fraction": {g: v[0] for g, v in spec.items()},
            "n_lines_screened": {g: v[1] for g, v in spec.items()},
            "is_pan_essential": {g: v[0] >= 0.9 for g, v in spec.items()},
        }
    )


# ---------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------

def test_scaffolds_and_unplaced_genes_are_dropped(coords):
    assert "SCAFF" not in coords.index   # not a standard chromosome
    assert "NOPOS" not in coords.index   # no coordinates
    assert set(coords.index) == {"A", "B", "C", "D", "E"}


def test_only_standard_chromosomes_survive(coords):
    assert set(coords["chrom"]).issubset(set(STANDARD_CHROMOSOMES))


def test_missing_columns_raise_a_clear_error(tmp_path):
    p = tmp_path / "bad.tsv"
    pd.DataFrame({"Gene name": ["A"], "Something": [1]}).to_csv(p, sep="\t", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_gene_coords(p)


def test_duplicate_gene_names_collapse_to_one_locus(tmp_path):
    """One gene must land in exactly one window, or it is counted twice."""
    p = tmp_path / "dup.tsv"
    pd.DataFrame({
        "Gene name": ["A", "A"],
        "Chromosome/scaffold name": ["1", "1"],
        "Gene start (bp)": [100, 5_000_000],
        "Gene end (bp)": [200, 5_900_000],
    }).to_csv(p, sep="\t", index=False)
    out = load_gene_coords(p)
    assert len(out) == 1
    assert out.loc["A", "start"] == 5_000_000      # the longer span wins


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------

def test_genes_group_into_megabase_windows(coords):
    placed = assign_windows(coords, window_bp=1_000_000)
    assert placed.loc["A", "window"] == placed.loc["B", "window"]   # both < 1 Mb
    assert placed.loc["C", "window"] != placed.loc["A", "window"]   # 1.5 Mb


def test_same_coordinates_on_different_chromosomes_are_different_windows(coords):
    placed = assign_windows(coords, window_bp=1_000_000)
    assert placed.loc["A", "window"] != placed.loc["D", "window"]


def test_window_assignment_uses_the_gene_midpoint(coords):
    """A gene straddling a boundary belongs to the window it mostly occupies."""
    df = pd.DataFrame(
        {"chrom": ["1"], "start": [900_000], "end": [1_300_000]},
        index=pd.Index(["X"], name="gene"),
    )
    assert assign_windows(df, 1_000_000).loc["X", "window_index"] == 1


def test_zero_window_size_is_rejected(coords):
    with pytest.raises(ValueError):
        assign_windows(coords, window_bp=0)


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------

def test_wilson_bound_is_wider_for_fewer_observations():
    """Dispensable across 1,100 lines is a stronger claim than across 30."""
    many = wilson_upper_bound(0, 1100)
    few = wilson_upper_bound(0, 30)
    assert few > many > 0


def test_wilson_bound_exceeds_the_point_estimate():
    assert wilson_upper_bound(5, 100) > 0.05


def test_wilson_bound_with_no_observations_is_maximally_uncertain():
    assert wilson_upper_bound(0, 0) == 1.0


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def test_one_essential_gene_vetoes_its_whole_window(coords):
    """A, B share a window. B is essential, so the window cannot be removed."""
    labels = make_labels({"A": (0.00, 1100), "B": (0.99, 1100),
                          "C": (0.00, 1100), "D": (0.00, 1100), "E": (0.00, 1100)})
    w = score_windows(labels, coords).set_index("window")
    shared = w[w["n_genes"] == 2].iloc[0]

    assert shared["limiting_gene"] == "B"
    assert shared["max_dependency"] == pytest.approx(0.99)
    assert not shared["removable"]
    assert not shared["removable_optimistic"]


def test_window_of_dispensable_genes_is_removable(coords):
    labels = make_labels({g: (0.0, 1100) for g in "ABCDE"})
    w = score_windows(labels, coords)
    assert w["removable"].all()


def test_averaging_would_hide_the_lethal_gene(coords):
    """
    The window's score must be the maximum, not the mean. A window of mostly
    dispensable genes containing one essential gene is not deletable.
    """
    labels = make_labels({"A": (0.0, 1100), "B": (1.0, 1100),
                          "C": (0.0, 1100), "D": (0.0, 1100), "E": (0.0, 1100)})
    w = score_windows(labels, coords).set_index("window")
    shared = w[w["n_genes"] == 2].iloc[0]
    assert shared["max_dependency"] == 1.0      # not the mean of 0.5
    assert not shared["removable"]


def test_untested_genes_block_a_region_but_not_the_optimistic_call(coords):
    """
    A gene with no screen data is unknown, not dispensable. The strict call
    must refuse it; the optimistic call shows what it would cost to assume.
    """
    labels = make_labels({"A": (0.0, 1100), "C": (0.0, 1100),
                          "D": (0.0, 1100), "E": (0.0, 1100)})   # B absent
    w = score_windows(labels, coords).set_index("window")
    shared = w[w["n_genes"] == 2].iloc[0]

    assert shared["n_unscreened"] == 1
    assert not shared["removable"]
    assert shared["removable_optimistic"]


def test_thinly_screened_genes_fail_the_strict_call(coords):
    """
    Zero dependency over 20 cell lines has a Wilson upper bound near 0.16 --
    well above a 5% threshold. The point estimate alone would wave it through.
    """
    labels = make_labels({g: (0.0, 20) for g in "ABCDE"})
    w = score_windows(labels, coords)
    assert not w["removable"].any()
    assert w["removable_optimistic"].all()


def test_window_with_no_screened_genes_is_never_removable(coords):
    labels = make_labels({"A": (0.0, 1100)})    # nothing else screened
    w = score_windows(labels, coords)
    empty = w[w["n_scored"] == 0]
    assert len(empty) > 0
    assert not empty["removable"].any()
    assert not empty["removable_optimistic"].any()


def test_pan_essential_genes_are_counted(coords):
    labels = make_labels({"A": (0.95, 1100), "B": (0.99, 1100),
                          "C": (0.0, 1100), "D": (0.0, 1100), "E": (0.0, 1100)})
    w = score_windows(labels, coords).set_index("window")
    shared = w[w["n_genes"] == 2].iloc[0]
    assert shared["n_pan_essential"] == 2


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def test_summary_reports_the_cost_of_rigour(coords):
    """
    The gap between the optimistic and strict counts is the headline number:
    regions that look deletable until uncertainty and data gaps are counted.
    """
    labels = make_labels({g: (0.0, 25) for g in "ABCDE"})
    s = summarise(score_windows(labels, coords))
    assert s["removable_optimistic"] > s["removable_strict"]
    assert s["blocked_by_uncertainty_or_gaps"] == (
        s["removable_optimistic"] - s["removable_strict"]
    )


def test_summary_of_nothing_is_empty():
    assert summarise(pd.DataFrame()) == {"n_windows": 0}
