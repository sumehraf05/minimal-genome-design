"""
Loading and tidying DepMap matrices.

DepMap matrix files are cell lines (rows, indexed by ModelID) by genes
(columns, named "SYMBOL (EntrezID)", e.g. "A1BG (1)"). This module turns
them into frames with clean gene symbols.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# "TP53 (7157)" -> symbol "TP53", entrez "7157"
_GENE_COL_RE = re.compile(r"^\s*(?P<symbol>[^\s(]+)\s*\((?P<entrez>\d+)\)\s*$")


def parse_gene_column(col: str) -> tuple[str, str | None]:
    """
    Split a DepMap gene column into (symbol, entrez_id).

    Columns that do not carry an Entrez id are returned as (stripped, None)
    so that unexpected headers survive rather than being silently dropped.
    """
    m = _GENE_COL_RE.match(col)
    if m:
        return m.group("symbol"), m.group("entrez")
    return col.strip(), None


def load_matrix(path: str | Path, nrows: int | None = None) -> pd.DataFrame:
    """
    Load a DepMap cell-line x gene matrix.

    Returns a frame indexed by ModelID whose columns are gene symbols.
    Duplicate symbols (a handful of genes share one) are suffixed by their
    Entrez id so no column is silently lost.
    """
    df = pd.read_csv(path, index_col=0, nrows=nrows)
    df.index.name = "ModelID"

    parsed = [parse_gene_column(c) for c in df.columns]
    symbols = [s for s, _ in parsed]

    seen: dict[str, int] = {}
    for sym in symbols:
        seen[sym] = seen.get(sym, 0) + 1

    final, used = [], set()
    for (sym, entrez) in parsed:
        if seen[sym] > 1 and entrez:
            name = f"{sym}_{entrez}"
        else:
            name = sym
        while name in used:
            name = f"{name}_dup"
        used.add(name)
        final.append(name)

    df.columns = final
    return df


def load_model_metadata(path: str | Path) -> pd.DataFrame:
    """Load Model.csv, indexed by ModelID."""
    df = pd.read_csv(path)
    if "ModelID" not in df.columns:
        raise ValueError(f"{path} has no ModelID column")
    return df.set_index("ModelID")


def load_common_essentials(path: str | Path) -> set[str]:
    """
    Load DepMap's own common-essential gene list as a set of symbols.

    Used only to check our labels against theirs. It is never a model
    feature: predicting essentiality from DepMap's essentiality call would
    be circular.
    """
    df = pd.read_csv(path)
    col = df.columns[0]
    return {parse_gene_column(str(v))[0] for v in df[col].dropna()}


def align_cell_lines(*frames: pd.DataFrame) -> list[pd.DataFrame]:
    """
    Restrict several matrices to the cell lines they all share.

    Not every model has every data type -- Model.csv covers more lines than
    the CRISPR screens do -- so features and labels must be intersected
    before anything is joined.
    """
    if not frames:
        return []
    shared = set(frames[0].index)
    for f in frames[1:]:
        shared &= set(f.index)
    ordered = [i for i in frames[0].index if i in shared]
    return [f.loc[ordered] for f in frames]


def load_paralogs(path, min_identity: float = 0.0) -> pd.DataFrame:
    """
    Load a BioMart paralogue export into the shape paralog_features expects.

    BioMart emits one row per gene-paralogue pair and a bare row for every
    gene that has no paralogue at all; those blank rows are dropped here,
    which is what makes "no paralogue" distinguishable from "not in the file".

    Returns columns [gene, paralog, identity].
    """
    df = pd.read_csv(path, sep="\t")
    rename = {
        "Gene name": "gene",
        "Human paralogue associated gene name": "paralog",
        "Paralogue %id. target Human gene identical to query gene": "identity",
    }
    missing = set(rename) - set(df.columns)
    if missing:
        raise ValueError(
            f"paralog file missing columns: {sorted(missing)}. "
            f"Found: {list(df.columns)}"
        )
    df = df.rename(columns=rename)[["gene", "paralog", "identity"]]
    df = df.dropna(subset=["gene", "paralog", "identity"])
    df["identity"] = pd.to_numeric(df["identity"], errors="coerce")
    df = df.dropna(subset=["identity"])
    if min_identity > 0:
        df = df[df["identity"] >= min_identity]
    return df.reset_index(drop=True)
