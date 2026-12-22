"""
Download the DepMap files this project needs.

DepMap publishes a manifest at https://depmap.org/portal/api/download/files
listing every file in the current public release together with a download
URL. Some of those URLs are signed and expire, so the manifest is fetched
fresh at download time rather than cached.

Usage:
    python -m src.download --release "DepMap Public 26Q1" --out data/raw
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
from pathlib import Path

MANIFEST_URL = "https://depmap.org/portal/api/download/files"

# The files this project uses. Keys are the names as they appear in the
# DepMap manifest; values are a short description of why we need them.
WANTED = {
    "CRISPRGeneEffect.csv":
        "Chronos gene effect scores, cell lines x genes. The screen readout "
        "we are trying to predict.",
    "CRISPRInferredCommonEssential.csv":
        "DepMap's own common-essential gene list. Used only as an external "
        "check on our labels, never as a model feature.",
    "Model.csv":
        "Cell line metadata (lineage, disease). Used to check that essentiality "
        "labels are not driven by one over-represented lineage.",
    "OmicsExpressionProteinCodingGenesTPMLogp1.csv":
        "log2(TPM+1) expression, cell lines x genes. Source of the expression "
        "features.",
}


def fetch_manifest(url: str = MANIFEST_URL) -> list[dict]:
    """Fetch the DepMap file manifest and return it as a list of row dicts."""
    with urllib.request.urlopen(url, timeout=120) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def _column(rows: list[dict], *candidates: str) -> str:
    """
    Find the first column name present in the manifest.

    DepMap has renamed manifest columns between releases, so the exact header
    is resolved at runtime instead of being hardcoded.
    """
    if not rows:
        raise ValueError("manifest is empty")
    header = rows[0].keys()
    for name in candidates:
        if name in header:
            return name
    raise KeyError(
        f"none of {candidates} in manifest columns: {sorted(header)}"
    )


def select_files(rows: list[dict], release: str | None, wanted: dict) -> dict:
    """
    Pick the download URL for each wanted filename.

    If `release` is given, only rows from that release are considered;
    otherwise the first matching row for each filename wins.
    """
    name_col = _column(rows, "filename", "file_name", "name")
    url_col = _column(rows, "url", "download_url", "downloadUrl")
    try:
        release_col = _column(rows, "release", "release_name", "releaseName")
    except KeyError:
        release_col = None

    found: dict[str, str] = {}
    for row in rows:
        name = (row.get(name_col) or "").strip()
        if name not in wanted or name in found:
            continue
        if release and release_col:
            if (row.get(release_col) or "").strip() != release:
                continue
        url = (row.get(url_col) or "").strip()
        if url:
            found[name] = url
    return found


def download(url: str, dest: Path) -> Path:
    """Stream a URL to disk, skipping the download if dest already exists."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already present, skipping: {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name} ...", flush=True)
    with urllib.request.urlopen(url, timeout=600) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    tmp.rename(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release", default=None,
                    help='Release name, e.g. "DepMap Public 26Q1". '
                         "Omit to take the first match for each file.")
    ap.add_argument("--out", default="data/raw", help="Output directory.")
    ap.add_argument("--list", action="store_true",
                    help="List available releases and exit.")
    args = ap.parse_args(argv)

    print(f"Fetching manifest from {MANIFEST_URL}")
    rows = fetch_manifest()
    print(f"  manifest lists {len(rows)} files")

    if args.list:
        try:
            col = _column(rows, "release", "release_name", "releaseName")
        except KeyError:
            print("manifest has no release column")
            return 1
        for r in sorted({(row.get(col) or "").strip() for row in rows}):
            if r:
                print(f"  {r}")
        return 0

    found = select_files(rows, args.release, WANTED)
    missing = set(WANTED) - set(found)
    if missing:
        print(f"WARNING: not found in manifest: {sorted(missing)}", file=sys.stderr)
        print("         Run with --list to see available releases.", file=sys.stderr)

    out = Path(args.out)
    for name, url in found.items():
        download(url, out / name)

    print(f"\nDone. {len(found)} file(s) in {out}/")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
