"""
Download the Ensembl reference tables this project needs.

    python -m src.fetch_reference --out data/ref

Pulls three tables from Ensembl BioMart's martservice endpoint, which takes
an XML query over plain HTTP and returns TSV -- no portal navigation needed:

    gene_coords.tsv  gene name, chromosome, start, end
    biotypes.tsv     gene name, biotype  (decides what counts as a data gap)
    paralogs.tsv     gene, paralogue, % identity  (large; takes a few minutes)

Note that www.ensembl.org currently redirects BioMart to a dated archive
host, so that host is targeted directly.
"""

from __future__ import annotations

import argparse
import urllib.parse
import urllib.request
from pathlib import Path

MART_HOST = "https://jun2026.archive.ensembl.org"
DATASET = "hsapiens_gene_ensembl"

QUERIES = {
    "gene_coords.tsv": ["external_gene_name", "chromosome_name",
                        "start_position", "end_position"],
    "biotypes.tsv": ["external_gene_name", "gene_biotype"],
    # Homologue attributes cannot be mixed with structural ones, so paralogs
    # are fetched as their own query.
    "paralogs.tsv": ["external_gene_name",
                     "hsapiens_paralog_associated_gene_name",
                     "hsapiens_paralog_perc_id"],
}


def build_query(attributes) -> str:
    attrs = "".join(f'<Attribute name="{a}"/>' for a in attributes)
    return ('<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
            '<Query virtualSchemaName="default" formatter="TSV" header="1" '
            'uniqueRows="1" count="" datasetConfigVersion="0.6">'
            f'<Dataset name="{DATASET}" interface="default">{attrs}</Dataset>'
            '</Query>')


def download(attributes, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  present, skipping: {dest.name}")
        return
    url = f"{MART_HOST}/biomart/martservice?query=" + urllib.parse.quote(
        build_query(attributes))
    print(f"  fetching {dest.name} ...", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=1800) as r, open(tmp, "wb") as fh:
        while chunk := r.read(1 << 20):
            fh.write(chunk)
    tmp.rename(dest)
    print(f"  saved {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/ref")
    ap.add_argument("--only", nargs="*", choices=sorted(QUERIES),
                    help="Fetch only these files.")
    args = ap.parse_args(argv)

    out = Path(args.out)
    wanted = args.only or list(QUERIES)
    for name in wanted:
        download(QUERIES[name], out / name)
    print(f"\nReference tables in {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
