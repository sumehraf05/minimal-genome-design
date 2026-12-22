# Predicting gene essentiality from gene properties

Can a gene's own properties — how broadly it is expressed, whether it has a
close paralog — predict that knocking it out kills human cells?

This project uses DepMap's genome-wide CRISPR knockout screens (~1,200 cancer
cell lines) to label genes as pan-essential, selective, or non-essential, then
asks whether that label is predictable **for genes the model has never seen**.

## Why this framing

DepMap already publishes `CRISPRInferredCommonEssential.csv`, so simply
recomputing which genes are commonly essential reproduces a file you can
download. That list is used here only to check the labelling, never as a
model input.

The question worth asking is the predictive one: what *makes* a gene
indispensable? That connects directly to minimal-genome work — the set of
genes a human cell cannot do without is the human analogue of a minimal gene
set, and a model that predicts membership is a model of what minimality
requires.

## Two failure modes this is built to avoid

**Leakage.** The obvious design — one row per gene × cell-line pair, split
at random — puts the same gene in train and test. The model memorises gene
identity and reports an excellent score that means nothing. Here each gene is
**one row**, so held-out-gene evaluation is structural rather than something
you can forget. On top of that, `features.check_no_label_leakage` raises if
any screen-derived column (`dependency_fraction`, `mean_gene_effect`, …)
reaches the feature table, and `tests/test_model.py` plants a copy of the
target to prove the guard fires.

**Baselines.** Pan-essential genes are a small minority, so accuracy is
meaningless and ROC AUC flatters. Every model is scored against:

| Baseline | Why |
|---|---|
| majority class | shows what accuracy is worth on imbalanced data |
| mean expression alone | highly expressed genes tend to be essential; a richer model has to beat this to justify itself |

Average precision is the headline metric. **If nothing beats expression
alone, that is the finding** — the pipeline says so explicitly rather than
burying it.

## Setup

```bash
conda env create -f environment.yml
conda activate essentiality
```

## Getting the data

**Use one DepMap release for every file.** Essentiality labels and expression
features are both averages over cell lines; taking them from different
releases averages over different cell populations. The analysis restricts
both matrices to their shared cell lines and reports the overlap, and warns
when under half of either matrix is shared -- usually the sign of mixed
releases.

DepMap's portal sits behind a bot check, so the files are normally downloaded
by hand from the data page rather than by script (`src/download.py` works only
where the portal is reachable programmatically).

DepMap publishes a manifest of the current public release. Some URLs are
signed and expire, so it is fetched fresh at download time:

```bash
python -m src.download --list                          # show releases
python -m src.download --release "DepMap Public 26Q1" --out data/raw
```

Files used:

| File | Role |
|---|---|
| `CRISPRGeneEffect.csv` | Chronos scores, cell lines × genes — the target |
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | expression features |
| `CRISPRInferredCommonEssential.csv` | external check on the labels only |
| `Model.csv` | cell line lineage, for confounding checks |

## Running

```bash
python run_analysis.py --data-dir data/raw --out results/
python run_analysis.py --synthetic          # no download needed
```

## How genes are labelled

Chronos scales gene effect so 0 means no growth effect and -1 is the median
effect of a known common-essential gene. A line is called dependent below
**-0.5**. From the fraction of dependent lines:

| Class | Dependent in |
|---|---|
| pan-essential | ≥ 90% of lines |
| selective | 1–90% |
| non-essential | < 1% |

These thresholds are arguments, not constants — the 90% cutoff is a
convention, and results should be reported against more than one value
(`--pan-threshold`). Unscreened lines are `NaN`, not zero, so they leave the
denominator rather than diluting the fraction.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

51 tests covering column parsing, label thresholds, the leakage guard, and a
shuffled-label negative control. No DepMap download required.

## Results

<!-- TODO: fill in from a real 26Q1 run. -->

| | Average precision | ROC AUC |
|---|---|---|
| majority baseline | _ | _ |
| expression only | _ | _ |
| logistic regression | _ | _ |
| random forest | _ | _ |

Label agreement with DepMap's common essentials: Jaccard _ , recall _ .

## Status

- [x] Downloader, loader, labelling, features, model comparison
- [x] Leakage guard and negative control
- [ ] Real DepMap run
- [ ] Paralog features (Ensembl BioMart) — the main missing predictor
- [ ] Comparison against the JCVI syn3.0 minimal gene set
