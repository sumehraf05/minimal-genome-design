# Minimal genomic models of cellular function

**What is the smallest set of genomic regions a human cell can do without,
how much does that change between cell types, and what evidence is missing?**

This project builds candidate minimal-genome designs from DepMap's
genome-wide CRISPR knockout screens (1,108 cell lines, 17,916 genes), scores
contiguous genomic regions for removability, attaches an explicit uncertainty
bound to every call, and quantifies the data gaps that limit the answer.

![Essentiality labels and prediction](figure1_essentiality.png)

---

## Headline results

| | |
|---|---|
| Pan-essential genes | 1,056 of 17,916 (5.9%) |
| Genome removable, pooled across all cell lines | **947 Mb** (37.2% of placed genome) |
| Genome removable in **every** tested cell state | **474 Mb** — pooling overstates the floor by 473 Mb |
| Largest contiguous removable region | 15 Mb pooled → 5 Mb once all cell states must agree |
| Predicting essentiality from gene properties | AP 0.400 vs 0.059 base rate, on held-out genes |
| Protein-coding genes with no screen data | 1,582 — blocking 13% of non-removable regions |
| Cell lines a lineage needs to certify a region | **73** at a 5% threshold; only 5 of 20 lineages qualify |

---

## The three questions, and what the pipeline answers

### 1. Which genes are dispensable, and can that be predicted?

Chronos gene-effect scores are turned into pan-essential / selective /
non-essential labels, then validated against families chosen in advance:
RNA Pol II 91% pan-essential, large ribosome 79%, proteasome 74% — against
**0% of 54 keratins and 0% of 315 olfactory receptors** (Fig. 1A).

A model then predicts essentiality from gene properties alone, never from the
screen. Scored on **held-out genes** against two baselines:

| Model | Average precision | ROC AUC |
|---|---|---|
| majority class | 0.059 | 0.500 |
| mean expression only | 0.303 | 0.865 |
| logistic regression | 0.382 | 0.906 |
| **random forest** | **0.400** | **0.912** |

Paralog buffering is reproduced and is non-monotonic: genes with a 50–70%
identical paralog are pan-essential 1.4% of the time, against 12.9% for genes
with no paralog, rising again above 90% identity (Fig. 2A). The upturn may be
an assay artifact — guides against near-identical duplicates can cut both
loci.

### 2. Which *regions* can be removed together, and how sure are we?

![Regions, paralogs and data gaps](figure2_regions.png)

Genes are rolled up onto 1 Mb windows. A region is only as removable as its
**least** dispensable gene, so each window is scored by its maximum
dependency — averaging would let a window of dispensable genes hide one
lethal gene. Every window carries a Wilson upper bound, so a gene called
dispensable across 1,100 lines and one called dispensable across 30 are not
treated alike.

947 of 2,544 windows (37.2%) are confidently removable, forming 491
contiguous regions. Of the 1,597 that are not: **82% are blocked by biology,
18% by missing data** (Fig. 2C).

Two independent checks, neither used in scoring: removable windows hold a
median 2 genes/Mb against 8 for blocked windows, and the chromosome ranking
(chr4 55%, chr18 54% most removable; chr19 7%, chr17 14% least) reproduces
known human chromosome gene density (Fig. 2D).

### 3. How do the requirements change across cell states?

![Cell-state analysis](figure3_cell_states.png)

Labels are recomputed within each of 20 lineages. The split recovers
canonical lineage dependencies without being given any of them — KRAS in
pancreas (0.94 vs 0.32 median), MYB in myeloid, SOX10 and BRAF in skin,
CTNNB1 and TCF7L2 in bowel, PAX8 in kidney (Fig. 3D).

**Pooling overstates what is removable.** Requiring every tested cell state
to agree cuts 947 Mb to 474 Mb and fragments it from a 15 Mb maximum region
to 5 Mb across 341 pieces. 464 windows are removable in some lineages but not
others — those are where a design must know which cell it is for.

---

## Two design decisions that drive everything

**One row per gene, so leakage is structural.** The natural framing — one row
per gene × cell-line pair, split at random — puts the same gene in train and
test, lets the model memorise gene identity, and produces an excellent score
that means nothing. Here each gene appears once, so held-out-gene evaluation
is not something you can forget to do. On top of that,
`features.check_no_label_leakage` raises if any screen-derived column reaches
the feature table, and a test plants a copy of the target to prove the guard
fires.

**Silence is not disagreement.** Even with zero observed dependencies, a
lineage's Wilson bound exceeds a 5% threshold until it has **73 screened cell
lines**. Only 5 of 20 lineages reach that. An earlier version of this
analysis counted the other 15 as disagreeing and reported *zero* regions
removable in every lineage — an artifact of the comparison, not a result. The
comparison now runs over lineages with the power to make a call, and the
power requirement is reported as a finding in its own right.

---

## Reproducing

```bash
conda env create -f environment.yml && conda activate essentiality
# or: python3 -m venv .venv && source .venv/bin/activate
#     pip install -r requirements-dev.txt

python -m src.fetch_reference              # Ensembl: coordinates, biotypes, paralogs
# DepMap 25Q2 files go in data/raw/ (see below)

pytest                                     # 96 tests, no DepMap download needed
python run_analysis.py     --data-dir data/raw --out results/
python run_regions.py      --labels results/gene_labels.csv --out results/
python run_cell_states.py  --data-dir data/raw --out results/
```

### Data

From [DepMap Public 25Q2](https://depmap.org/portal/data_page/?tab=allData)
into `data/raw/` (one release throughout — mixing releases averages over
different cell populations, and the pipeline warns when it detects this):

| File | Used for |
|---|---|
| `CRISPRGeneEffect.csv` | Chronos scores — the target |
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | expression features |
| `Model.csv` | lineage, for the cell-state analysis |
| `CRISPRInferredCommonEssential.csv` | optional check on the labels only |

Reference tables come from Ensembl 116 via `src/fetch_reference.py`.

### Layout

```
src/
  load.py            DepMap matrix parsing, cell-line alignment
  labels.py          Chronos scores -> essentiality classes
  features.py        gene-level features + the leakage guard
  model.py           model comparison against baselines
  regions.py         genomic windows, Wilson bounds, removability
  cell_states.py     per-lineage labels, statistical power, agreement
  fetch_reference.py Ensembl BioMart downloads
tests/               96 tests on synthetic fixtures
```

---

## Limitations

**Single-gene essentiality is used to score multi-gene regions.** The scoring
assumes a set of individually dispensable genes is safe to remove together.
Synthetic lethality breaks that: two genes that buffer each other are each
dispensable alone and lethal together. Paralog pairs inside one window are
the obvious risk, and this is the most important missing piece.

**Cancer cell lines are not normal cells.** These are immortalised lines that
already carry large deletions and aneuploidy. Dispensable here does not mean
dispensable in a primary cell.

**Short-term growth only.** A CRISPR screen measures proliferation over
weeks. Genes needed for differentiation, stress response or long-term
viability look dispensable.

**Lineage is a coarse proxy for cell state** — cancer lineage, not
differentiation state or environment. The 5 powered lineages are the ones
DepMap screened most deeply, which is not a random sample of human cell
types.

**Feature importances among expression statistics are not individually
interpretable** — mean, median, SD and CV are strongly collinear, so the
ranking reflects how the model split credit.

**Predicted-removable regions have not been checked against observed
deletions.** `OmicsCNGeneWGS.csv` gives copy number per cell line; asking
whether real cell lines have actually lost the predicted regions is the next
step.

---

## Data sources

- DepMap Public 25Q2. DepMap, Broad (2025). <https://depmap.org>
- Ensembl release 116 (June 2026), EMBL-EBI.
