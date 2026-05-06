# Data

The pipeline reads either **real Morita 2020 AML data** (if present in
`data/raw/`) or falls back to a **synthetic simulator**.

## Real data — Morita et al. 2020

Source: *Clonal evolution of acute myeloid leukemia revealed by high-throughput
single-cell genomics*, Nature Communications 11, 5327 (2020).
DOI: 10.1038/s41467-020-19119-8

**File**: Supplementary Data 4 — `41467_2020_19119_MOESM4_ESM.xlsx`.
Place at `data/raw/41467_2020_19119_MOESM4_ESM.xlsx`; the loader picks it up
automatically.

### Schema (1 sheet, 543 rows × 18 columns)

| column | meaning |
|---|---|
| `sample ID` | patient identifier (123 unique) |
| `gene` | mutated driver gene name (31 unique) |
| `chr`, `start`, `ref allele`, `alt allele` | genomic coordinates |
| `amino acid change`, `function`, `exonic function` | annotation |
| `WT (No. of cells)` | cells genotyped wild-type |
| `Het (No. of cells)` | cells heterozygous for the mutation |
| `Homo (No. of cells)` | cells homozygous for the mutation |
| `Missing (No. of cells)` | dropouts (excluded from the denominator below) |
| `mutated %`, `scDNA-seq VAF`, `bulk VAF` | variant allele frequencies |
| `validated`, `validation method` | orthogonal validation flags |

### Order inference

The xlsx is mutation-level, not clone-level — there is no per-clone genotype
matrix and no edge list. `morita_ingest.build_morita_trees` infers the
acquisition order per patient from cell fractions:

```
vaf_cell = (Het + Homo) / (WT + Het + Homo)
```

For each patient, surviving calls (`vaf_cell ≥ 0.01` and `Het + Homo ≥ 2`)
are sorted by descending `vaf_cell` and emitted as a single linear chain
`∅ → {m1} → {m1, m2} → …`. Multiple variants in the same gene per patient
are collapsed to gene level (max `vaf_cell`).

Rationale: under the infinite-sites assumption, an older mutation has had
more time to expand, so a higher cell fraction implies an earlier event.
The chain is a deliberate simplification (no branching, no within-clone
co-occurrence) but preserves the *which-mutation-follows-which* signal that
the β matrix is designed to learn.

## Synthetic fallback

If `data/raw/` is missing the xlsx, `loader.load_dataset()` calls
`simulator.simulate_cohort()` — clonal trees generated from a planted
ground-truth `(α, β)` based on AML biology:

- mutual exclusivity: IDH1 ↔ IDH2, NRAS ↔ KRAS, FLT3 ↔ KIT
- synergy: DNMT3A → NPM1, NPM1 → FLT3, DNMT3A → FLT3, TET2 → SRSF2

Synthetic mode returns the `GroundTruth` object so the trained `β` can be
quantitatively compared against the planted matrix (recovery sanity check).
