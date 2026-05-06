# Learning Universal Cancer Progression Trajectories from Multi-Patient Single-Cell Phylogenies

A CloMu-inspired fitness model trained on Morita 2020 AML single-cell phylogenies. Given a clone's current genotype $V \in \{0,1\}^m$, the model predicts the next mutation $j$ to be acquired, and surfaces pairwise epistasis (mutual exclusivity / synergy) via an interpretable learned $\beta$ matrix. Final-phase course project, Virginia Tech Spring 2026.

> **Author**: Hyungmin Kim · `henrykim9319@vt.edu`
> **Course**: Virginia Tech Spring 2026
> **Full technical spec**: [`CLAUDE.md`](./CLAUDE.md) · **Final report**: [`report/final_report.tex`](./report/final_report.tex) · **Slide deck script**: [`report/slide_script.md`](./report/slide_script.md)

---

## Headline results

| Metric (5-fold patient-level CV) | MASTRO ($m{=}30$) | Chance | Ratio |
|---|---:|---:|---:|
| Test Top-5 accuracy | **0.539 ± 0.06** | 0.167 | **3.2×** |
| Test Top-3 accuracy | 0.349 ± 0.04 | 0.100 | 3.5× |
| Test NLL | **2.903** | $\log 30 = 3.401$ | **−0.50 nat** |
| Generalization gap (Top-1) | **+0.070** | — | (small) |

| Cross-source $\beta$ agreement (off-diagonal Pearson) | $r$ | shared genes |
|---|---:|---:|
| **mastro ↔ oncotree2vec** | **+0.852** | **29** |
| clomu ↔ oncotree2vec | +0.756 | 19 |
| mastro ↔ clomu | +0.533 | 19 |

→ Four independent ingestion pipelines for the same Morita 2020 cohort recover the same epistatic structure. The mastro↔oncotree2vec correlation $r = 0.852$ over their *full* 29-gene intersection is the single strongest cross-source agreement we measure: strong evidence the model is learning real AML biology, not artifacts of any single tree-construction pipeline.

---

## Repository layout

```
.
├── README.md                    # this file
├── CLAUDE.md                    # full technical spec + status table
├── requirements.txt             # pinned deps (PyTorch, NetworkX, pandas, scipy, etc.)
├── .gitignore                   # excludes .venv/, data/raw/, __pycache__, *.png (except figures), *.pdf (except references/)
│
├── data/                        # 4 real-data sources + 1 synthetic, behind one loader
│   ├── loader.py                #   load_dataset(source="auto"|"mastro"|"clomu"|"oncotree2vec"|"xlsx"|"simulator")
│   ├── mastro_ingest.py         #   MASTRO trees-aml.txt parser  (top priority)
│   ├── clomu_ingest.py          #   CloMu AML.npy parser
│   ├── oncotree2vec_ingest.py   #   GEXF + Hungarian-recovered gene mapping
│   ├── morita_ingest.py         #   Morita SD4 xlsx + VAF linear chain
│   ├── simulator.py             #   synthetic generator with planted (alpha, beta)
│   ├── README.md                #   per-source schema + filter rules
│   └── raw/                     #   downloaded data (gitignored — see Data section)
│
├── models/                      # PyTorch fitness models + training utilities
│   ├── fitness_model.py         #   FitnessModel (linear alpha+beta) and NeuralFitnessModel (2-FC + ReLU, h=5)
│   ├── loss.py                  #   supervised_loss = NLL + lambda*|beta|_1, gumbel_softmax_*
│   ├── evaluation.py            #   top_k_accuracy, evaluate_model
│   └── cross_validation.py      #   patient-level k-fold (cross_validate, CVResult, FoldResult)
│
├── utils/                       # tree preprocessing + visualization helpers
│   ├── preprocessing.py         #   trees_to_edge_pairs(trees, n_mutations) -> EdgeBatch
│   └── visualization.py         #   plot_beta_heatmap, plot_alpha_bars, plot_beta_comparison, plot_top_trajectories
│
├── notebooks/                   # 5 runnable jupytext-style scripts
│   ├── 01_train_and_visualize.py        # synthetic-oracle sanity check + interpretation on one source
│   ├── 02_evaluation_and_comparison.py  # NN vs Linear (Top-k, 5-fold CV)
│   ├── 03_final_comparison.py           # 3-source (clomu/oncotree2vec/xlsx) beta agreement
│   ├── 04_clomu_final.py                # clomu benchmark + biology + per-patient case study
│   ├── 05_mastro_benchmark.py           # MASTRO 5-fold CV + 4-way Pearson + 3-panel beta heatmap
│   └── figures/                         # output PNGs (committed)
│
├── report/                      # paper + slide artifacts
│   ├── final_report.tex         #   11pt LaTeX, 17 references, 4 tables, 2 figures (Overleaf-ready)
│   ├── sections.md              #   prose source for sections 4 (Algorithmic Approach) and 5 (Results)
│   └── slide_script.md          #   11-slide deck with English + Korean speaker scripts
│
└── references/                  # source PDFs (allowed in git via gitignore exception)
    ├── Morita et al. - 2020 - Clonal evolution of acute myeloid leukemia ... .pdf
    └── Ivanovic and El-Kebir - 2023 - Modeling and predicting cancer clonal evolution ... .pdf
```

---

## Installation

Tested on Python 3.10–3.13, CPU-only (no GPU required at this scale).

```bash
git clone git@github.com:hyungminkimdev/cancer-progression-clomu.git
cd cancer-progression-clomu

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Dependencies** (`requirements.txt`):

| Package | Why |
|---|---|
| `torch>=2.0` | model + Adam + Gumbel-Softmax |
| `numpy>=1.24`, `pandas>=2.0` | array math + xlsx ingestion |
| `networkx>=3.0` | tree representation + transitive reduction |
| `scipy>=1.10` | Hungarian assignment (`linear_sum_assignment`) |
| `matplotlib>=3.7`, `seaborn>=0.13` | β heatmap + α bars + trajectory plots |
| `openpyxl>=3.1` | Morita SD4 xlsx reader |
| `scikit-learn>=1.3` | k-fold split utilities |
| `tqdm>=4.65` | progress bars |

End-to-end runtime on CPU: each notebook < 30 s.

---

## Data sources

The full pipeline supports four real-data ingestion paths and one synthetic oracle. **Real datasets are gitignored** (`data/raw/`); download the files below to enable each source.

| Priority | Source | Patients / m / edges | Origin | File path expected |
|---:|---|---:|---|---|
| **1** | **mastro** | 120 / 30 / 422 | [VandinLab/MASTRO](https://github.com/VandinLab/MASTRO) — `data/trees-aml.txt` | `data/raw/mastro_trees.txt` |
| 2 | clomu | 77 / 20 / 304 | [elkebir-group/CloMu](https://github.com/elkebir-group/CloMu) — `data/realData/AML.npy` | `data/raw/clomu_AML.npy` |
| 3 | oncotree2vec | 123 / 30 / 469 | [cbg-ethz/oncotree2vec](https://github.com/cbg-ethz/oncotree2vec) — `data/raw/MoritaTrees.zip` | `data/raw/oncotree2vec_trees/<i>.gexf` (123) + `data/raw/oncotree2vec_label_to_gene.csv` (committed) |
| 4 | xlsx | 120 / 31 / 438 | Morita et al. 2020 *Nature Communications* Supplementary Data 4 ([DOI: 10.1038/s41467-020-19119-8](https://doi.org/10.1038/s41467-020-19119-8)) | `data/raw/41467_2020_19119_MOESM4_ESM.xlsx` |
| 5 | simulator | 200 (synthetic) / 15 / ~2700 | `data/simulator.py` — planted ground-truth $(\alpha, \beta)$ | (no download) |

The unified loader's `auto` mode resolves to the first source that exists on disk, in priority order. Force a specific source with `source="..."`.

```python
from data import load_dataset

trees, gene_names, _ = load_dataset(source="mastro")
print(len(trees), len(gene_names))   # 120 30
```

---

## Quick start

Train the linear fitness model on MASTRO and inspect the learned $\beta$ in 30 s:

```python
import torch
from data import load_dataset
from utils import trees_to_edge_pairs
from models import FitnessModel, supervised_loss

trees, genes, _ = load_dataset(source="mastro")
m = len(genes)
batch = trees_to_edge_pairs(trees, n_mutations=m)

model = FitnessModel(m)
opt = torch.optim.Adam(model.parameters(), lr=5e-2)
for _ in range(1500):
    opt.zero_grad()
    loss, _, _ = supervised_loss(model, batch.V, batch.j, lam_l1=1e-2)
    loss.backward(); opt.step()

beta = model.beta_eff.detach().numpy()
print(beta.shape)   # (30, 30)  — the interpretable epistasis matrix
```

---

## Reproducing the benchmarks

All notebooks are jupytext-style `.py` scripts (each cell delimited by `# %%`) — runnable directly with Python. Use `MPLBACKEND=Agg` to skip interactive plot windows.

| # | Notebook | What it does | Key outputs |
|---:|---|---|---|
| 01 | [`notebooks/01_train_and_visualize.py`](./notebooks/01_train_and_visualize.py) | Synthetic-oracle sanity check (planted $(\alpha,\beta)$ recovery) + single-source training on the auto-resolved data | `figures/beta_recovery_synthetic.png`; planted-vs-learned 80% sign accuracy, $r = 0.482$ |
| 02 | [`notebooks/02_evaluation_and_comparison.py`](./notebooks/02_evaluation_and_comparison.py) | Linear vs Neural head-to-head, 5-fold CV on `oncotree2vec` | Top-{1,3,5} + NLL table; figures `beta_xlsx.png`, `beta_oncotree2vec.png`, `beta_comparison.png` |
| 03 | [`notebooks/03_final_comparison.py`](./notebooks/03_final_comparison.py) | 3-source comparison (clomu / oncotree2vec / xlsx) | `figures/beta_three_way.png` |
| 04 | [`notebooks/04_clomu_final.py`](./notebooks/04_clomu_final.py) | clomu benchmark + biology (top synergy / ME) + per-patient case study | `figures/case_study.png` |
| 05 | [`notebooks/05_mastro_benchmark.py`](./notebooks/05_mastro_benchmark.py) | **Headline:** MASTRO 5-fold CV + 4-way β Pearson + 3-panel mastro/clomu/oncotree2vec heatmap | `figures/beta_three_way_with_mastro.png`, `figures/mastro_summary.txt` |

Run them all in order:

```bash
MPLBACKEND=Agg .venv/bin/python notebooks/01_train_and_visualize.py
MPLBACKEND=Agg .venv/bin/python notebooks/02_evaluation_and_comparison.py
MPLBACKEND=Agg .venv/bin/python notebooks/03_final_comparison.py
MPLBACKEND=Agg .venv/bin/python notebooks/04_clomu_final.py
MPLBACKEND=Agg .venv/bin/python notebooks/05_mastro_benchmark.py
```

---

## Model and math summary

### Tree → supervised pairs

Per patient $i$ we observe a phylogenetic tree $T_i$. Each edge $(u, v)$ corresponds to acquisition of a single mutation $j_v$ on the lineage from clone $u$ to clone $v$. We extract a supervised pair $(V_u, j_v)$ where $V_u$ is the cumulative genotype obtained by walking from the root to $u$:

$$\mathcal{D} = \bigcup_i \{(V_u^{(i)}, j_v^{(i)}) : (u,v) \in T_i\}, \quad N \approx 422\text{–}469.$$

Multi-gain edges are deterministically expanded into chains; re-acquisition edges (parallel evolution) are dropped at ingestion.

### Fitness function — two implementations

**Linear (interpretable, default):**

$$f(V, j) = \alpha_j + \sum_{i \in V} \beta_{ij}, \qquad \beta_{ii} = 0.$$

- $\beta_{ij} > 0$ ⇒ **synergy**, $\beta_{ij} < 0$ ⇒ **mutual exclusivity** / synthetic lethality
- $m + m^2$ parameters (≈ 930 at $m=30$)

**Neural (CloMu-style ablation):**

$$f_\theta(V) = W_2 \, \mathrm{ReLU}(W_1 V + b_1) + b_2, \qquad h = 5.$$

- Hidden width $h=5$ matches CloMu's $L=5$ bottleneck
- Expresses higher-order epistasis but lacks closed-form interpretation

### Probability — masked softmax (infinite-sites)

$$P(j \mid V) = \frac{\exp f(V, j)}{\sum_{k:\, V_k = 0} \exp f(V, k)}, \qquad f(V, j) := -\infty \text{ if } V_j = 1.$$

A present mutation cannot be re-acquired.

### Loss + regularization

$$\mathcal{L}_\text{total} = -\frac{1}{N} \sum_{(V, j) \in \mathcal{D}} \log P(j \mid V; \theta) + \lambda \sum_{i \neq j} |\beta_{ij}|, \qquad \lambda = 10^{-2}.$$

Linear: L1 on off-diagonal $\beta$ (Lasso). Neural: Adam weight-decay $10^{-3}$ instead.

**Optimizer**: Adam, $\text{lr} = 5 \times 10^{-2}$, 1500 epochs, full-batch. Converges in < 1 s/training run on CPU at the current scale.

### Evaluation

- **Patient-level 5-fold CV** (not edge-level — leakage prevention)
- Top-$k$ accuracy for $k \in \{1, 3, 5\}$
- Held-out NLL (compared against $\log m$ chance baseline)
- Generalization gap $\Delta = \text{Top-1}_\text{train} - \text{Top-1}_\text{test}$

---

## Key results

### Table 1 — 4-source comparison (Linear $\alpha + \beta$, 5-fold CV)

| Source | Patients | $m$ | Edges | Branching | Test Top-1 | Test Top-3 | Test Top-5 | Test NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mastro** | 120 | 30 | 422 | 48 | $0.111 \pm 0.02$ | **$0.349 \pm 0.04$** | **$0.539 \pm 0.06$** | **$2.903$** |
| clomu | 77 | 20 | 304 | 35 | $0.131 \pm 0.06$ | $0.381 \pm 0.04$ | $0.584 \pm 0.05$ | $2.623$ |
| oncotree2vec | 123 | 30 | 469 | 48 | $0.125 \pm 0.03$ | $0.359 \pm 0.04$ | $0.521 \pm 0.06$ | $2.938$ |
| xlsx | 120 | 31 | 438 | 0 | $0.173 \pm 0.06$ | $0.371 \pm 0.06$ | $0.529 \pm 0.07$ | $2.925$ |
| chance ($m{=}30$) | — | 30 | — | — | $0.033$ | $0.100$ | $0.167$ | $3.401$ |

NLL ratios essentially tied: mastro $2.903 / 3.401 = 0.853$, clomu $2.623 / 2.996 = 0.876$.

### Table 2 — Linear vs Neural (5-fold CV) — same pattern on both sources

| Source | Model | Train Top-1 | Test Top-1 | Test Top-3 | Test Top-5 | Test NLL | Gen. $\Delta$ |
|---|---|---:|---:|---:|---:|---:|---:|
| **mastro** | Linear ($\alpha + \beta$) | $0.181$ | $0.111 \pm 0.02$ | $0.349 \pm 0.04$ | **$0.539 \pm 0.06$** | **$2.903$** | **$+0.070$** |
| $m{=}30$ | Neural (h=5) | $0.331$ | **$0.139 \pm 0.04$** | **$0.351 \pm 0.05$** | $0.520 \pm 0.05$ | $3.372$ | $+0.192$ |
| clomu | Linear ($\alpha + \beta$) | $0.210$ | $0.131 \pm 0.06$ | $0.381 \pm 0.04$ | **$0.584 \pm 0.05$** | **$2.623$** | **$+0.079$** |
| $m{=}20$ | Neural (h=5) | $0.415$ | **$0.160 \pm 0.05$** | **$0.433 \pm 0.03$** | $0.577 \pm 0.02$ | $3.335$ | $+0.255$ |

**Verdict**: Neural shows a marginal Top-1 / Top-3 advantage but its test NLL exceeds chance on `clomu` and sits at the chance floor on `mastro` — *miscalibrated, overconfident on wrong predictions*. Linear has gen-gap 3× smaller and well-below-chance NLL on both sources. **At cohort scale ≤ 500 edges, sparse pairwise epistasis is the right inductive bias.**

---

## Top biological findings (linear model, full MASTRO corpus)

### Top-5 synergy (positive $\beta$)

| Pair | $\beta$ | Biological interpretation |
|---|---:|---|
| IDH2 → SRSF2 | **+1.52** | Documented MDS/AML subtype combining DNA hypermethylation with splicing dysregulation |
| NPM1 → FLT3 | +0.48 | Canonical NPM1+/FLT3-ITD AML duo |
| DNMT3A → NPM1 | +0.42 | Textbook DNMT3A pre-leukemic clonal-hematopoiesis cascade |
| NPM1 → NRAS | +0.35 | RAS-pathway activation downstream of NPM1 |
| NPM1 → PTPN11 | +0.34 | RAS-MAPK pathway co-activation |

### Top founders (largest $\alpha$, $P(j \mid V = \emptyset) \propto \exp \alpha_j$)

NPM1 (+1.68), DNMT3A (+1.65), FLT3 (+1.61), NRAS (+1.53), IDH2 (+1.31)

All match the established AML founding-event literature.

### Top-5 mutual exclusivity ($\beta < 0$, magnitudes at L1 floor)

The MASTRO cohort is dominated by NPM1 / DNMT3A / FLT3 driven evolution, so the documented mutual-exclusivity signal is genuinely smaller than the synergy signal under our $\lambda = 10^{-2}$ prior. Top entries: U2AF1 → PTPN11 ($-0.030$), RUNX1 → NPM1 ($-0.028$), IDH1 → TP53 ($-0.028$), IDH2 → TET2 ($-0.024$), IDH2 → PHF6 ($-0.023$). The CloMu source's variant-level resolution surfaces a few additional pairs (NPM1 → SRSF2 $-0.53$, NPM1 → DNMT3A $-0.33$) that the gene-level MASTRO corpus does not separate as sharply.

---

## Module API quick reference

### Data ingestion (all return `(trees, gene_names, ground_truth_or_None)`)

```python
from data import load_dataset

trees, genes, _    = load_dataset(source="mastro")           # 120 patients, m=30, n=422
trees, genes, _    = load_dataset(source="clomu")            #  77 patients, m=20, n=304
trees, genes, _    = load_dataset(source="oncotree2vec")     # 123 patients, m=30, n=469
trees, genes, _    = load_dataset(source="xlsx")             # 120 patients, m=31, n=438
trees, genes, gt   = load_dataset(source="simulator")        # 200 patients, m=15, gt=GroundTruth
```

### Tree → batch

```python
from utils import trees_to_edge_pairs
batch = trees_to_edge_pairs(trees, n_mutations=len(genes))
batch.V   # (N, m) torch.float32 — parent genotypes
batch.j   # (N,)   torch.long    — index of acquired mutation
```

### Models

```python
from models import FitnessModel, NeuralFitnessModel, supervised_loss

linear  = FitnessModel(n_mutations=m)                    # alpha + V·beta_eff
neural  = NeuralFitnessModel(n_mutations=m, hidden_dim=5) # 2-FC + ReLU

logp = linear.log_prob_next(batch.V)        # (N, m) masked log-softmax
loss, nll, l1 = supervised_loss(linear, batch.V, batch.j, lam_l1=1e-2)
```

### Evaluation

```python
from models import top_k_accuracy, evaluate_model, cross_validate, FitnessModel

acc1, acc3, acc5 = top_k_accuracy(linear, batch.V, batch.j, k_values=(1, 3, 5))
metrics = evaluate_model(linear, batch.V, batch.j)        # {nll, top1, top3, top5, chance_*}

result = cross_validate(
    trees, n_mutations=m,
    model_factory=lambda: FitnessModel(m),
    n_folds=5, n_epochs=1500, lr=5e-2, lam_l1=1e-2,
    seed=0, model_name="linear",
)
print(result.summary())   # {test_top1_mean, test_top1_std, ..., test_nll_mean, ...}
```

### Visualization

```python
from utils import plot_beta_heatmap, plot_alpha_bars, plot_beta_comparison, plot_top_trajectories

plot_beta_heatmap(linear.beta_eff.detach().numpy(), genes, save_path="beta.png")
plot_alpha_bars(linear.alpha.detach().numpy(), genes, save_path="alpha.png")
```

---

## Citation

If you use any part of this code or analysis, please cite the source papers below in addition to this repository:

```bibtex
@misc{kim2026clomu,
  author = {Kim, Hyungmin},
  title  = {Learning Universal Cancer Progression Trajectories from Multi-Patient Single-Cell Phylogenies},
  year   = {2026},
  note   = {Course project, Virginia Tech, Spring 2026},
  url    = {https://github.com/hyungminkimdev/cancer-progression-clomu}
}

@article{morita2020,
  author  = {Morita, K. and others},
  title   = {Clonal evolution of acute myeloid leukemia revealed by high-throughput single-cell genomics},
  journal = {Nature Communications},
  volume  = {11}, pages = {5327}, year = {2020},
  doi     = {10.1038/s41467-020-19119-8}
}

@article{ivanovic2023clomu,
  author  = {Ivanovic, S. and El-Kebir, M.},
  title   = {Modeling and predicting cancer clonal evolution with reinforcement learning},
  journal = {Genome Research},
  volume  = {33}, number = {7}, pages = {1078--1088}, year = {2023}
}

@misc{pellegrina2023mastro,
  author       = {Pellegrina, L. and Vandin, F.},
  title        = {{MASTRO: Discovering significantly associated patterns of clonal evolution from multi-tumour cohort phylogenies}},
  howpublished = {GitHub repository \texttt{VandinLab/MASTRO}},
  year         = {2023},
  url          = {https://github.com/VandinLab/MASTRO}
}
```

---

## References

Source PDFs available locally in [`references/`](./references/):

- Morita, K. et al. (2020). *Clonal evolution of acute myeloid leukemia revealed by high-throughput single-cell genomics.* **Nature Communications** 11, 5327.
- Ivanovic, S., & El-Kebir, M. (2023). *Modeling and predicting cancer clonal evolution with reinforcement learning.* **Genome Research** 33(7), 1078–1088.
- Pellegrina, L. & Vandin, F. (2023). *MASTRO.* GitHub: [VandinLab/MASTRO](https://github.com/VandinLab/MASTRO).

Additional methods cited in [`report/final_report.tex`](./report/final_report.tex):

- Jahn, K., Kuipers, J., & Beerenwinkel, N. (2016). *Tree inference for single-cell data* (SCITE). **Genome Biology** 17, 86.
- Malikic, S. et al. (2019). *Integrative inference of subclonal tumour evolution from single-cell and bulk sequencing data* (B-SCITE). **Nature Communications** 10, 2750.
- Papaemmanuil, E. et al. (2016). *Genomic classification and prognosis in acute myeloid leukemia.* **NEJM** 374(23), 2209–2221.
- Tibshirani, R. (1996). *Regression shrinkage and selection via the lasso.* **JRSS B** 58(1), 267–288.
- Jang, E., Gu, S., & Poole, B. (2017). *Categorical reparameterization with Gumbel-softmax.* **ICLR**.

Code resources cited:

- [cbg-ethz/oncotree2vec](https://github.com/cbg-ethz/oncotree2vec) — community mirror of Morita 2020 phylogenies as GEXF.
- [elkebir-group/CloMu](https://github.com/elkebir-group/CloMu) — original CloMu implementation + curated AML data.
- [msu-alglab/essentcell](https://github.com/msu-alglab/essentcell) — ILP-based phylogeny inference (cited only).

---

## Acknowledgements

- The CloMu authors (Ivanovic & El-Kebir) for releasing both the framework and the curated AML B-SCITE trees.
- Pellegrina & Vandin for the MASTRO trees-aml.txt release with explicit edge typing.
- Morita et al. for the underlying scDNA-seq cohort that the entire benchmark is built on.

---

## License

Course project — code released under the MIT License unless source files note otherwise. Source PDFs in `references/` retain their original publishers' rights and are included for course-submission purposes only.
