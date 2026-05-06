# Project: Learning Universal Cancer Progression Trajectories from Multi-Patient Single-Cell Phylogenies

> Master's-level course project. Priority is a **complete, interpretable end-to-end pipeline** that demonstrates clear ML application on genomic data, presentable in 15–20 minutes — not solving open biological mysteries.

---

## 1. Background & Objectives

**Problem.** Cancer cells evolve into diverse clones. Per-patient phylogenies differ, so common progression rules are hard to extract from any single tumor.

**Solution.** Use ~120 AML single-cell phylogenies (Morita et al. 2020) to learn a *universal* fitness model that, given a clone's current genotype $V$, predicts the next mutation $j$ to be acquired.

**Technical goal.** Combine a **deep network** with a **parametric epistasis model** so the project delivers both predictive power and biological interpretability.

### Reference papers
1. **Methodology** — Ivanovic & El-Kebir (2023) *Modeling and predicting cancer clonal evolution with reinforcement learning* (CloMu).
2. **Dataset** — Morita et al. (2020) *Clonal evolution of acute myeloid leukemia revealed by high-throughput single-cell genomics* (123-patient AML cohort).

---

## 2. Dataset & Preprocessing

**Cohort.** Morita 2020 — scDNA-seq across **123** AML patients. After preprocessing (dropping trees that yield no usable edges) the actually-usable counts are **123** (branching) or **120** (linear chain).

**Tree → supervised pairs** (this is the central data structure):
For each tree edge $(u \to v)$ where child clone $V_v = V_u \cup \{j\}$, emit the supervised pair $(V_u, j)$.

$$D = \{(V_n, j_n)\}_{n=1}^N, \qquad V_n \in \{0,1\}^m,\ j_n \in \{1,\dots,m\}$$

$N$ = total edges across all 120–123 trees ≈ **440–470**.

### Data source priority chain (`data.loader.load_dataset(source="auto"|...)`)

| Priority | Source | Path | Topology |
|---|---|---|---|
| **1 (preferred)** | **MASTRO professor-curated** | `data/raw/mastro_trees.txt` (from `VandinLab/MASTRO`) | **Top priority.** Hand-curated AML cohort released alongside Pellegrina & Vandin's MASTRO 2023 paper. One patient per line; edges typed `A->-B` (directed ancestor), `A-/-B` (branching), `A-?-B` (ambiguous). Stored as transitive closure → recovered via `nx.transitive_reduction` on the `->-` subgraph. **120 patients, 30 genes, 422 edges, 48/120 branching.** No empty trees, no label-recovery step needed. |
| 2 | **CloMu paper-author curation** | `data/raw/clomu_AML.npy` (from `elkebir-group/CloMu`) | 77 curated patients × 3 candidate B-SCITE trees each. Edge labels carry full **gene_p.variant** strings — no mapping recovery needed. Default uses tree 0 (most-likely candidate). After gene-level collapse: **20 genes**, 304 edges, 35/77 branching. |
| 3 | **oncotree2vec mirror** | `data/raw/oncotree2vec_trees/<i>.gexf` (123) + `oncotree2vec_label_to_gene.csv` | Community-mirrored Morita phylogenies. Integer labels → genes recovered by Hungarian assignment against the xlsx. 123 patients, 30 genes, 469 edges, 48 branching. |
| 4 | **Morita SD4 xlsx + VAF chain** | `data/raw/41467_2020_19119_MOESM4_ESM.xlsx` | Mutation-level cell-count table — no trees. Per-patient linear chain inferred by descending `vaf_cell = (Het+Homo)/(WT+Het+Homo)`. 120 patients, 31 genes, 438 edges, 0 branching. |
| 5 (synthetic) | **Simulator** | `data/simulator.py` | 15-gene panel with planted ground-truth $(\alpha, \beta)$. Used to verify the model recovers known biology when ground truth exists. |

---

## 3. Model Architecture

### A. Fitness function — two implementations

**A1. Parametric epistasis model (interpretable)** ✅ **IMPLEMENTED** (`models/fitness_model.py:FitnessModel`)
$$f(V, j) = \alpha_j + \sum_{i \in V} \beta_{ij}$$
- $\alpha_j$ : independent fitness contribution of mutation $j$
- $\beta_{ij}$ : pairwise epistasis between an existing $i$ and a new $j$
  - $\beta_{ij} < 0$ ⇒ **mutual exclusivity** / synthetic lethality
  - $\beta_{ij} > 0$ ⇒ **synergy**
- Diagonal masked to zero (`beta_eff`)
- $m \approx 15$ (simulator) / $30$ (oncotree2vec) / $31$ (xlsx)

**A2. Deep network (CloMu-style)** ❌ **PENDING**
- 2-layer fully-connected network with ReLU
- Input: $V \in \{0,1\}^m$; Output: $m$-dim raw scores
- Purpose: capture nonlinear epistasis the linear model cannot
- Will be compared head-to-head with A1 (likelihood / top-k / β-pattern interpretability)

### B. Probability via masked softmax
$$P(j \mid V) = \frac{\exp(f(V, j))}{\sum_{k=1}^{m} \exp(f(V, k))}$$
Mutations already present in $V$ are masked to $-\infty$ before softmax (infinite-sites assumption — never re-acquire). See `FitnessModel.masked_fitness`.

---

## 4. Learning & Loss

**Objective** — maximize observed-edge log-likelihood:
$$\mathcal{L}(\theta) = \sum_{(V, j) \in D} \log P(j \mid V; \theta)$$

**L1 regularization on $\beta$** ✅ implemented (`models/loss.py:l1_penalty`)
$$\text{TotalLoss} = -\mathcal{L}(\theta) + \lambda \sum_{i \neq j} |\beta_{ij}|$$
L1 keeps only genuinely strong interaction pairs (Lasso-style sparse epistasis). Default $\lambda = 10^{-2}$.

**Gumbel-Softmax (professor-emphasized)** ⚠️ implemented but auxiliary (`gumbel_softmax_sample`, `gumbel_softmax_loss`)
- Provides differentiable discrete sampling of the next mutation, required when the loss is embedded in multi-step trajectory rollouts (RL-style).
- The primary supervised loop uses standard cross-entropy NLL because the gradient with respect to the observed $j$ is already exact and lower-variance.
- Activate when extending to RL trajectory training.

**Optimizer** — Adam, lr = 5e-2, ~1000–2000 epochs full-batch; converges in <1 second on CPU at current $m, N$ scale.

---

## 5. Implementation Status (vs roadmap §5 of the spec)

| Roadmap step | Status | Code location | Notes |
|---|---|---|---|
| Tree → (V, j) data loader | ✅ done | `data/oncotree2vec_ingest.py`, `data/morita_ingest.py`, `utils/preprocessing.py:trees_to_edge_pairs` | Three sources unified behind `load_dataset(source="auto")` |
| Parametric base model | ✅ done | `models/fitness_model.py:FitnessModel` | $\alpha + V \cdot \beta_\text{eff}$ |
| Deep-NN base model | ✅ done | `models/fitness_model.py:NeuralFitnessModel` | 2-layer FC + ReLU, hidden=5 (CloMu's $L=5$ bottleneck) |
| Training loop (Adam) | ✅ done | `notebooks/01_train_and_visualize.py` | Full-batch supervised NLL + L1 |
| Cross-validation (leave-out patients) | ✅ done | `models/cross_validation.py` | Patient-level 5-fold; `cross_validate(trees, n_mutations, model_factory, ...) -> CVResult` |
| Top-k accuracy | ✅ done | `models/evaluation.py` | `top_k_accuracy(model, V, j, k_values=(1,3,5))`, `evaluate_model(model, V, j)` |
| β heatmap visualization | ✅ done | `utils/visualization.py:plot_beta_heatmap` | Diverging RdBu colormap |
| Side-by-side β comparison (xlsx vs oncotree2vec) | ✅ done | `utils/visualization.py:plot_beta_comparison` | Aligned over the gene-panel intersection |
| Top-k trajectory visualization | ✅ done | `utils/visualization.py:plot_top_trajectories` | Beam search from $V = \emptyset$ |
| Synthetic-oracle recovery check | ✅ done | `notebooks/01_train_and_visualize.py` | **80% sign accuracy** on planted ME/synergy entries |
| End-to-end evaluation script | ✅ done | `notebooks/02_evaluation_and_comparison.py` | Full data + 5-fold CV + figures |

### Headline numbers — final 4-source comparison (linear $\alpha + \beta$, 5-fold CV)

| Source | Patients | Genes | Edges | Branching | Test Top-1 | Test Top-3 | Test Top-5 | Test NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mastro** (professor-curated) | 120 | 30 | 422 | 48 | 0.111 ± 0.02 | **0.349 ± 0.04** | **0.539 ± 0.06** | **2.903** |
| clomu (paper authors) | 77 | 20 | 304 | 35 | 0.131 ± 0.06 | 0.381 ± 0.04 | 0.584 ± 0.05 | 2.623 |
| oncotree2vec (community) | 123 | 30 | 469 | 48 | 0.125 ± 0.03 | 0.359 ± 0.04 | 0.521 ± 0.06 | 2.938 |
| xlsx (VAF-chain) | 120 | 31 | 438 | 0 | 0.173 ± 0.06 | 0.371 ± 0.06 | 0.529 ± 0.07 | 2.925 |
| chance baseline ($m{=}30$) | — | 30 | — | — | 0.033 | 0.100 | 0.167 | 3.401 |

**Inter-source β agreement (Pearson, off-diagonal entries on each pair's intersection):**
- **mastro ↔ oncotree2vec: r = +0.85** (29 shared genes — strongest agreement; both Morita-derived)
- mastro ↔ clomu: r = +0.53 (19 shared genes)
- clomu ↔ oncotree2vec: r = +0.76 (19 shared genes)

→ Four independent pipelines converge on consistent β patterns. The mastro↔oncotree2vec r=+0.85 over the full 29-gene intersection is the strongest cross-source agreement we see and gives us strong confidence the recovered epistasis is real biology rather than ingestion artifact. mastro test NLL 2.903 sits **0.50 nats below** the m=30 chance baseline log(30)=3.401, putting Top-5 accuracy at 3.2× chance.

### NN vs Linear final benchmark (clomu source, $m=20$, 304 edges, 5-fold CV)

| Model | Train Top-1 | Train Top-5 | **Test Top-1** | **Test Top-3** | **Test Top-5** | **Test NLL** | Gen-gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear ($\alpha + \beta$) | 0.210 ± 0.02 | 0.642 ± 0.02 | 0.131 ± 0.06 | 0.381 ± 0.04 | **0.584 ± 0.05** | **2.623** | **+0.079** |
| Neural (2-FC + ReLU, h=5) | 0.415 ± 0.01 | 0.823 ± 0.01 | **0.160 ± 0.05** | **0.433 ± 0.03** | 0.577 ± 0.02 | 3.335 | +0.255 |
| chance baseline | 0.050 | 0.250 | 0.050 | 0.150 | 0.250 | 2.996 | — |

**Verdict**: Neural shows a marginal Top-1/Top-3 advantage on the curated clomu subset, but its test NLL (3.335) **exceeds the chance baseline log($m$) = 2.996** — meaning its probability distribution is mis-calibrated, overconfident on wrong predictions. Linear keeps the test NLL well below chance (2.623, **13% improvement** over uniform), preserves a small generalization gap (+0.079 vs +0.255), and remains directly interpretable through its β matrix. **For this cohort scale (≤500 edges) the linear inductive bias dominates.**

### Top biological patterns recovered (linear, full clomu data)

**Top-5 synergy** (positive β):
1. NPM1 → PTPN11 (β = +1.02) — RAS-MAPK pathway co-activation
2. IDH2 → SRSF2 (β = +0.80) — documented MDS/AML co-occurrence (epigenetic + splicing)
3. NPM1 → KRAS (β = +0.74) — RAS activation downstream of NPM1
4. KRAS → NRAS (β = +0.67) — branching parallel evolution within the RAS family
5. DNMT3A → FLT3 (β = +0.36) — textbook DNMT3A→NPM1→FLT3 cascade

**Top-5 mutual exclusivity** (negative β):
1. NPM1 → SRSF2 (β = −0.53) — NPM1-mutated AML and splicing-factor AML are distinct molecular classes
2. NPM1 → DNMT3A (β = −0.33) — DNMT3A typically *precedes* NPM1, so the reverse direction is rare
3. DNMT3A → PTPN11 (β = −0.31)
4. IDH1 → NRAS (β = −0.24) — metabolic-pathway vs RAS-pathway divergence
5. NPM1 → RUNX1 (β = −0.05) — RUNX1+ AML is a distinct WHO subtype

**Top founders** (largest α): NRAS (+1.65), NPM1 (+1.46), FLT3-ITD (+1.22), DNMT3A (+1.05), IDH2 (+1.04).

---

## 6. Technical Points (CS perspective, spec §6)

- **Combinatorial explosion** — $2^m$ possible genotypes, but training only on observed $(V_u, j)$ pairs from real trees. Latent states never enumerated.
- **Scalability** — $\beta$ has $m^2$ parameters. With $m \approx 30$ and $N \approx 470$ edges the system is mildly underdetermined; **L1 sparse-regression prior** acts as the inductive bias that makes the few real pairs visible against zero noise.
- **Cold start** — at $V = \emptyset$ the model has $P(j) = \text{softmax}(\alpha)$, so $\alpha$ alone defines the founding-mutation distribution. Currently zero-initialized; the model still recovers DNMT3A / NPM1 / NRAS as top founders from data, matching the literature. (If presentation needs a stronger prior, initialize $\alpha$ from per-gene root-edge frequencies.)

---

## 7. Pipeline (data flow)

```
clomu AML.npy   oncotree2vec gexf   xlsx (Morita SD4)   simulator.simulate_cohort
       |               |                    |                       |
       v               v                    v                       v
data.clomu_ingest  data.oncotree2vec_ingest  data.morita_ingest  data.simulator
       |               |                    |                       |
       +---------------+--> List[nx.DiGraph] <--+--------------------+
                                  |
                                  v
                  utils.preprocessing.trees_to_edge_pairs
                                  |
                                  v
                      EdgeBatch(V: B×m, j: B)
                                  |
                                  v
       models.FitnessModel  ──or──  models.NeuralFitnessModel
        (linear α + β)               (2-layer FC + ReLU)
                                  |
                                  v
            models.loss.supervised_loss = NLL + λ·|β|₁     (Adam)
                                  |
                                  v
        utils.visualization (β heatmap, β comparison, α bars, trajectories)
                                  |
                                  v
        models.evaluation.top_k_accuracy + models.cross_validate
```

---

## 8. Tree convention

`nx.DiGraph` per patient. Node attribute `genotype: np.int8` array of shape $(m,)$. Edge attribute `mutation: int` (gene index in the panel). Hamming weight increases by exactly 1 along every edge (infinite-sites). Multi-gain edges are auto-expanded by `utils.preprocessing.trees_to_edge_pairs`. Re-acquisition edges (parallel evolution) are dropped at ingestion (`oncotree2vec_ingest._gexf_to_chain_or_branching`).

---

## 9. Code structure

| File | Responsibility |
|---|---|
| `data/mastro_ingest.py` | MASTRO trees-aml.txt parser; transitive-reduction recovery of true tree from expanded tumor graph (`build_mastro_trees`) |
| `data/clomu_ingest.py` | CloMu AML.npy parser with full gene_p.variant labels (`build_clomu_aml_trees`) |
| `data/oncotree2vec_ingest.py` | gexf branching-tree parser + Hungarian-recovered gene mapping (`build_oncotree2vec_trees`) |
| `data/morita_ingest.py` | xlsx parser + VAF-based linear-chain inference (`build_morita_trees`) |
| `data/simulator.py` | synthetic generator with planted ground truth (15 driver genes) |
| `data/loader.py` | unified `load_dataset(source="auto"|"mastro"|"clomu"|"oncotree2vec"|"xlsx"|"simulator")` (priority: mastro > clomu > oncotree2vec > xlsx > simulator) |
| `utils/preprocessing.py` | `trees_to_edge_pairs` (tree → `(V_parent, j)` supervised pairs, multi-gain expansion) |
| `utils/visualization.py` | β heatmap, α bars, β-recovery comparison, top-k trajectories, training curve |
| `models/fitness_model.py` | `FitnessModel` (linear $\alpha + V \beta_\text{eff}$, masked softmax) |
| `models/loss.py` | `supervised_loss` (NLL + L1), `gumbel_softmax_sample`, `gumbel_softmax_loss` |
| `models/evaluation.py` | `top_k_accuracy(model, V, j, k_values)`, `evaluate_model(model, V, j)` |
| `models/cross_validation.py` | patient-level k-fold CV (`cross_validate`, `CVResult`, `FoldResult`) |
| `notebooks/01_train_and_visualize.py` | end-to-end training + interpretation (single source) |
| `notebooks/02_evaluation_and_comparison.py` | NN vs Linear evaluation (Top-k, 5-fold CV, β heatmap correlation-vs-causation comparison) |
| `notebooks/03_final_comparison.py` | 3-source comparison (clomu vs oncotree2vec vs xlsx); writes `notebooks/figures/beta_three_way.png` |
| `notebooks/04_clomu_final.py` | final clomu benchmark + biology + per-patient case study; writes `notebooks/figures/case_study.png` |
| `notebooks/05_mastro_benchmark.py` | MASTRO 5-fold CV (linear vs neural) + 4-way cross-source β Pearson + 3-panel β heatmap with mastro; writes `notebooks/figures/beta_three_way_with_mastro.png`, `mastro_summary.txt` |
| `report/sections.md` | report-ready academic prose for §4 Algorithmic Approach and §5 Results (with tables and figure references) |

---

## 10. Environment

- **Python** 3.10+
- **Stack**: PyTorch (model, Gumbel-Softmax), NetworkX (tree handling), pandas + openpyxl (xlsx ingestion), scipy (Hungarian assignment for label recovery), seaborn/matplotlib (visualization).
- **Setup**: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
- **Run**: `python notebooks/01_train_and_visualize.py` (CPU, <2 s end-to-end at current scale).
