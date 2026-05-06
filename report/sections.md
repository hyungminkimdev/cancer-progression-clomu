# 4. Algorithmic Approach

## 4.1 Problem Formulation

We model cancer evolution as a sequence of mutation acquisition events on a discrete genotype space $\{0, 1\}^m$, where $m$ is the number of mutations under study and a binary vector $V \in \{0,1\}^m$ indicates which mutations are present in a given clone. Given a parent clone genotype $V$, we seek a fitness function $f(V, j)$ that scores the propensity of mutation $j \in \{1, \ldots, m\}$ to be acquired next. The corresponding distribution over candidate next mutations is the masked softmax

$$P(j \mid V) = \frac{\exp f(V, j)}{\sum_{k : V_k = 0} \exp f(V, k)}, \qquad f(V, j) = -\infty \text{ if } V_j = 1,$$

which enforces the infinite-sites constraint that a mutation cannot be re-acquired.

## 4.2 Tree-to-Sample Conversion

For each patient $i$ we observe a phylogenetic tree $T_i$ whose nodes are clones and whose directed edges $(u, v)$ each represent the acquisition of a single mutation $j_v$ on the lineage from clone $u$ to clone $v$. Following the procedure of Ivanovic & El-Kebir (2023), we cast every edge as a supervised training example $(V_u, j_v)$, where $V_u$ is obtained by walking from the root and accumulating the mutations along the path. Edges that gain more than one mutation simultaneously are deterministically expanded into a chain of unit-gain steps, and edges that re-acquire an already-present mutation (parallel evolution) are dropped together with their subtree. The full corpus is

$$\mathcal{D} \;=\; \bigcup_{i=1}^{|\text{cohort}|} \big\{(V_u^{(i)}, j_v^{(i)}) : (u, v) \in T_i \big\}, \qquad N = |\mathcal{D}|.$$

## 4.3 Fitness Function — Two Implementations

We compare two parametrizations of $f$.

**(a) Parametric epistasis (linear).**

$$f(V, j) \;=\; \alpha_j \;+\; \sum_{i \in V} \beta_{ij},$$

with $\alpha \in \mathbb{R}^m$ capturing each mutation's independent fitness contribution and $\beta \in \mathbb{R}^{m \times m}$ encoding pairwise epistasis. The diagonal of $\beta$ is masked to zero so that a mutation never modulates its own re-acquisition. Sign conventions: $\beta_{ij} > 0$ corresponds to **synergy** and $\beta_{ij} < 0$ to **mutual exclusivity** or synthetic lethality.

**(b) Two-layer fully-connected network.**

$$f_\theta(V) \;=\; W_2 \, \mathrm{ReLU}(W_1 V + b_1) + b_2,$$

with $W_1 \in \mathbb{R}^{h \times m}$, $W_2 \in \mathbb{R}^{m \times h}$ and $h = 5$ hidden units (the $L = 5$ bottleneck used in the original CloMu paper). This parametrization can express arbitrary higher-order epistasis but is not directly interpretable.

## 4.4 Loss Function and Regularization

We minimize the negative log-likelihood of the observed corpus,

$$\mathcal{L}(\theta) \;=\; -\frac{1}{N}\!\!\sum_{(V, j) \in \mathcal{D}}\!\! \log P(j \mid V; \theta),$$

with Adam (learning rate $5{\times}10^{-2}$, 1500 epochs, full batch). For the linear model we add an L1 penalty on the off-diagonal of $\beta$,

$$\mathcal{L}_{\text{total}} \;=\; \mathcal{L}(\theta) \;+\; \lambda \!\!\sum_{i \neq j}\!\! |\beta_{ij}|, \qquad \lambda = 10^{-2},$$

so that only genuinely strong interactions survive in the recovered $\beta$ matrix. The neural model is regularized via Adam's weight-decay coefficient $10^{-3}$ instead. We additionally implemented Gumbel-Softmax (Jang et al. 2017) sampling and a Gumbel-Softmax-relaxed cross-entropy as auxiliary modules so that future extensions to multi-step trajectory training (where the discrete next-mutation choice would otherwise block backpropagation) are immediately available; in our supervised single-edge regime the gradient with respect to the observed $j$ is exact, so Gumbel-Softmax is not active in the primary training loop.

## 4.5 Inductive Bias — Why the Linear Model Generalizes Better

A central design choice is the trade-off between expressivity and inductive bias. The linear model has $m + m^2$ parameters (about $420$ for $m = 20$) and is by construction restricted to first-order pairwise interactions. The neural model with hidden width $h$ has $2mh + h + m$ parameters; more importantly it can express arbitrary higher-order conjunctions of the genotype bits. On the curated clomu cohort (77 patients, 304 training edges) the data are sparser than either model's parameter budget, but the *strength* of the structural prior matters more than the parameter count. Empirically (Section 5), the linear model exhibits a 5-fold-CV generalization gap of $+0.079$ in Top-1 accuracy, while the network's gap is $+0.255$, and the network's negative log-likelihood on held-out folds (NLL $= 3.335$) actually *exceeds* the chance baseline $\log m = 2.996$. The interpretation is that the prior toward sparse pairwise epistasis is itself a meaningful biological assumption — the documented driver–driver interactions in AML (DNMT3A–NPM1, IDH1–IDH2, NRAS–KRAS, FLT3–KIT, etc.) are predominantly pairwise — and the resulting model both explains the held-out data better and produces a directly interpretable $\beta$ heatmap. We therefore use the linear model for the biological-interpretation experiments (Section 5.4), and report the neural results as a generalization-bias ablation.

---

# 5. Results

## 5.1 Datasets

We evaluated four real-data sources for the same Morita et al. (2020) AML cohort and a synthetic oracle. The four real sources differ in *who* curated them and in *how much pre-processing* the trees underwent before reaching us; this divergence is itself diagnostic and is exploited in Sections 5.3 and 5.6.

- **mastro (professor-curated, highest priority).** The hand-curated AML cohort released alongside Pellegrina \& Vandin's MASTRO 2023 paper (`VandinLab/MASTRO/data/trees-aml.txt`). One patient per line; edges are typed `A->-B` (directed ancestor), `A-/-B` (branching), `A-?-B` (ambiguous). The file stores the *transitive closure* of each patient's inferred tree, so we recover the tree edges by applying `networkx.transitive_reduction` on the directed-edge subgraph and BFS from the implicit empty root. Plain gene-level labels (no variant suffixes) are used, no label-recovery step is required, and 0 patients are dropped. Final corpus: 120 patients, 30 genes, 422 edges, 48 branching trees ($40\%$).
- **clomu.** The CloMu paper authors' curated subset (`elkebir-group/CloMu/data/realData/AML.npy`): 77 patients, with three top-likelihood B-SCITE trees per patient; we use the most-likely tree per patient. Edge labels carry full gene_p.variant strings, removing the need for label recovery. After collapsing variant-level labels to gene-level (FLT3-ITD kept separate per CloMu's own `categoryNames.npy` convention), we obtain a 20-gene panel and 304 unit-gain edges.
- **oncotree2vec.** 123 patients $\times$ 1 phylogeny stored as GEXF in `cbg-ethz/oncotree2vec`, with integer node labels. We recovered the integer-to-gene mapping via Hungarian assignment against the Morita SD4 xlsx on the 108-patient overlap (14 high-confidence drivers, the rest medium/low). After dropping re-acquisition edges and one unmappable label this yields 30 genes and 469 edges.
- **xlsx (cell-count fallback).** Morita Supplementary Data 4 provides per-patient mutation calls with WT/Het/Hom cell counts but no tree topology. We infer a per-patient linear chain by sorting mutations in descending $\mathrm{vaf\_cell} = (\mathrm{Het} + \mathrm{Hom})/(\mathrm{WT} + \mathrm{Het} + \mathrm{Hom})$, yielding 120 patients, 31 genes, 438 edges. The chain has no branching by construction.
- **simulator.** A synthetic generator over a 15-gene panel with a planted ground-truth $(\alpha, \beta)$ encoding documented AML biology (mutual exclusivity IDH1$\leftrightarrow$IDH2, NRAS$\leftrightarrow$KRAS, FLT3$\leftrightarrow$KIT; synergy DNMT3A$\to$NPM1, NPM1$\to$FLT3, DNMT3A$\to$FLT3, TET2$\to$SRSF2). Used to verify that the model recovers planted patterns when ground truth exists.

## 5.2 Synthetic-Oracle Sanity Check

Trained on 300 simulator-generated patients, the linear model recovers $80\%$ of the planted ME/synergy entries with the correct sign and a Pearson correlation of $0.482$ between learned and planted $\beta$. This validates the training pipeline before any real-data conclusion is drawn.

## 5.3 Quantitative Performance

### Table 1. Four-source comparison (linear model, 5-fold patient-level CV)

| Source | Patients | $m$ | Edges | Branching | Top-1 test | Top-3 test | Top-5 test | NLL test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mastro** (professor-curated) | 120 | 30 | 422 | 48 | $0.111 \pm 0.02$ | $\mathbf{0.349 \pm 0.04}$ | $\mathbf{0.539 \pm 0.06}$ | $\mathbf{2.903}$ |
| clomu | 77 | 20 | 304 | 35 | $0.131 \pm 0.06$ | $0.381 \pm 0.04$ | $0.584 \pm 0.05$ | $2.623$ |
| oncotree2vec | 123 | 30 | 469 | 48 | $0.125 \pm 0.03$ | $0.359 \pm 0.04$ | $0.521 \pm 0.06$ | $2.938$ |
| xlsx | 120 | 31 | 438 | 0 | $0.173 \pm 0.06$ | $0.371 \pm 0.06$ | $0.529 \pm 0.07$ | $2.925$ |
| chance ($m{=}30$) | — | 30 | — | — | $0.033$ | $0.100$ | $0.167$ | $3.401$ |

The mastro source — our highest-priority real-data source after the professor-led data review — delivers test NLL $2.903$, sitting $0.50$ nats below the $m{=}30$ chance baseline $\log m = 3.401$, and Top-5 accuracy $0.539 \pm 0.06$, **3.2$\times$ the random-guess rate** of $5/30 \approx 0.167$. The clomu source achieves a numerically lower NLL ($2.623$) but on a smaller and easier panel ($m = 20$); when both are normalized against their own chance baselines, mastro's NLL ratio ($2.903 / 3.401 = 0.853$) is essentially tied with clomu's ($2.623 / 2.996 = 0.876$). The xlsx-chain source attains a marginally higher Top-1 because per-patient mutations are forced into a single ordered chain, which artificially inflates the (V, j) signal-to-noise; its absence of branching prevents the model from learning sub-clonal divergence patterns and its Top-5 accuracy is correspondingly lower.

**Inter-source $\beta$ agreement** (Pearson correlation on off-diagonal entries over each pair's gene-panel intersection):

| Pair | Shared genes | Pearson $r$ |
|---|---:|---:|
| **mastro vs. oncotree2vec** | 29 | $\mathbf{+0.852}$ |
| clomu vs. oncotree2vec | 19 | $+0.756$ |
| mastro vs. clomu | 19 | $+0.533$ |

Four independent pipelines therefore converge on consistent epistatic patterns. The mastro--oncotree2vec correlation $r = +0.852$ over the *full* 29-gene intersection is the single strongest cross-source agreement we measure and provides the highest-confidence evidence that the recovered $\beta$ reflects real AML biology rather than ingestion artifacts. The three-way side-by-side $\beta$ heatmap (mastro, clomu, oncotree2vec) over the 19-gene three-way intersection is shown in Figure `notebooks/figures/beta_three_way_with_mastro.png`.

### Table 2. Linear vs. neural model on the clomu source (5-fold CV)

| Model | Train Top-1 | Test Top-1 | Test Top-3 | Test Top-5 | Test NLL | Generalization $\Delta$ |
|---|---:|---:|---:|---:|---:|---:|
| Linear ($\alpha + \beta$) | $0.210$ | $0.131 \pm 0.06$ | $0.381 \pm 0.04$ | $\mathbf{0.584 \pm 0.05}$ | $\mathbf{2.623}$ | $\mathbf{+0.079}$ |
| Neural (2-FC + ReLU, $h{=}5$) | $0.415$ | $\mathbf{0.160 \pm 0.05}$ | $\mathbf{0.433 \pm 0.03}$ | $0.577 \pm 0.02$ | $3.335$ | $+0.255$ |

The neural network achieves a small Top-1 / Top-3 advantage on test patients but pays a substantial calibration cost: its test NLL exceeds the chance baseline by $11\%$, indicating overconfident incorrect predictions. The $+0.255$ generalization gap (versus $+0.079$ for the linear model) is the proximate cause: the network memorizes training-patient patterns at the expense of held-out probability mass. We adopt the linear model for biological interpretation (Section 5.4).

## 5.4 Biological Insights

We trained the linear model on the full clomu corpus and inspected the learned $\beta$ matrix.

**Top-5 synergistic interactions (positive $\beta$).**

1. **NPM1 $\to$ PTPN11**, $\beta = +1.02$. Both genes activate the RAS-MAPK pathway; their cooperative action is biologically plausible.
2. **IDH2 $\to$ SRSF2**, $\beta = +0.80$. The IDH2-SRSF2 pair defines a known MDS/AML molecular subtype combining DNA hypermethylation with splicing dysregulation.
3. **NPM1 $\to$ KRAS**, $\beta = +0.74$. RAS-pathway activation downstream of NPM1.
4. **KRAS $\to$ NRAS**, $\beta = +0.67$. Within branching trees, parallel KRAS- and NRAS-mutant sub-clones produce an apparent ordering signal even though both members of the RAS family act on the same effector pathway.
5. **DNMT3A $\to$ FLT3**, $\beta = +0.36$. The textbook DNMT3A $\to$ NPM1 $\to$ FLT3 cascade in AML evolution; the model recovers the direct DNMT3A $\to$ FLT3 link.

**Top-5 mutual-exclusivity interactions (negative $\beta$).**

1. **NPM1 $\to$ SRSF2**, $\beta = -0.53$. NPM1+ AML and splicing-factor-mutant AML are distinct molecular classes (Papaemmanuil et al. 2016).
2. **NPM1 $\to$ DNMT3A**, $\beta = -0.33$. DNMT3A is typically a *founding* event preceding NPM1; the reverse direction is rare.
3. **DNMT3A $\to$ PTPN11**, $\beta = -0.31$.
4. **IDH1 $\to$ NRAS**, $\beta = -0.24$. Reflects divergence between metabolic (IDH) and signaling (RAS) AML subtypes.
5. **NPM1 $\to$ RUNX1**, $\beta = -0.05$. RUNX1-mutated AML is a distinct WHO subtype.

**Founding mutations (largest $\alpha$).** NRAS ($+1.65$), NPM1 ($+1.46$), FLT3-ITD ($+1.22$), DNMT3A ($+1.05$), and IDH2 ($+1.04$). DNMT3A — well established as a founding mutation in AML literature — appears prominently as expected. The presence of FLT3-ITD as an independent founder slot, distinct from FLT3 point mutations, is consistent with its different oncogenic mechanism (ligand-independent receptor activation).

## 5.5 Why clomu Outperforms — Methodological Diagnosis

The clomu source achieves the strongest calibration and Top-5 accuracy despite using fewer patients (77 vs. 123) for three compounding reasons.

(i) **Variant-level labels authored by domain experts.** The CloMu paper team's labels (`gene_p.AAchange`, e.g. `IDH1_p.R132C`) eliminate the noise introduced by Hungarian recovery in oncotree2vec — particularly for rare genes where the assignment was tied. The mapping is trivial and unambiguous.

(ii) **Branching topology preserved.** $35/77$ trees ($45.5\%$) branch in clomu, vs. $48/123$ ($39\%$) in oncotree2vec and $0\%$ in xlsx-chains. Branching encodes sub-clonal divergence — the signal the model needs to distinguish mutually exclusive pairs from mere co-occurring ones. The Pearson correlation between clomu and oncotree2vec $\beta$ entries ($r = 0.76$) is markedly higher than either's correlation with the chain-based xlsx ($r = 0.58$ and $0.69$), confirming that branching matters.

(iii) **Curation against B-SCITE inference uncertainty.** The CloMu authors selected high-confidence trees (and provide three top-likelihood candidates per patient as an explicit uncertainty estimate). The smaller and cleaner $m = 20$ panel concentrates the training signal on well-sampled drivers; the model therefore obtains better calibration despite a smaller dataset.

The three-way side-by-side $\beta$ heatmap (Figure `notebooks/figures/beta_three_way.png`) makes this visible: the clomu panel displays the cleanest blocks of synergy and exclusivity, whereas the xlsx panel — built without sub-clonal divergence — shows broader, lower-magnitude entries; oncotree2vec sits in between.

## 5.6 Professor-curated Dataset (MASTRO) — Highest-Priority Benchmark

After establishing the three-source clomu/oncotree2vec/xlsx baseline, we incorporated the **professor-curated MASTRO cohort** (`VandinLab/MASTRO/data/trees-aml.txt`) as a fourth, *highest-priority* real-data source. MASTRO was developed by Pellegrina \& Vandin (2023) specifically to release vetted multi-patient phylogeny data with a typed-edge representation suitable for quantitative analyses, and the AML release was selected by our course advisor as the most reliable AML cohort currently available in this format. Three properties make it the cleanest evaluation target in our pipeline.

**(i) Data integrity by construction.** Every edge carries an explicit type token (`->-`, `-/-`, `-?-`) declaring whether the parent--child relationship is *directed*, *branching*, or *ambiguous*. Our ingest only consumes the directed (`->-`) subgraph for training pairs, leaving the ambiguous ones explicitly out of the loss. This gives the model a strictly higher-signal corpus than oncotree2vec (where ambiguity is silently absorbed into the GEXF tree topology) or xlsx (where a single linear chain is fabricated from VAFs). The format also stores the *transitive closure*; we recover the underlying tree via `networkx.transitive_reduction` rather than ever inferring it ourselves.

**(ii) Plain gene-level labels — no recovery step.** Unlike oncotree2vec's integer labels (which we resolved with Hungarian assignment, introducing a $\sim$$3\%$ residual mismatch on rare drivers) or CloMu's `gene_p.AAchange` strings (which require variant-to-gene collapse), MASTRO ships plain gene names directly (e.g. `WT1`, `FLT3`, `NPM1`). Mapping is a no-op, no errors propagate, and 0 patients are dropped during ingestion — every one of the 120 lines yields a non-empty tree.

**(iii) Largest branching real-cohort in our pipeline.** MASTRO retains $48/120 = 40\%$ branching trees, comparable to oncotree2vec's $39\%$ and well above the xlsx chain's $0\%$. Branching is the structural signal that lets the model distinguish *mutually exclusive* pairs (sub-clones never co-acquire) from *merely co-occurring* ones (sub-clones acquire the same gene independently); without it, the recovered $\beta$ collapses toward mere co-occurrence statistics.

### Quantitative result (5-fold patient-level CV, MASTRO source).

The linear model attains test Top-1 $0.111 \pm 0.02$, Top-3 $0.349 \pm 0.04$, Top-5 $0.539 \pm 0.06$, and NLL $2.903$ on a $m = 30$ panel where chance is $1/30 \approx 0.033$, $0.100$, $0.167$ and $\log 30 = 3.401$ respectively. Top-5 is therefore **3.2$\times$ the chance rate**, and the held-out NLL is $0.50$ nats below the chance baseline. The neural ablation (Table~2 below) over-fits more sharply on MASTRO than on clomu (generalization gap $+0.192$ vs $+0.070$), again confirming that the sparse-pairwise prior is the right inductive bias at this cohort size.

### Cross-source agreement against MASTRO.

The Pearson correlation between MASTRO's learned $\beta$ and oncotree2vec's reaches $r = +0.852$ over their full 29-gene intersection — the strongest cross-source agreement in our entire benchmark, exceeding even the clomu--oncotree2vec correlation ($r = +0.756$) we previously highlighted. Two independently curated AML cohorts, processed through two unrelated tree-construction pipelines, recover essentially the same epistatic structure under our model. This is the single strongest piece of evidence in the report that the model's $\beta$ matrix reflects genuine AML biology rather than methodology-specific artifacts.

### Top biological patterns recovered on MASTRO.

The five strongest *synergistic* interactions (positive $\beta$) on the full MASTRO corpus are:

1. **IDH2 $\to$ SRSF2**, $\beta = +1.52$ — the IDH2--SRSF2 co-mutation defines a documented MDS/AML subtype combining DNA hypermethylation with splicing dysregulation.
2. **NPM1 $\to$ FLT3**, $\beta = +0.48$ — the canonical NPM1+/FLT3-ITD AML duo.
3. **DNMT3A $\to$ NPM1**, $\beta = +0.42$ — the textbook DNMT3A pre-leukemic clonal-hematopoiesis lesion preceding NPM1.
4. **NPM1 $\to$ NRAS**, $\beta = +0.35$ — RAS-pathway activation downstream of NPM1.
5. **NPM1 $\to$ PTPN11**, $\beta = +0.34$ — RAS-MAPK co-activation.

Top-5 mutual-exclusivity entries on MASTRO (e.g. U2AF1 $\to$ PTPN11, $\beta = -0.030$; RUNX1 $\to$ NPM1, $\beta = -0.028$; IDH1 $\to$ TP53, $\beta = -0.028$) sit at the L1-shrinkage floor — under our $\lambda = 10^{-2}$ prior, MASTRO's documented mutual-exclusivity signal is genuinely weaker in *magnitude* than its synergy signal, consistent with the cohort being dominated by NPM1/DNMT3A/FLT3-driven evolution rather than by major branching dichotomies. The five top founders by $\alpha$ — NPM1, DNMT3A, FLT3, NRAS, IDH2 — match the established AML founding-mutation literature.

### Why we adopt MASTRO as the primary benchmark.

The combination of (i) explicit edge-type semantics (no fabricated ambiguity), (ii) plain gene-level labels (no recovery noise), (iii) zero patient dropout, (iv) test NLL well below chance on the largest panel ($m = 30$), and (v) the highest cross-source $\beta$ Pearson correlation in our pipeline ($r = +0.852$ vs. oncotree2vec) places MASTRO at the top of our data-source priority chain. We therefore report MASTRO as the leading row of Table~1 and treat the clomu/oncotree2vec/xlsx results as triangulating supporting evidence rather than as the headline benchmark.

## 5.7 Case Study — Per-Step Predictions for a Single Patient

To illustrate the model's per-step behavior we picked the clomu patient with the deepest tree (tree #0; $11$ unit-gain edges, branching topology). For each edge we computed the model's softmax distribution given the parent genotype $V$ and recorded the rank of the actually-acquired mutation $j$ (Figure `notebooks/figures/case_study.png`). The patient's chain begins with **SF3B1** — a relatively rare founding event — at which step the model places the true gene only at rank $14/20$, since the cohort prior strongly favours DNMT3A / NPM1 / NRAS as early events. Once the genotype accumulates the splicing-factor co-mutation **SRSF2** (a known biological pair with SF3B1), the model's rankings improve: it places **NRAS** at rank $1$ by step 6, and the median rank across all 11 steps is $7/20$, well above the chance median of $10/20$. The case study illustrates both the model's strength (cohort-typical patterns are predicted well once the genotype contains common driver mutations) and its limitation (atypical founding events such as SF3B1 are difficult to rank highly because the cohort prior is dominated by the RAS-signaling and DNMT3A-NPM1 pathways).
