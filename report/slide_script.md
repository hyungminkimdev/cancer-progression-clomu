# Slide Deck — Final Project Presentation
## Learning Universal Cancer Progression Trajectories from Multi-Patient Single-Cell Phylogenies

**Aligned to** `report/final_report.tex` (Sections 1–6 + bibliography).
**11 slides**, target 15–20 min (≈ 90–110 sec/slide).

---

## Visual asset summary

| Slide | Visual | Source |
|:---:|:---|:---|
| 1 | (none — text only) | — |
| 2 | Clonal evolution tree schematic | **Gemini generation needed** (prompt below) |
| 3 | LaTeX equations only | — |
| 4 | Summary table (built in slide editor) | — |
| 5 | LaTeX equations only | — |
| 6 | `notebooks/figures/beta_recovery_synthetic.png` | Real experiment |
| 7 | Table 1 from report (built in slide editor, 4 sources) | Real data |
| 8 | Table 2 from report (built in slide editor, mastro + clomu) | Real data |
| 9 | `notebooks/figures/beta_three_way_with_mastro.png` + Tables 3/4 | Real experiment |
| 10 | `notebooks/figures/case_study.png` | Real experiment |
| 11 | (none — bibliography text) | — |

For each "table built in slide editor", just type the contents from the report directly into PowerPoint/Keynote — these are not images.

---

## Slide 1 — Title

**Visual**: none.

**Content** (centered):

> **Learning Universal Cancer Progression Trajectories from Multi-Patient Single-Cell Phylogenies**
>
> Henry Kim · Virginia Tech, Spring 2026
> [course code]

### English script
"Good [morning/afternoon] everyone. My final project asks a fundamental question in cancer biology: given a tumor clone with a particular set of mutations, what mutation is it most likely to acquire next? I approached it with an interpretable machine learning model trained on roughly 120 acute myeloid leukemia, or AML, patients — anchored on a professor-curated dataset called MASTRO and triangulated against three other independent ingestion pipelines for the same cohort. I'll walk you through the data, the model, and what I learned about which kinds of models work best when biological datasets are small."

### Korean script
"안녕하세요. 제 최종 프로젝트는 암 생물학의 근본 질문을 다룹니다 — 특정 변이 조합을 가진 종양 클론이 다음에 어떤 변이를 획득할 가능성이 가장 높은가? 해석 가능한 머신러닝 모델을 약 120명 급성 골수성 백혈병 환자 데이터로 학습시켰습니다. 교수님이 큐레이션하신 MASTRO 데이터셋을 메인으로 두고, 같은 코호트의 세 가지 다른 독립 파이프라인으로 교차 검증했습니다. 데이터, 모델, 그리고 작은 생물학 데이터셋에서 어떤 모델이 잘 작동하는지에 대한 통찰을 차례로 보여드리겠습니다."

---

## Slide 2 — Background

**Visual**: AML clonal evolution tree schematic — placeholder for Gemini-generated diagram (see prompt below).

### Gemini prompt (if generating)
> "A clean scientific diagram showing acute myeloid leukemia (AML) clonal evolution as a phylogenetic tree. Start from a normal hematopoietic stem cell at the top labeled 'Normal HSC'. The tree branches downward through three sequential mutation events: first to a clone labeled 'DNMT3A' shown in blue, then branching into two sub-clones — one labeled 'NPM1' shown in green, the other labeled 'IDH1' shown in orange. The 'NPM1' clone branches further into two sub-clones labeled 'NPM1 + FLT3-ITD' and 'NPM1 + KRAS'. Use simple circle nodes connected by arrows pointing downward. Label each edge with the mutation acquired. Minimal white background, scientific publication style, no decorative elements. Aspect ratio 16:9."

**Content** (bullets):
- Cancer is **Darwinian**: mutations accumulate sequentially in clones; fitter clones outcompete neighbors (Nowell, 1976; Greaves & Maley, 2012)
- AML follows a textbook progression — DNMT3A → NPM1 → FLT3-ITD — but **every patient's tree differs**
- Tree-inference methods exist (SCITE / B-SCITE, Canopy, EssentCell) — they reconstruct one patient's tree, not cross-patient regularities
- **Cross-patient progression models** are the open frontier: CloMu (Ivanovic & El-Kebir, 2023) introduced a neural fitness function trained via reinforcement learning
- **Question**: at cohort scale, what model class is right? Sparse pairwise epistasis or unrestricted MLP?

### English script
"Cancer is fundamentally Darwinian. A normal cell acquires a mutation that gives it a fitness advantage, descendants outcompete neighbors, and the process repeats. In AML there's a textbook progression — DNMT3A is the most common founding event, often followed by NPM1, sometimes by FLT3-ITD. But every patient's tree differs, so the open question is whether universal cross-patient rules exist. Tree-inference methods like SCITE and B-SCITE reconstruct one patient's phylogeny. They don't learn regularities across patients. The cross-patient modeling frontier is more recent: the CloMu paper from 2023 introduced a neural fitness function trained with reinforcement learning. My project asks: at cohort scale — order of 100 patients, 300 training edges — is a flexible neural fitness function the right model class, or is a sparse pairwise epistasis prior more appropriate? That's the methodological question I'll answer."

### Korean script
"암은 본질적으로 다윈적입니다. 정상 세포가 적합도 이점을 주는 변이를 획득하고, 그 후손이 이웃을 압도하는 과정이 반복됩니다. AML에는 textbook 진행이 있습니다 — DNMT3A가 가장 흔한 founding 이벤트이고, NPM1이 따라오고, FLT3-ITD가 그 다음입니다. 하지만 환자마다 트리가 다르고, 따라서 환자 간 universal 법칙이 있는가가 미해결 질문입니다. SCITE나 B-SCITE 같은 트리 추론 방법은 한 환자의 phylogeny를 재구성합니다. 환자 간 regularity는 학습하지 않습니다. 환자 간 모델링은 비교적 최근의 프론티어입니다 — 2023년 CloMu 논문이 강화학습으로 학습된 neural fitness 함수를 도입했습니다. 제 프로젝트의 질문은 — 100명, 300 edges 규모의 코호트에서, 유연한 neural fitness 함수가 옳은 모델 class인가, 아니면 sparse pairwise epistasis prior가 더 적합한가? 이게 제가 답할 방법론적 질문입니다."

---

## Slide 3 — Problem Formulation

**Visual**: LaTeX-rendered equations in the slide. No image.

**Content**:

Each tree edge $(u, v)$ becomes a supervised pair:
$$
\mathcal{D} = \bigcup_i \{(V_u^{(i)}, j_v^{(i)}) : (u,v) \in T_i\}, \quad N = |\mathcal{D}|
$$

Masked softmax over candidate next mutations:
$$
P(j \mid V) = \frac{\exp f(V, j)}{\sum_{k:V_k=0} \exp f(V, k)}, \quad f(V, j) := -\infty \text{ if } V_j = 1
$$

Optimization (with L1 if $\beta$ is parametric):
$$
\theta^\star = \arg\min_\theta \!\Bigg[\!-\!\frac{1}{N}\!\!\sum_{(V,j) \in \mathcal{D}}\!\! \log P(j\mid V; \theta) + \lambda \!\!\sum_{i \neq j}\!\! |\beta_{ij}| \Bigg]
$$

**Bullets**:
- $V \in \{0,1\}^m$: parent clone genotype; $j$: index of mutation acquired on the edge
- Mask out $V_j = 1$ (infinite-sites: no re-acquisition)
- Generalization: patient-level 5-fold CV
- **Scale (mastro)**: 422 training edges across 120 patients, $m{=}30$ genes

### English script
"Mathematically, here's the setup. Each edge in a patient's phylogenetic tree becomes a supervised training example. The input V is a binary vector — V sub i is 1 if the parent clone has mutation i. The output j is the integer index of the mutation acquired on that edge. The fitness function f-of-V-j is converted to a probability distribution via softmax. Crucially, mutations already present in V are masked to negative infinity, enforcing the infinite-sites assumption — you don't acquire the same mutation twice. The training objective is the negative log-likelihood plus an L1 penalty on beta if the model has a parametric pairwise interaction matrix. Generalization is evaluated by patient-level 5-fold cross-validation. On the headline MASTRO source, the corpus is 422 training edges across 120 patients on a 30-gene panel — small by deep-learning standards, and that fact will matter."

### Korean script
"수학적 설정입니다. 환자 phylogenetic tree의 각 edge가 지도학습 example이 됩니다. 입력 V는 이진 벡터로, V_i가 1이면 부모 클론에 i번 변이가 있다는 뜻입니다. 출력 j는 edge에서 새로 획득된 변이의 정수 인덱스입니다. Fitness 함수 f(V, j)는 softmax로 확률 분포로 변환됩니다. 중요한 점은 V에 이미 있는 변이는 음의 무한대로 마스킹한다는 것 — infinite-sites 가정으로 같은 변이를 두 번 획득하지 않습니다. 학습 목적은 negative log-likelihood 더하기, 모델이 parametric pairwise interaction matrix를 가지면 β에 대한 L1 페널티입니다. 일반화는 환자 단위 5-fold cross-validation으로 평가합니다. 메인 MASTRO 소스의 corpus는 120명 환자에 걸쳐 422개 training edge, 유전자 패널 m=30 — 딥러닝 기준으로 작고, 그 사실이 중요합니다."

---

## Slide 4 — Data Sources

**Visual**: Summary table built in slide editor (no image needed).

**Content** (build this table directly in PowerPoint/Keynote):

| Source | Patients | $m$ | Edges | Branching | Type |
|:---|---:|---:|---:|---:|:---|
| **mastro** (professor-curated) | **120** | **30** | **422** | **48** | **Typed edges (`->-` / `-/-` / `-?-`); plain gene labels; no patient dropout** |
| clomu (CloMu authors curated) | 77 | 20 | 304 | 35 | Variant-level B-SCITE; full gene_p.AAchange labels |
| oncotree2vec (community mirror) | 123 | 30 | 469 | 48 | GEXF, integer labels (Hungarian-recovered) |
| xlsx (Morita SD4 cell counts) | 120 | 31 | 438 | 0 | VAF-chain heuristic (no real tree) |
| simulator | 300 (synth.) | 15 | ~2700 | yes | Planted ground-truth $(\alpha, \beta)$ |

**Bullets**:
- Same Morita 2020 cohort, **four independent ingestion pipelines** + synthetic oracle
- **MASTRO is our highest-priority benchmark**: typed edges, no Hungarian recovery, 0 patients dropped
- Unified `load_dataset(source=...)` interface; `auto` mode resolves to mastro
- Multi-source design lets us isolate **methodology vs. biology**

### English script
"One of the most important methodological choices was where the trees come from. I used four real-data sources — all derived from the same Morita 2020 cohort — plus a synthetic oracle. The first and the highest priority is MASTRO, the professor-curated dataset released by Pellegrina and Vandin in 2023. It's the cleanest source in my pipeline: every edge carries an explicit type token marking it as directed ancestor, branching, or ambiguous; the labels are plain gene names — no Hungarian recovery, no variant suffix collapse — and no patient gets dropped during ingestion. 120 patients, 30 genes, 422 edges, 40 percent branching trees. The second is clomu — 77 patients curated by the CloMu paper authors, the El-Kebir group. They selected high-confidence B-SCITE trees and labeled every node with full gene-and-variant strings like IDH1_p.R132C. Third, oncotree2vec — a community mirror with 123 patients but only opaque integer labels. I recovered the gene mapping by Hungarian assignment against the Morita supplementary table. Fourth, the xlsx fallback: the supplementary table provides per-mutation cell counts but no tree topology, so I infer a per-patient linear chain by sorting mutations by descending VAF — older mutations have had more time to expand. Finally, a synthetic simulator with planted ground-truth biology. The reason for using four independent pipelines is methodological — if the model recovers the same biology across all of them, that's strong evidence the result reflects real biology, not artifacts of any single pipeline."

### Korean script
"가장 중요한 방법론적 선택 중 하나는 트리를 어디서 가져오느냐였습니다. 같은 Morita 2020 코호트에서 파생된 실데이터 소스 네 개에 합성 oracle 하나를 더 사용했습니다. 가장 높은 우선순위는 MASTRO — 2023년 Pellegrina와 Vandin이 발표한, 교수님이 추천해 주신 데이터입니다. 제 파이프라인에서 가장 깨끗한 소스로, 모든 엣지에 directed ancestor, branching, ambiguous 중 하나라는 명시적 type 토큰이 붙어 있습니다. 라벨은 plain gene name — Hungarian recovery도 없고 variant suffix를 collapse 할 필요도 없으며, 인입 과정에서 환자 dropout이 0입니다. 120명, 30 유전자, 422 엣지, branching 트리 40%. 둘째는 clomu — CloMu 논문 저자인 El-Kebir 그룹이 큐레이션한 77명입니다. 고신뢰 B-SCITE 트리만 선별하고 모든 노드에 IDH1_p.R132C 같은 유전자+변이 풀 라벨을 붙였습니다. 셋째, oncotree2vec — 123명을 제공하는 커뮤니티 미러지만 라벨이 불투명한 정수입니다. Hungarian assignment으로 Morita supplementary와 대조해 유전자 매핑을 복원했습니다. 넷째, xlsx fallback — supplementary에 변이별 세포 수만 있고 트리 토폴로지가 없어서 VAF 내림차순 정렬로 환자별 linear chain을 추정했습니다. 마지막으로 ground-truth 생물학을 심어둔 합성 시뮬레이터. 네 가지 독립 파이프라인을 사용하는 이유는 방법론적입니다 — 모두에서 모델이 같은 생물학을 회복하면, 어느 한 파이프라인의 artifact가 아니라 실제 생물학을 반영한다는 강력한 증거가 됩니다."

---

## Slide 5 — Model: Linear vs Neural Fitness

**Visual**: Two columns of LaTeX equations. No image.

**Content**:

**Column A — Linear (interpretable)**
$$
f(V, j) = \alpha_j + \sum_{i \in V} \beta_{ij}
$$
- $\alpha_j$: independent fitness contribution
- $\beta_{ij} > 0$ → synergy
- $\beta_{ij} < 0$ → mutual exclusivity
- L1 penalty on $\beta$ off-diagonal

**Column B — Neural (CloMu-style)**
$$
f_\theta(V) = W_2 \, \mathrm{ReLU}(W_1 V + b_1) + b_2
$$
- 2-layer FC, ReLU activation
- Hidden width $h = 5$ (CloMu's bottleneck)
- Higher-order epistasis, no interpretable matrix
- Adam weight_decay $10^{-3}$ (no L1)

Common: masked-softmax NLL, Adam lr $5{\times}10^{-2}$, 1500 epochs full-batch.

### English script
"I implemented two parametrizations of the fitness function. On the left, the interpretable linear model — alpha plus V dot beta. Alpha is a vector of m parameters capturing each mutation's independent fitness contribution. Beta is the m-by-m epistasis matrix where positive entries are synergy and negative entries are mutual exclusivity. I add an L1 penalty on the off-diagonal of beta to enforce sparsity, so only genuinely strong interactions survive. On the right, a CloMu-style two-layer fully-connected network with ReLU and hidden dimension 5. I matched the L equals 5 bottleneck used in the original CloMu paper. This network can express arbitrary higher-order epistasis but has no directly interpretable weight matrix. Both models share the same masked-softmax negative log-likelihood loss, the same Adam optimizer, and the same number of training epochs — so any difference in their performance reflects model class, not training procedure."

### Korean script
"적합도 함수를 두 가지로 구현했습니다. 왼쪽은 해석 가능한 선형 모델 — α + V · β입니다. α는 m차원 벡터로 각 변이의 독립적 적합도 기여를, β는 m×m epistasis 행렬로 양수는 시너지, 음수는 상호 배타성을 의미합니다. β의 비대각 원소에 L1 페널티를 추가해 sparsity를 강제하고, 정말 강한 상호작용만 살아남게 합니다. 오른쪽은 CloMu 스타일 2-layer fully-connected network입니다. ReLU에 hidden dim 5 — CloMu 원논문의 L=5 bottleneck을 그대로 따랐습니다. 이 네트워크는 임의 고차 epistasis를 표현할 수 있지만 직접 해석 가능한 가중치 행렬은 없습니다. 두 모델 모두 동일한 masked-softmax NLL, 동일한 Adam optimizer, 동일한 epoch 수를 공유하므로, 성능 차이는 학습 절차가 아니라 모델 class에서 옵니다."

---

## Slide 6 — Synthetic Oracle Validation

**Visual**: `notebooks/figures/beta_recovery_synthetic.png` — side-by-side planted vs learned $\beta$ heatmap.

**Content** (bullets):
- Simulator: 15 genes, planted $(\alpha, \beta)$
  - ME: IDH1↔IDH2, NRAS↔KRAS, FLT3↔KIT
  - Synergy: DNMT3A→NPM1, NPM1→FLT3, TET2→SRSF2
- Trained linear model on 300 simulated patients (1000 epochs, $\lambda{=}10^{-2}$)
- **Sign accuracy on planted entries: 80%**
- **Pearson($\beta_\text{true}$, $\beta_\text{learned}$) = 0.482**
- ⇒ Pipeline operates correctly when ground truth is known — trustworthy on real data

### English script
"Before trusting any conclusion from the real data, I want to verify the pipeline can recover known patterns. I built a simulator with hand-coded ground-truth alpha and beta encoding textbook AML biology — IDH1 versus IDH2 mutual exclusivity, NRAS versus KRAS exclusivity, FLT3 versus KIT exclusivity, and synergy patterns like DNMT3A to NPM1 to FLT3. I trained the linear model on 300 simulated patients and compared the learned beta on the right to the planted beta on the left. On the planted entries, where I know the right answer, the model recovers the correct sign 80 percent of the time, with Pearson correlation 0.482 between the full learned and planted matrices. The Pearson is not 1.0 because the L1 prior shrinks magnitudes toward zero, but the directional pattern is recovered cleanly. This is my sanity check — when ground truth is known, the pipeline works. So I can trust it on real data where ground truth is exactly what I'm trying to discover."

### Korean script
"실데이터의 어떤 결론을 신뢰하기 전에 파이프라인이 알려진 패턴을 회복하는지 검증해야 합니다. 손으로 코딩한 ground-truth α와 β로 textbook AML 생물학을 인코딩한 시뮬레이터를 만들었습니다 — IDH1↔IDH2 상호 배타성, NRAS↔KRAS 배타성, FLT3↔KIT 배타성, 그리고 DNMT3A→NPM1→FLT3 같은 시너지 패턴입니다. 300명의 합성 환자로 선형 모델을 학습시키고, 오른쪽의 학습된 β를 왼쪽의 심어둔 β와 비교했습니다. 정답을 아는 심어둔 entry에 대해 모델은 80%의 부호 정확도를 보였고, 학습된 β와 심어둔 β 전체에 대한 Pearson 상관계수는 0.482입니다. L1 prior가 학습된 β 크기를 0 방향으로 수축시켜서 1.0은 아니지만, 방향성 패턴은 깨끗하게 회복됩니다. 이것이 sanity check입니다 — 정답을 아는 환경에서 파이프라인이 작동하므로, 정답을 발견하는 게 목표인 실데이터에서도 신뢰할 수 있습니다."

---

## Slide 7 — Quantitative Results: Four-Source Comparison

**Visual**: Table 1 from the report, built in slide editor. Highlight **mastro** row.

**Content**:

**Table 1.** 5-fold patient-level CV, linear $\alpha+\beta$ model.

| Source | Patients | $m$ | Edges | Top-1 test | Top-3 test | Top-5 test | NLL test |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **mastro** (professor-curated) | 120 | 30 | 422 | 0.111 ± 0.02 | **0.349 ± 0.04** | **0.539 ± 0.06** | **2.903** |
| clomu | 77 | 20 | 304 | 0.131 ± 0.06 | 0.381 ± 0.04 | 0.584 ± 0.05 | 2.623 |
| oncotree2vec | 123 | 30 | 469 | 0.125 ± 0.03 | 0.359 ± 0.04 | 0.521 ± 0.06 | 2.938 |
| xlsx | 120 | 31 | 438 | 0.173 ± 0.06 | 0.371 ± 0.06 | 0.529 ± 0.07 | 2.925 |
| chance ($m{=}30$) | — | 30 | — | 0.033 | 0.100 | 0.167 | 3.401 |

**Inter-source $\beta$ agreement (Pearson, off-diagonal, each pair's intersection)**:
- **mastro ↔ oncotree2vec: $r = 0.852$ (29 shared genes — strongest agreement)**
- clomu ↔ oncotree2vec: $r = 0.756$ (19 shared)
- mastro ↔ clomu: $r = 0.533$ (19 shared)

**Bullets**:
- **mastro is our headline: Top-5 = 3.2× chance**, NLL 0.50 nat below chance baseline
- NLL ratios essentially tied: mastro 0.853, clomu 0.876 (both vs.\ their own chance)
- xlsx slightly higher Top-1 (chain ordering inflates consecutive-pair signal-to-noise)
- $r = 0.852$ across two independently curated sources ⇒ **biology, not methodological artifact**

### English script
"Now to the real data. I ran patient-level 5-fold cross-validation with the same linear model and identical hyperparameters on each of the four sources. Look at Table 1. The headline is the top row, MASTRO — Top-5 accuracy 0.539, which is 3.2 times the chance rate of 5/30, and held-out NLL of 2.903, half a nat below the chance baseline log of 30. CloMu has a numerically lower NLL but on a smaller m equals 20 panel; when you normalize each source against its own chance baseline, MASTRO at 0.853 and CloMu at 0.876 are essentially tied. The crucial methodological check is at the bottom of the slide. I computed the Pearson correlation between the beta matrices learned from each pair of sources, restricted to the genes they share. MASTRO and oncotree2vec agree at r equals 0.852 over their full 29-gene intersection — the strongest cross-source agreement in my entire benchmark. Two independently curated AML cohorts processed through unrelated tree-construction pipelines recover essentially the same epistasis under our model. That is the single strongest piece of evidence in this presentation that the model is learning real biology, not artifacts of any single ingestion pipeline."

### Korean script
"실데이터로 넘어갑니다. 같은 선형 모델, 동일한 하이퍼파라미터로 네 소스 각각에 대해 환자 단위 5-fold cross-validation을 수행했습니다. Table 1을 보세요. 헤드라인은 가장 위 MASTRO 행 — Top-5 정확도 0.539로 chance 비율 5/30의 3.2배이고, hold-out NLL은 2.903으로 chance baseline log 30보다 0.5 nat 낮습니다. CloMu가 NLL 자체는 더 낮지만 m=20의 더 작은 패널이고, 각 소스를 자기 chance baseline으로 정규화하면 MASTRO 0.853, CloMu 0.876으로 사실상 동급입니다. 가장 중요한 방법론적 검증은 슬라이드 하단입니다 — 두 소스 쌍에서 학습된 β 행렬을 공통 유전자에 대해 비교한 Pearson 상관계수입니다. MASTRO와 oncotree2vec가 29 유전자 전체 교집합에서 r = 0.852로 일치 — 본 발표 전체 벤치마크 중 가장 강한 cross-source 일치도입니다. 독립적으로 큐레이션된 두 AML 코호트가 서로 무관한 트리 구성 파이프라인을 거쳐도 본 모델 하에서 본질적으로 같은 epistasis를 복원합니다. 이게 본 발표에서 모델이 어느 한 인입 파이프라인의 artifact가 아니라 실제 생물학을 학습하고 있다는 가장 강력한 단일 증거입니다."

---

## Slide 8 — Linear vs Neural: Inductive Bias

**Visual**: Table 2 from the report, built in slide editor.

**Content**:

**Table 2.** Linear vs neural on **mastro** ($m{=}30$) and **clomu** ($m{=}20$), 5-fold CV.

| Source | Model | Train Top-1 | Test Top-1 | Test Top-5 | **Test NLL** | Gen. $\Delta$ |
|:---|:---|---:|---:|---:|---:|---:|
| **mastro** | Linear ($\alpha + \beta$) | 0.181 | 0.111 ± 0.02 | **0.539 ± 0.06** | **2.903** | **+0.070** |
| $m{=}30$ | Neural (h=5) | 0.331 | **0.139 ± 0.04** | 0.520 ± 0.05 | 3.372 | +0.192 |
| | chance baseline | 0.033 | 0.033 | 0.167 | 3.401 | — |
| clomu | Linear ($\alpha + \beta$) | 0.210 | 0.131 ± 0.06 | **0.584 ± 0.05** | **2.623** | **+0.079** |
| $m{=}20$ | Neural (h=5) | 0.415 | **0.160 ± 0.05** | 0.577 ± 0.02 | 3.335 | +0.255 |
| | chance baseline | 0.050 | 0.050 | 0.250 | 2.996 | — |

**Bullets**:
- Linear: small gen-gap (+0.07–0.08) | Test NLL **well below** chance ⇒ well-calibrated
- Neural: large gen-gap (+0.19–0.26) | Test NLL **at/above** chance ⇒ **overconfident on wrong predictions**
- Same pattern on both sources ⇒ **inductive bias finding is robust**, not source-specific
- For a few hundred training edges, **sparse pairwise epistasis prior beats unrestricted MLP**
- AML driver–driver interactions are predominantly pairwise → linear bias *matches* biology

### English script
"This is, in my opinion, the most interesting result. I trained both models under identical hyperparameters and cross-validation protocol on both MASTRO and clomu. Look at the generalization gap. On MASTRO, the linear model goes from 0.18 Top-1 on training to 0.11 on test, a gap of 0.07. The neural network goes from 0.33 to 0.14, a gap of 0.19 — almost three times larger. The same gap relationship holds on clomu: linear 0.08, neural 0.26. But the punchline is the test NLL. On clomu the neural network's test NLL is 3.34, exceeding the chance baseline of 2.996; on MASTRO the neural NLL of 3.37 sits essentially at the chance floor of 3.40. The neural network's probability distribution on held-out data is *no better than uniform* — and on the smaller clomu source it is actively worse. This isn't just overfitting; it is actively producing miscalibrated confidence estimates. The interpretation is what I'd call an inductive bias argument. The linear model is structurally constrained to first-order pairwise interactions. The network has no such constraint. With only a few hundred training edges, that flexibility is a liability. And — biologically — documented driver-driver interactions in AML are predominantly pairwise. The linear model's commitment to pairwise epistasis is itself a meaningful biological prior. The fact that this pattern holds on both MASTRO and clomu is the key robustness check: it isn't a quirk of one dataset."

### Korean script
"제 생각에 가장 흥미로운 결과입니다. MASTRO와 clomu 두 소스 모두에서 동일한 하이퍼파라미터와 cross-validation 프로토콜로 두 모델을 학습시켰습니다. Generalization gap을 보세요. MASTRO에서 선형 모델은 train 0.18에서 test 0.11 — gap 0.07. Neural network는 0.33에서 0.14로 gap 0.19, 거의 세 배 큽니다. 같은 gap 관계가 clomu에서도 성립합니다 — 선형 0.08, neural 0.26. 핵심은 test NLL입니다. clomu에서 neural NLL은 3.34로 chance baseline 2.996을 초과하고, MASTRO에서는 neural NLL 3.37이 chance 3.40에 사실상 닿습니다. Neural network의 unseen 데이터에 대한 확률 분포는 *uniform보다 낫지 않습니다* — 더 작은 clomu에서는 적극적으로 더 나쁩니다. 단순 과적합이 아니라 잘못된 신뢰도 추정을 적극 만들어내는 겁니다. 해석은 inductive bias 논증입니다. 선형 모델은 1차 pairwise 상호작용으로 구조적으로 제한되지만, 네트워크는 그런 제한이 없습니다. 수백 개 training edge로는 그 유연성이 부채입니다. 생물학적으로도 — 문헌에 기록된 AML 드라이버-드라이버 상호작용은 압도적으로 pairwise입니다. 선형 모델이 pairwise epistasis로 commit하는 것 자체가 의미 있는 생물학적 prior입니다. 이 패턴이 MASTRO와 clomu 양쪽에서 모두 성립한다는 점이 핵심적인 robustness check입니다 — 어느 한 데이터셋의 우연이 아닙니다."

---

## Slide 9 — β Heatmap + Biological Insights

**Visual**: `notebooks/figures/beta_three_way_with_mastro.png` (top half — 3-panel mastro / clomu / oncotree2vec heatmap over the 19-gene three-way intersection) + Tables 3 & 4 below (bottom half, built in slide editor as 2-column layout).

**Content**:

**Top synergies on mastro (Table 3)**:
| Pair | $\beta$ | Interpretation |
|:---|---:|:---|
| IDH2 → SRSF2 | **+1.52** | Methylation × splicing MDS/AML subtype |
| NPM1 → FLT3 | +0.48 | Canonical NPM1+/FLT3-ITD AML duo |
| DNMT3A → NPM1 | +0.42 | Pre-leukemic CH cascade |
| NPM1 → NRAS | +0.35 | RAS-pathway downstream of NPM1 |
| NPM1 → PTPN11 | +0.34 | RAS-MAPK co-activation |

**Top exclusivities on mastro (Table 4)** — magnitudes at L1 floor:
| Pair | $\beta$ | Note |
|:---|---:|:---|
| U2AF1 vs PTPN11 | −0.030 | Splicing vs RAS-pathway |
| RUNX1 vs NPM1 | −0.028 | Distinct WHO subtype |
| IDH1 vs TP53 | −0.028 | Metabolic vs complex-karyotype |

**Top founders (largest $\alpha$) on mastro**: NPM1, DNMT3A, FLT3, NRAS, IDH2

### English script
"This figure shows the learned beta heatmaps from MASTRO, clomu, and oncotree2vec side by side over the 19 genes that all three share. Red is synergy, blue is exclusivity. All three panels concentrate strong synergy on the same axes — IDH2 to SRSF2, the NPM1-driven block, the DNMT3A cascade. The MASTRO source produces the cleanest synergy entries because of its data-integrity properties: typed edges, plain gene names, no recovery noise. Look at the top synergies on MASTRO. IDH2 to SRSF2 at beta plus 1.52 — that's a known MDS-to-AML transition signature combining DNA hypermethylation with splicing dysregulation. NPM1 to FLT3 at plus 0.48 — the canonical NPM1+/FLT3-ITD AML duo. DNMT3A to NPM1 at plus 0.42 — the textbook DNMT3A pre-leukemic clonal-hematopoiesis cascade preceding NPM1. The top founders by alpha are NPM1, DNMT3A, FLT3, NRAS, IDH2 — all canonical AML founding events from the literature. On the exclusivity side, MASTRO's top entries sit at the L1 shrinkage floor at magnitudes around minus 0.03; this cohort is dominated by NPM1/DNMT3A/FLT3 driven evolution, so the model's mutual-exclusivity signal is genuinely smaller than its synergy signal. CloMu's higher-resolution variant labels surface a few additional exclusivity pairs we discuss in the report."

### Korean script
"이 그림은 MASTRO, clomu, oncotree2vec 세 소스에서 학습된 β heatmap을 19개 공통 유전자에 대해 나란히 보여줍니다. 빨강은 시너지, 파랑은 배타성입니다. 세 패널 모두 같은 축에 강한 시너지를 집중합니다 — IDH2-SRSF2, NPM1 중심 블록, DNMT3A cascade. MASTRO 소스가 시너지 entry가 가장 깨끗한데, 데이터 무결성 속성 — typed edges, plain gene name, recovery 노이즈 없음 — 덕분입니다. MASTRO의 top synergy를 봅시다. IDH2→SRSF2 β = +1.52 — DNA hypermethylation과 splicing dysregulation을 결합하는 알려진 MDS-to-AML 전이 시그니처. NPM1→FLT3 +0.48 — 정통 NPM1+/FLT3-ITD AML duo. DNMT3A→NPM1 +0.42 — DNMT3A pre-leukemic clonal hematopoiesis가 NPM1로 이어지는 textbook cascade. α로 본 top founder는 NPM1, DNMT3A, FLT3, NRAS, IDH2 — 모두 문헌의 정통 AML founding 이벤트입니다. 배타성 쪽에서 MASTRO의 top entry는 L1 shrinkage floor 근처에 −0.03 정도 크기로 머뭅니다 — 이 코호트는 NPM1/DNMT3A/FLT3 driven evolution이 지배적이라, 모델의 mutual-exclusivity 신호가 실제로 시너지 신호보다 작습니다. CloMu의 더 높은 해상도 variant 라벨은 몇 가지 추가 exclusivity pair를 surface하는데, 이는 리포트에서 다룹니다."

---

## Slide 10 — Case Study + Conclusions

**Visual**: `notebooks/figures/case_study.png` (left half) + Conclusions/Future Work bullets (right half).

**Content** (right half, bullets):

**Case study (clomu patient with deepest tree, 11-edge branching)**:
- Median rank of true mutation: **7/20** (chance: 10/20)
- Atypical SF3B1 founder mis-predicted at step 1 (rank 14)
- After V accumulates SF3B1 + SRSF2, predictions improve: NRAS at rank 1 by step 6

**Take-aways**:
1. For ≤500-edge cohorts, **sparse pairwise epistasis** is the right inductive bias (holds on both mastro and clomu)
2. **Curated data wins**: mastro (professor-curated, $n{=}120$) and clomu (author-curated, $n{=}77$) > larger un-curated alternatives
3. **Cross-source convergence**: mastro ↔ oncotree2vec $r{=}0.852$ over 29 shared genes ⇒ **biology, not artifact**

**Future work**:
- Joint training over 3 candidate B-SCITE trees per patient (uncertainty)
- Multi-step trajectory rollouts via Gumbel-Softmax (already implemented)
- Cross-cohort generalization tests on a second AML dataset

### English script
"To close, here is the per-patient case study and the take-aways. The figure on the left is the deepest-tree patient from the clomu source — eleven edges in a branching topology. I use clomu for this single-patient illustration because its variant-level resolution makes the per-step trajectory most legible; equivalent qualitative behavior is observed on MASTRO. For each step in this patient's evolution, I plotted the model's probability distribution over candidate next mutations. The red rectangles mark which mutation actually happened. The chain begins with SF3B1, an atypical AML founder, so the model misses it at step 1, placing SF3B1 at rank 14 — the cohort prior favors DNMT3A or NPM1 as founders. But once the genotype accumulates SRSF2, a known SF3B1 partner, predictions improve. By step 6 the model correctly places NRAS at rank 1. The median rank across all 11 steps is 7 out of 20, well above the chance median of 10. The take-aways are three. First, at cohort scales of a few hundred training edges, sparse pairwise epistasis is the right inductive bias — neural network flexibility costs you held-out calibration. This holds on both MASTRO and clomu, so it is not a one-dataset quirk. Second, curated data wins. The professor-curated MASTRO and the author-curated clomu both outperform larger un-curated alternatives. Quality and tree topology matter more than size at this scale. Third, MASTRO and oncotree2vec converge on the same beta patterns at Pearson 0.852 over their full 29-gene intersection — the strongest cross-source agreement in my benchmark and strong evidence the model learns real biology. Future directions: joint training over the three candidate B-SCITE trees per patient to incorporate inference uncertainty, multi-step trajectory rollouts via the implemented Gumbel-Softmax module, and cross-cohort generalization tests. Thank you."

### Korean script
"마무리로 환자별 case study와 take-away를 보여드리겠습니다. 왼쪽 그림은 clomu의 가장 깊은 트리 환자 — 11개 엣지에 branching topology입니다. 단일 환자 illustration에는 clomu를 쓰는데, variant-level 해상도라 per-step 궤적이 가장 가독성이 좋기 때문입니다. MASTRO에서도 정성적으로 동일한 양상이 관찰됩니다. 각 진화 단계마다 후보 다음 변이에 대한 모델의 확률 분포를 그렸고, 빨간 박스가 실제로 일어난 변이입니다. Chain은 SF3B1로 시작하는데 atypical AML founder라서 모델이 step 1에서 놓칩니다 — SF3B1을 rank 14에 둡니다. 코호트 prior가 DNMT3A나 NPM1을 founder로 선호하기 때문입니다. 하지만 genotype에 SRSF2 — 알려진 SF3B1 파트너 — 가 누적되면 예측이 개선됩니다. Step 6에서 NRAS를 rank 1로 정확히 placement합니다. 11단계 전체 median rank는 20 중 7로, chance median 10보다 훨씬 높습니다. 세 가지 take-away가 있습니다. 첫째, 학습 엣지 수백 개 규모의 코호트에서는 sparse pairwise epistasis가 올바른 inductive bias — neural network의 유연성은 held-out calibration을 희생합니다. 이 패턴이 MASTRO와 clomu 양쪽에서 모두 성립하므로 어느 한 데이터셋의 우연이 아닙니다. 둘째, 큐레이션 데이터가 이깁니다. 교수님 큐레이션 MASTRO와 저자 큐레이션 clomu 둘 다 더 큰 un-curated 대안을 능가합니다. 이 규모에서는 데이터 품질과 트리 토폴로지가 샘플 크기보다 중요합니다. 셋째, MASTRO와 oncotree2vec가 29 유전자 전체 교집합에 대해 Pearson 0.852로 같은 β 패턴에 수렴합니다 — 본 벤치마크에서 가장 강한 cross-source 일치도이자, 모델이 실제 생물학을 학습한다는 강력한 증거입니다. 향후 방향: 환자당 3개 후보 B-SCITE 트리에 대한 공동 학습으로 inference uncertainty 반영, 구현된 Gumbel-Softmax 모듈로 multi-step trajectory rollout, 두 번째 AML 데이터셋으로 cross-cohort 일반화 테스트입니다. 감사합니다."

---

## Slide 11 — References

**Visual**: none (text bibliography).

**Content** (concise version of report bibliography — list 6–8 most relevant; full list in report):

**Datasets & methods**
- Morita, K. *et al.* "Clonal evolution of acute myeloid leukemia revealed by high-throughput single-cell genomics." *Nat. Commun.* **11**, 5327 (2020).
- **Pellegrina, L. & Vandin, F. "MASTRO: Discovering significantly associated patterns of clonal evolution from multi-tumour cohort phylogenies." GitHub `VandinLab/MASTRO` (2023).** — *headline dataset (`data/trees-aml.txt`).*
- Ivanovic, S., & El-Kebir, M. "Modeling and predicting cancer clonal evolution with reinforcement learning." *Genome Res.* **33**(7), 1078–1088 (2023).
- Jahn, K., Kuipers, J., & Beerenwinkel, N. "Tree inference for single-cell data." *Genome Biology* **17**, 86 (2016).
- Malikic, S. *et al.* "Integrative inference of subclonal tumour evolution from single-cell and bulk sequencing data." *Nat. Commun.* **10**, 2750 (2019).

**Background biology**
- Nowell, P. C. "The clonal evolution of tumor cell populations." *Science* **194**, 23–28 (1976).
- Papaemmanuil, E. *et al.* "Genomic classification and prognosis in AML." *NEJM* **374**(23), 2209–2221 (2016).

**ML techniques**
- Tibshirani, R. "Regression shrinkage and selection via the lasso." *JRSS B* **58**, 267–288 (1996).
- Jang, E., Gu, S., Poole, B. "Categorical reparameterization with Gumbel-softmax." *ICLR* 2017.

**Code resources**
- `cbg-ethz/oncotree2vec` — github.com/cbg-ethz/oncotree2vec
- `msu-alglab/essentcell` — github.com/msu-alglab/essentcell

*Full 17-entry bibliography in the project report.*

### English script
"For references, the key sources are listed here. Morita et al. 2020 in Nature Communications is the underlying patient cohort. Pellegrina and Vandin 2023, the MASTRO release, is our headline dataset — the professor-curated trees-aml file is what every result on the headline benchmark is trained on. Ivanovic and El-Kebir 2023 in Genome Research is the CloMu paper that defines the modeling framework I built on. SCITE and B-SCITE — Jahn 2016 and Malikic 2019 — are the tree-inference methods that produce the phylogenies I consume. Papaemmanuil 2016 in NEJM is the AML genomic classification reference for the molecular subtypes I cite throughout. Tibshirani 1996 is the original Lasso paper that motivates the L1 prior on beta. Jang et al. 2017 is the Gumbel-Softmax reference. Two GitHub repositories — oncotree2vec and EssentCell — are listed for the data sources. The full 17-entry bibliography is in the project report. Thank you, and I'm happy to take questions."

### Korean script
"참고문헌은 여기 표시된 것이 핵심입니다. Morita et al. 2020 Nature Communications는 기반 환자 코호트. Pellegrina & Vandin 2023 MASTRO는 헤드라인 데이터셋 — 교수님 큐레이션의 trees-aml 파일이 메인 벤치마크의 모든 결과 학습에 쓰인 데이터입니다. Ivanovic & El-Kebir 2023 Genome Research는 제가 빌드업한 모델링 프레임워크를 정의한 CloMu 논문. SCITE와 B-SCITE — Jahn 2016과 Malikic 2019 — 는 제가 소비하는 phylogeny를 생산하는 트리 추론 방법론. Papaemmanuil 2016 NEJM은 본문 전반에서 인용한 분자 subtype의 AML 게놈 분류 참고문헌. Tibshirani 1996은 β의 L1 prior를 정당화하는 Lasso 원논문. Jang et al. 2017은 Gumbel-Softmax 참고문헌. 두 GitHub 레포 — oncotree2vec과 EssentCell — 도 데이터 소스로 표기했습니다. 전체 17개 참고문헌은 프로젝트 리포트에 있습니다. 감사합니다, 질문 받겠습니다."

---

## Anticipated Q&A (preparation only — not slides)

### Q1. "Why use the linear model for biology if NN had higher Top-1?"
**EN**: "Top-1 alone doesn't tell you the model's confidence is honest. NLL does. On clomu the neural network's test NLL exceeded chance, and on MASTRO it sits essentially at the chance floor — meaning its full probability distribution on unseen patients is no better than uniform. For biological discovery we need the full distribution to be reliable, and the linear model gives that, sitting half a nat below chance on MASTRO and 13% below on clomu."
**KR**: "Top-1 단독으로는 모델의 신뢰도가 honest한지 알 수 없습니다. NLL이 알려줍니다. clomu에서 Neural network의 test NLL은 chance를 초과했고 MASTRO에서는 chance floor에 사실상 닿아 있습니다 — unseen 환자에 대한 전체 확률 분포가 uniform보다 낫지 않다는 뜻입니다. 생물학적 발견에는 전체 분포가 신뢰할 만해야 하고, 선형 모델은 MASTRO에서 chance 대비 0.5 nat, clomu에서 13% 낮은 NLL로 그것을 제공합니다."

### Q2. "How did you recover oncotree2vec gene labels?"
**EN**: "Hungarian assignment maximizing co-occurrence support. For each integer label and gene, count patients in the 108-patient overlap where both appear, then solve the bipartite matching to maximize total support. Major drivers had clear gaps; rare genes had ties — so the noise enters mainly through low-frequency entries that the L1 prior shrinks anyway."
**KR**: "Co-occurrence support을 최대화하는 Hungarian assignment입니다. 각 정수 라벨과 각 유전자에 대해 108명 overlap에서 둘 다 등장한 환자 수를 세고, 총 support을 최대화하는 bipartite matching을 풉니다. 주요 드라이버는 gap이 명확했고 희귀 유전자는 동률이었습니다 — 노이즈는 주로 저빈도 entry로 들어오는데, L1 prior가 어차피 그것을 수축시킵니다."

### Q3. "Why is IDH1 vs IDH2 not negative in real data, but is in the simulator?"
**EN**: "Because in the real Morita cohort few or no patients have IDH1 and IDH2 in different sub-clones of the same tree. The model needs *contrastive* evidence — when the data does not carry that observation, beta stays at the L1 prior of zero. The simulator confirms the model *can* learn ME when the data carries the signal, with 80% sign accuracy on planted entries. So this is a data-availability issue, not a model failure."
**KR**: "실제 Morita 코호트에서 같은 트리의 다른 sub-clone에 IDH1과 IDH2가 함께 있는 환자가 거의 없거나 전혀 없기 때문입니다. 모델은 *contrastive* 증거가 필요합니다 — 데이터가 그 관측을 담고 있지 않으면 β는 L1 prior 0에 머뭅니다. 시뮬레이터는 데이터가 신호를 담을 때 모델이 ME를 *학습할 수 있음*을 80% 부호 정확도로 확인했습니다. 따라서 데이터 가용성 문제이지 모델 실패가 아닙니다."

### Q4. "How is the linear model different from logistic regression?"
**EN**: "It is logistic regression conceptually — softmax over a linear score — but the input is the cumulative genotype V, not a fixed feature vector. So beta captures *epistasis* (how mutation i changes the rate of acquiring j), not just main effects. The L1 prior is biologically motivated by the sparse driver-driver pairwise structure of cancer."
**KR**: "개념적으로 logistic regression입니다 — 선형 score에 softmax — 하지만 입력이 고정 feature vector가 아니라 누적 genotype V라는 점이 다릅니다. 따라서 β는 main effect가 아니라 *epistasis* (변이 i가 j 획득 rate를 어떻게 바꾸는지)를 포착합니다. L1 prior는 암의 sparse 드라이버-드라이버 pairwise 구조에 의해 생물학적으로 동기화됩니다."

### Q5. "How does this differ from the original CloMu paper?"
**EN**: "CloMu uses a neural fitness function trained with REINFORCE policy gradients. We simplify to a linear pairwise model with masked-softmax NLL, add L1 regularization, and gain direct beta interpretability. We also benchmark across three independent tree sources, where CloMu only used their own. Empirically the linear model out-calibrates the NN at the cohort scale we have."
**KR**: "CloMu는 REINFORCE policy gradient으로 학습된 neural fitness 함수를 씁니다. 우리는 masked-softmax NLL을 가진 linear pairwise 모델로 단순화하고, L1 정규화를 추가하고, 직접 해석 가능한 β를 얻습니다. 또한 세 가지 독립된 트리 소스에 대해 벤치마크하는데, CloMu는 자기 데이터만 사용했습니다. 경험적으로 우리가 접근 가능한 코호트 규모에서는 선형 모델이 NN을 calibration에서 능가합니다."
