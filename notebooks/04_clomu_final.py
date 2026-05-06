# %% [markdown]
# # Final benchmark on the clomu source — Linear vs Neural, biology, case study
#
# 1. 5-fold CV: Linear (alpha+beta) and Neural (2-FC + ReLU, h=5) on `source="clomu"`.
# 2. Top-5 synergy / top-5 mutual-exclusivity pairs from the learned beta matrix.
# 3. Per-patient case study: actual evolution path vs model's per-step predictions.

# %%
import sys
from collections import deque
from pathlib import Path

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
sys.path.insert(0, str(HERE.parent))
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

import numpy as np
import seaborn as sns
import torch
import matplotlib.pyplot as plt

from data import load_dataset
from utils import trees_to_edge_pairs
from models import (
    FitnessModel,
    NeuralFitnessModel,
    cross_validate,
    evaluate_model,
    supervised_loss,
)

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)

N_EPOCHS = 1500
LR = 5e-2
LAM_L1 = 1e-2
WEIGHT_DECAY_NN = 1e-3
HIDDEN_NN = 5


def train_full(model, batch, lam_l1=LAM_L1, n_epochs=N_EPOCHS, lr=LR, weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss, _, _ = supervised_loss(model, batch.V, batch.j, lam_l1=lam_l1)
        loss.backward(); opt.step()
    return model


# %% [markdown]
# ## 1. Load clomu source

# %%
trees, gene_names, _ = load_dataset(source="clomu")
m = len(gene_names)
batch = trees_to_edge_pairs(trees, n_mutations=m)
print(f"clomu: {len(trees)} patients / {m} genes / {len(batch)} edges")
print(f"chance Top-1 = 1/{m} = {1/m:.3f}, log(m) = {np.log(m):.3f}")


# %% [markdown]
# ## 2. Final 5-fold CV — Linear vs Neural

# %%
cv_lin = cross_validate(
    trees, n_mutations=m,
    model_factory=lambda: FitnessModel(m),
    n_folds=5, n_epochs=N_EPOCHS, lr=LR, lam_l1=LAM_L1,
    weight_decay=0.0, seed=SEED, model_name="linear",
)
cv_nn = cross_validate(
    trees, n_mutations=m,
    model_factory=lambda: NeuralFitnessModel(m, hidden_dim=HIDDEN_NN),
    n_folds=5, n_epochs=N_EPOCHS, lr=LR, lam_l1=0.0,
    weight_decay=WEIGHT_DECAY_NN, seed=SEED, model_name="neural",
)

S_lin = cv_lin.summary()
S_nn = cv_nn.summary()

print("\n" + "=" * 92)
print(f"FINAL BENCHMARK — clomu (m={m}, n_edges={len(batch)}, 5-fold CV, seed={SEED})")
print("=" * 92)
print(f"{'Model':<24}{'Top-1 train':>14}{'Top-3 train':>14}{'Top-5 train':>14}"
      f"{'Top-1 test':>14}{'Top-3 test':>14}{'Top-5 test':>14}{'NLL test':>10}")
print("-" * 92)
for name, S in [("Linear (alpha + beta)", S_lin), ("Neural (2-FC + ReLU, h=5)", S_nn)]:
    print(f"{name:<24}"
          f"{S['train_top1_mean']:>10.3f}±{S['train_top1_std']:.2f}"
          f"{S['train_top3_mean']:>10.3f}±{S['train_top3_std']:.2f}"
          f"{S['train_top5_mean']:>10.3f}±{S['train_top5_std']:.2f}"
          f"{S['test_top1_mean']:>10.3f}±{S['test_top1_std']:.2f}"
          f"{S['test_top3_mean']:>10.3f}±{S['test_top3_std']:.2f}"
          f"{S['test_top5_mean']:>10.3f}±{S['test_top5_std']:.2f}"
          f"{S['test_nll_mean']:>10.3f}")
print(f"{'chance baseline':<24}{1/m:>10.3f}{'':>5}{3/m:>10.3f}{'':>5}{5/m:>10.3f}{'':>5}"
      f"{1/m:>10.3f}{'':>5}{3/m:>10.3f}{'':>5}{5/m:>10.3f}{'':>5}{np.log(m):>10.3f}")
print("-" * 92)
print(f"{'Generalization Δ (Top-1)':<32}"
      f"Linear={S_lin['train_top1_mean']-S_lin['test_top1_mean']:+.3f}      "
      f"Neural={S_nn['train_top1_mean']-S_nn['test_top1_mean']:+.3f}")
print("=" * 92)


# %% [markdown]
# ## 3. Train linear on full data + biological insights

# %%
torch.manual_seed(SEED)
linear_full = train_full(FitnessModel(m), batch)
beta = linear_full.beta_eff.detach().cpu().numpy()
alpha = linear_full.alpha.detach().cpu().numpy()

# Top synergy / exclusivity pairs (off-diagonal only)
flat = []
for i in range(m):
    for j in range(m):
        if i != j and abs(beta[i, j]) > 1e-3:
            flat.append((gene_names[i], gene_names[j], float(beta[i, j])))

print("\n=== Top 5 SYNERGY (positive beta, having i -> gain j is more likely) ===")
for i_gene, j_gene, w in sorted(flat, key=lambda x: -x[2])[:5]:
    print(f"  having {i_gene:>10} -> gain {j_gene:<10}   beta = {w:+.3f}")

print("\n=== Top 5 MUTUAL EXCLUSIVITY / antagonism (negative beta) ===")
for i_gene, j_gene, w in sorted(flat, key=lambda x: x[2])[:5]:
    print(f"  having {i_gene:>10} -> gain {j_gene:<10}   beta = {w:+.3f}")

print("\n=== Top 5 founding mutations by alpha (P(j | V=empty)) ===")
for idx in np.argsort(alpha)[::-1][:5]:
    print(f"  {gene_names[idx]:<12}  alpha = {alpha[idx]:+.3f}")


# %% [markdown]
# ## 4. Case study — one patient's actual evolution vs model's per-step predictions

# %%
def linearize_tree(T, m):
    """BFS-walk a tree from root, emit (V_parent, j, depth) tuples for each edge."""
    root = next(n for n in T.nodes() if T.in_degree(n) == 0)
    out = []
    queue = deque([(root, np.zeros(m, dtype=np.int8), 0)])
    while queue:
        u, V_u, depth = queue.popleft()
        for v in T.successors(u):
            j = T.edges[u, v]["mutation"]
            out.append((V_u.copy(), int(j), depth + 1))
            V_v = V_u.copy(); V_v[j] = 1
            queue.append((v, V_v, depth + 1))
    return out


# Pick the longest-chain patient as the case study
case_idx = max(range(len(trees)), key=lambda i: trees[i].number_of_edges())
T_case = trees[case_idx]
patient_idx = T_case.graph.get("patient_idx", case_idx)
edges_in_order = linearize_tree(T_case, m)
print(f"\nCase-study patient: tree #{case_idx} (clomu patient_idx={patient_idx})")
print(f"  {T_case.number_of_nodes()} clones, {T_case.number_of_edges()} edges, "
      f"branching={any(T_case.out_degree(n)>1 for n in T_case.nodes())}")

# Per-step prediction
prob_matrix = np.zeros((len(edges_in_order), m))
actual_idx = []
ranks = []
linear_full.eval()
for k, (V, j, _depth) in enumerate(edges_in_order):
    with torch.no_grad():
        logp = linear_full.log_prob_next(torch.tensor(V, dtype=torch.float32).unsqueeze(0)).squeeze(0)
    p = torch.exp(logp).cpu().numpy()
    prob_matrix[k] = p
    actual_idx.append(j)
    rank = int((p > p[j]).sum()) + 1  # 1 = top
    ranks.append(rank)

print("\nPer-step predictions:")
print(f"  {'step':>4}  {'V_parent':<35}  {'actual':<12}  {'rank':>5}  top-5")
for k, ((V, j, _depth), r) in enumerate(zip(edges_in_order, ranks)):
    parent_genes = ",".join(gene_names[i] for i, b in enumerate(V) if b)
    if not parent_genes:
        parent_genes = "(empty)"
    top5 = np.argsort(prob_matrix[k])[::-1][:5]
    top5_str = ", ".join(f"{gene_names[i]}({prob_matrix[k][i]:.2f})" for i in top5)
    print(f"  {k+1:>4}  {parent_genes:<35}  {gene_names[j]:<12}  {r:>5}  {top5_str}")

# Visualization
n_edges = len(edges_in_order)
fig, ax = plt.subplots(figsize=(14, max(4, 0.45 * n_edges + 1)))
sns.heatmap(
    prob_matrix, xticklabels=gene_names,
    yticklabels=[f"step {k+1}: gain {gene_names[j]}" for k, (V, j, d) in enumerate(edges_in_order)],
    cmap="Greens", ax=ax, cbar_kws={"label": "P(j | V)"},
    linewidths=0.3, linecolor="white",
)
# Mark actual gene
for k, j in enumerate(actual_idx):
    rect = plt.Rectangle((j, k), 1, 1, fill=False, edgecolor="red", linewidth=2.5)
    ax.add_patch(rect)
ax.set_title(
    f"Case study — patient tree #{case_idx} ({n_edges} edges, "
    f"mean rank of true next mutation = {np.mean(ranks):.2f}/{m})"
)
ax.set_xlabel("candidate next mutation j")
ax.set_ylabel("evolution step")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
fig.savefig(FIG_DIR / "case_study.png", dpi=140, bbox_inches="tight")
print(f"\nSaved {FIG_DIR / 'case_study.png'}")

# Aggregate stats
in_top1 = sum(r == 1 for r in ranks)
in_top3 = sum(r <= 3 for r in ranks)
in_top5 = sum(r <= 5 for r in ranks)
print(f"\nCase-study aggregate (this patient): "
      f"Top-1: {in_top1}/{n_edges}={in_top1/n_edges:.2f}  "
      f"Top-3: {in_top3}/{n_edges}={in_top3/n_edges:.2f}  "
      f"Top-5: {in_top5}/{n_edges}={in_top5/n_edges:.2f}  "
      f"mean rank: {np.mean(ranks):.2f}")
