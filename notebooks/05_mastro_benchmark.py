# %% [markdown]
# # Final benchmark on the MASTRO professor-curated cohort
#
# 1. 5-fold CV: Linear (alpha + beta) and Neural (2-FC + ReLU, h=5) on `source="mastro"`.
# 2. Cross-source beta agreement: Pearson r on the gene intersection between
#    mastro <-> clomu, mastro <-> oncotree2vec, clomu <-> oncotree2vec.
# 3. Top-5 synergy / mutual-exclusivity pairs on the mastro-trained beta.

# %%
import sys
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
from scipy.stats import pearsonr

from data import load_dataset
from utils import trees_to_edge_pairs
from models import (
    FitnessModel,
    NeuralFitnessModel,
    cross_validate,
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
# ## 1. Load all three real-data sources

# %%
trees_m, genes_m, _ = load_dataset(source="mastro")
trees_c, genes_c, _ = load_dataset(source="clomu")
trees_o, genes_o, _ = load_dataset(source="oncotree2vec")

batch_m = trees_to_edge_pairs(trees_m, n_mutations=len(genes_m))
batch_c = trees_to_edge_pairs(trees_c, n_mutations=len(genes_c))
batch_o = trees_to_edge_pairs(trees_o, n_mutations=len(genes_o))

print(f"mastro       : {len(trees_m):3d} patients / {len(genes_m):2d} genes / {len(batch_m):4d} edges")
print(f"clomu        : {len(trees_c):3d} patients / {len(genes_c):2d} genes / {len(batch_c):4d} edges")
print(f"oncotree2vec : {len(trees_o):3d} patients / {len(genes_o):2d} genes / {len(batch_o):4d} edges")
m = len(genes_m)
print(f"\nmastro chance Top-1 = 1/{m} = {1/m:.3f}, log(m) = {np.log(m):.3f}")


# %% [markdown]
# ## 2. 5-fold CV on MASTRO — Linear vs Neural

# %%
cv_lin = cross_validate(
    trees_m, n_mutations=m,
    model_factory=lambda: FitnessModel(m),
    n_folds=5, n_epochs=N_EPOCHS, lr=LR, lam_l1=LAM_L1,
    weight_decay=0.0, seed=SEED, model_name="linear",
)
cv_nn = cross_validate(
    trees_m, n_mutations=m,
    model_factory=lambda: NeuralFitnessModel(m, hidden_dim=HIDDEN_NN),
    n_folds=5, n_epochs=N_EPOCHS, lr=LR, lam_l1=0.0,
    weight_decay=WEIGHT_DECAY_NN, seed=SEED, model_name="neural",
)

S_lin = cv_lin.summary()
S_nn = cv_nn.summary()

print("\n" + "=" * 96)
print(f"FINAL BENCHMARK -- MASTRO (m={m}, n_edges={len(batch_m)}, 5-fold CV, seed={SEED})")
print("=" * 96)
header = (
    f"{'Model':<26}{'Top-1 train':>12}{'Top-3 train':>12}{'Top-5 train':>12}"
    f"{'Top-1 test':>12}{'Top-3 test':>12}{'Top-5 test':>12}{'NLL test':>12}"
)
print(header)
print("-" * len(header))
for name, S in [("Linear (alpha + beta)", S_lin), ("Neural (2-FC ReLU h=5)", S_nn)]:
    print(
        f"{name:<26}"
        f"{S['train_top1_mean']:>8.3f}+/-{S['train_top1_std']:.2f}"
        f"{S['train_top3_mean']:>8.3f}+/-{S['train_top3_std']:.2f}"
        f"{S['train_top5_mean']:>8.3f}+/-{S['train_top5_std']:.2f}"
        f"{S['test_top1_mean']:>8.3f}+/-{S['test_top1_std']:.2f}"
        f"{S['test_top3_mean']:>8.3f}+/-{S['test_top3_std']:.2f}"
        f"{S['test_top5_mean']:>8.3f}+/-{S['test_top5_std']:.2f}"
        f"{S['test_nll_mean']:>12.3f}"
    )
print(
    f"{'chance baseline':<26}"
    f"{1/m:>12.3f}{3/m:>12.3f}{5/m:>12.3f}"
    f"{1/m:>12.3f}{3/m:>12.3f}{5/m:>12.3f}"
    f"{np.log(m):>12.3f}"
)
print("-" * len(header))
print(
    f"Generalization gap (Top-1):   "
    f"Linear={S_lin['train_top1_mean']-S_lin['test_top1_mean']:+.3f}      "
    f"Neural={S_nn['train_top1_mean']-S_nn['test_top1_mean']:+.3f}"
)
print("=" * 96)


# %% [markdown]
# ## 3. Train linear on each full source for cross-source beta comparison

# %%
def fit_linear(batch, m_):
    torch.manual_seed(SEED)
    return train_full(FitnessModel(m_), batch)

lin_m = fit_linear(batch_m, len(genes_m))
lin_c = fit_linear(batch_c, len(genes_c))
lin_o = fit_linear(batch_o, len(genes_o))

beta_m = lin_m.beta_eff.detach().cpu().numpy()
beta_c = lin_c.beta_eff.detach().cpu().numpy()
beta_o = lin_o.beta_eff.detach().cpu().numpy()


def aligned_beta(beta_a, genes_a, beta_b, genes_b):
    """Restrict both betas to the intersection of gene panels."""
    shared = sorted(set(genes_a) & set(genes_b))
    ia = [genes_a.index(g) for g in shared]
    ib = [genes_b.index(g) for g in shared]
    Ba = beta_a[np.ix_(ia, ia)]
    Bb = beta_b[np.ix_(ib, ib)]
    return shared, Ba, Bb


def beta_pearson(beta_a, genes_a, beta_b, genes_b):
    shared, Ba, Bb = aligned_beta(beta_a, genes_a, beta_b, genes_b)
    # off-diagonal only -- diagonals are forced to zero by construction
    mask = ~np.eye(len(shared), dtype=bool)
    a = Ba[mask].ravel()
    b = Bb[mask].ravel()
    r, p = pearsonr(a, b)
    return shared, r, p


print("\n" + "=" * 80)
print("CROSS-SOURCE BETA AGREEMENT (Pearson r over off-diagonal entries)")
print("=" * 80)
for label, (Ba, Ga, Bb, Gb) in [
    ("mastro <-> clomu       ", (beta_m, genes_m, beta_c, genes_c)),
    ("mastro <-> oncotree2vec", (beta_m, genes_m, beta_o, genes_o)),
    ("clomu  <-> oncotree2vec", (beta_c, genes_c, beta_o, genes_o)),
]:
    shared, r, p = beta_pearson(Ba, Ga, Bb, Gb)
    print(f"  {label} : r={r:+.3f}  p={p:.2e}  shared genes = {len(shared)}")
print("=" * 80)


# %% [markdown]
# ## 4. Three-way beta heatmap (intersection of all three panels)

# %%
shared_all = sorted(set(genes_m) & set(genes_c) & set(genes_o))
print(f"\nIntersection of all three panels: {len(shared_all)} genes")
print(f"  {shared_all}")


def restrict(beta, genes_full, genes_target):
    idx = [genes_full.index(g) for g in genes_target]
    return beta[np.ix_(idx, idx)]


B_m = restrict(beta_m, genes_m, shared_all)
B_c = restrict(beta_c, genes_c, shared_all)
B_o = restrict(beta_o, genes_o, shared_all)

vmax = max(np.abs(B_m).max(), np.abs(B_c).max(), np.abs(B_o).max())
fig, axes = plt.subplots(1, 3, figsize=(20, 6.2), sharey=True)
for ax, B, title in zip(
    axes,
    [B_m, B_c, B_o],
    [
        f"MASTRO (n={len(trees_m)})",
        f"CloMu AML (n={len(trees_c)})",
        f"oncotree2vec (n={len(trees_o)})",
    ],
):
    sns.heatmap(
        B, xticklabels=shared_all, yticklabels=shared_all,
        cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
        ax=ax, cbar_kws={"label": "beta_ij (i=row, j=col)"},
        linewidths=0.3, linecolor="white", square=True,
    )
    ax.set_title(title)
    ax.set_xlabel("next mutation j")
    ax.set_ylabel("prior mutation i")
    plt.setp(ax.get_xticklabels(), rotation=60, ha="right")
plt.tight_layout()
fig.savefig(FIG_DIR / "beta_three_way_with_mastro.png", dpi=140, bbox_inches="tight")
print(f"Saved {FIG_DIR / 'beta_three_way_with_mastro.png'}")


# %% [markdown]
# ## 5. Biology -- top synergy / mutual exclusivity pairs on MASTRO

# %%
alpha_m = lin_m.alpha.detach().cpu().numpy()
flat = []
for i in range(m):
    for j in range(m):
        if i != j and abs(beta_m[i, j]) > 1e-3:
            flat.append((genes_m[i], genes_m[j], float(beta_m[i, j])))

print("\n=== Top 5 SYNERGY (positive beta on MASTRO) ===")
for i_g, j_g, w in sorted(flat, key=lambda x: -x[2])[:5]:
    print(f"  having {i_g:>10} -> gain {j_g:<10}   beta = {w:+.3f}")

print("\n=== Top 5 MUTUAL EXCLUSIVITY (negative beta on MASTRO) ===")
for i_g, j_g, w in sorted(flat, key=lambda x: x[2])[:5]:
    print(f"  having {i_g:>10} -> gain {j_g:<10}   beta = {w:+.3f}")

print("\n=== Top 5 founding mutations by alpha (P(j | V=empty)) ===")
for idx in np.argsort(alpha_m)[::-1][:5]:
    print(f"  {genes_m[idx]:<12}  alpha = {alpha_m[idx]:+.3f}")

# Persist a small summary file alongside figures so the report can quote it
summary_lines = [
    f"MASTRO benchmark summary (m={m}, n_patients={len(trees_m)}, n_edges={len(batch_m)}, 5-fold CV, seed={SEED})",
    "",
    f"Linear : Top-1 test = {S_lin['test_top1_mean']:.3f} +/- {S_lin['test_top1_std']:.3f},"
    f" Top-3 = {S_lin['test_top3_mean']:.3f}, Top-5 = {S_lin['test_top5_mean']:.3f},"
    f" NLL = {S_lin['test_nll_mean']:.3f}",
    f"Neural : Top-1 test = {S_nn['test_top1_mean']:.3f} +/- {S_nn['test_top1_std']:.3f},"
    f" Top-3 = {S_nn['test_top3_mean']:.3f}, Top-5 = {S_nn['test_top5_mean']:.3f},"
    f" NLL = {S_nn['test_nll_mean']:.3f}",
    f"Chance : Top-1 = {1/m:.3f}, Top-3 = {3/m:.3f}, Top-5 = {5/m:.3f}, NLL = log(m) = {np.log(m):.3f}",
]
(FIG_DIR / "mastro_summary.txt").write_text("\n".join(summary_lines) + "\n")
print(f"\nSaved {FIG_DIR / 'mastro_summary.txt'}")
