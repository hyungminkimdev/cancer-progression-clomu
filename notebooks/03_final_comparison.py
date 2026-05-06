# %% [markdown]
# # Final 3-source comparison
#
# Definitive results across the three real-data sources:
#   clomu (paper-author-curated) > oncotree2vec (community mirror) > xlsx (VAF-chain)
#
# For each source: train the linear (alpha + beta) model + 5-fold CV; save a
# 3-way side-by-side beta heatmap over the common gene panel intersection.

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
import torch
import matplotlib.pyplot as plt

from data import load_dataset
from utils import trees_to_edge_pairs, plot_beta_heatmap
from models import FitnessModel, supervised_loss, evaluate_model, cross_validate

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)
N_EPOCHS = 1500
LR = 5e-2
LAM_L1 = 1e-2


def train_full(model, batch, lam_l1=LAM_L1, n_epochs=N_EPOCHS, lr=LR, weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss, _, _ = supervised_loss(model, batch.V, batch.j, lam_l1=lam_l1)
        loss.backward(); opt.step()
    return model


# %% Load all three sources
sources = {}
for name in ("clomu", "oncotree2vec", "xlsx"):
    trees, gene_names, _ = load_dataset(source=name)
    m = len(gene_names)
    batch = trees_to_edge_pairs(trees, n_mutations=m)
    n_branch = sum(1 for T in trees if any(T.out_degree(n) > 1 for n in T.nodes()))
    sources[name] = dict(
        trees=trees, gene_names=gene_names, m=m, batch=batch,
        n_patients=len(trees), n_edges=len(batch), n_branching=n_branch,
    )
    print(f"{name:>14}: {len(trees):>3} trees / {m:>2} genes / {len(batch):>3} edges / {n_branch:>3} branching")


# %% Train linear on each + Top-k
print("\n=== Full-data training (in-sample) ===")
for name, s in sources.items():
    torch.manual_seed(SEED)
    model = train_full(FitnessModel(s["m"]), s["batch"])
    s["model"] = model
    s["beta"] = model.beta_eff.detach().cpu().numpy()
    s["alpha"] = model.alpha.detach().cpu().numpy()
    metrics = evaluate_model(model, s["batch"].V, s["batch"].j)
    s["full_metrics"] = metrics
    print(f"  {name:>14}: NLL={metrics['nll']:.3f}  "
          f"Top-1={metrics['top1']:.3f}  Top-3={metrics['top3']:.3f}  Top-5={metrics['top5']:.3f}  "
          f"chance Top-1={1/s['m']:.3f}")


# %% 5-fold CV per source
print("\n=== 5-fold CV (linear model) ===")
for name, s in sources.items():
    cv = cross_validate(
        s["trees"], n_mutations=s["m"],
        model_factory=lambda m=s["m"]: FitnessModel(m),
        n_folds=5, n_epochs=N_EPOCHS, lr=LR, lam_l1=LAM_L1,
        seed=SEED, model_name=f"linear_{name}",
    )
    s["cv"] = cv
    sm = cv.summary()
    print(f"  {name:>14}: "
          f"test Top-1={sm['test_top1_mean']:.3f}±{sm['test_top1_std']:.3f}  "
          f"Top-3={sm['test_top3_mean']:.3f}±{sm['test_top3_std']:.3f}  "
          f"Top-5={sm['test_top5_mean']:.3f}±{sm['test_top5_std']:.3f}  "
          f"NLL={sm['test_nll_mean']:.3f}  "
          f"gen-gap={sm['train_top1_mean']-sm['test_top1_mean']:+.3f}")


# %% 3-way beta heatmap over common gene panel
common = sorted(set(sources["clomu"]["gene_names"]) &
                set(sources["oncotree2vec"]["gene_names"]) &
                set(sources["xlsx"]["gene_names"]))
print(f"\nCommon gene panel: {len(common)} genes -> {common}")

fig, axes = plt.subplots(1, 3, figsize=(22, 7))
panels = [
    ("clomu (paper authors)",      sources["clomu"]),
    ("oncotree2vec (community)",   sources["oncotree2vec"]),
    ("xlsx (VAF-chain)",           sources["xlsx"]),
]
vmaxes = []
sub_betas = []
for label, s in panels:
    idx = [s["gene_names"].index(g) for g in common]
    sub = s["beta"][np.ix_(idx, idx)]
    sub_betas.append(sub)
    vmaxes.append(float(np.abs(sub).max()))
vmax = max(vmaxes) or 1.0
for ax, (label, _), sub in zip(axes, panels, sub_betas):
    plot_beta_heatmap(sub, common, title=label, ax=ax, vmax=vmax)
fig.suptitle(f"Learned β over common {len(common)}-gene panel — three real-data sources", fontsize=14)
plt.tight_layout()
fig.savefig(FIG_DIR / "beta_three_way.png", dpi=140, bbox_inches="tight")
print(f"\nSaved: {FIG_DIR / 'beta_three_way.png'}")


# %% Inter-source beta agreement (Pearson on common-panel off-diagonal entries)
def offdiag(M):
    n = M.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return M[mask]

print("\n=== Pearson correlation between sources' β (common-gene off-diagonal) ===")
labels = [p[0].split(" ")[0] for p in panels]
for i in range(3):
    for j in range(i + 1, 3):
        r = float(np.corrcoef(offdiag(sub_betas[i]), offdiag(sub_betas[j]))[0, 1])
        print(f"  {labels[i]} vs {labels[j]:<14}: r = {r:+.3f}")


# %% Final summary table for §5 Results
print("\n" + "=" * 90)
print("§5 Results — final 3-source comparison (linear α + β model, 5-fold CV)")
print("=" * 90)
header = f"{'Source':<16}{'Patients':>9}{'Genes':>7}{'Edges':>7}{'Branching':>11}{'Top-1 test':>14}{'Top-3 test':>14}{'Top-5 test':>14}{'NLL test':>10}"
print(header)
print("-" * 90)
for name, s in sources.items():
    sm = s["cv"].summary()
    print(f"{name:<16}{s['n_patients']:>9}{s['m']:>7}{s['n_edges']:>7}{s['n_branching']:>11}"
          f"{sm['test_top1_mean']:>10.3f}±{sm['test_top1_std']:.2f}"
          f"{sm['test_top3_mean']:>10.3f}±{sm['test_top3_std']:.2f}"
          f"{sm['test_top5_mean']:>10.3f}±{sm['test_top5_std']:.2f}"
          f"{sm['test_nll_mean']:>10.3f}")
print("-" * 90)
m_clomu = sources["clomu"]["m"]
print(f"{'chance baseline':<16}{'':>9}{m_clomu:>7}{'':>7}{'':>11}"
      f"{1/m_clomu:>10.3f}{'':>5}{3/m_clomu:>10.3f}{'':>5}{5/m_clomu:>10.3f}{'':>5}{np.log(m_clomu):>10.3f}")
print("=" * 90)
