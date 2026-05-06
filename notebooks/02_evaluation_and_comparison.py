# %% [markdown]
# # Quantitative Evaluation & Model Comparison
#
# Final-phase experiments per the technical spec §5:
#   - Top-{1,3,5} accuracy on real B-SCITE branching trees
#   - 5-fold patient-level cross-validation (linear vs neural)
#   - Side-by-side β heatmap: xlsx (correlation) vs oncotree2vec (causation)
#
# Run as a script: `MPLBACKEND=Agg .venv/bin/python notebooks/02_evaluation_and_comparison.py`

# %%
import os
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
from utils import trees_to_edge_pairs, plot_beta_heatmap, plot_beta_comparison
from models import (
    FitnessModel,
    NeuralFitnessModel,
    cross_validate,
    evaluate_model,
    supervised_loss,
)

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

# Hyperparameters
N_EPOCHS = 1500
LR = 5e-2
LAM_L1 = 1e-2
WEIGHT_DECAY_NN = 1e-3
HIDDEN_DIM_NN = 5

# %% [markdown]
# ## 1. Load oncotree2vec branching trees

# %%
trees, gene_names, _ = load_dataset(source="oncotree2vec")
m = len(gene_names)
batch = trees_to_edge_pairs(trees, n_mutations=m)
print(f"oncotree2vec: {len(trees)} patients  /  {m} genes  /  {len(batch)} edges")
print(f"chance Top-1 ≈ {1/m:.3f}, Top-3 ≈ {3/m:.3f}, Top-5 ≈ {5/m:.3f}, log(m) = {np.log(m):.4f}")


# %% [markdown]
# ## 2. Train both models on full data — quick reference numbers

# %%
def train_full(model, batch, n_epochs=N_EPOCHS, lr=LR, lam_l1=LAM_L1, weight_decay=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    for _ in range(n_epochs):
        opt.zero_grad()
        loss, _, _ = supervised_loss(model, batch.V, batch.j, lam_l1=lam_l1)
        loss.backward()
        opt.step()
    return model


torch.manual_seed(SEED)
linear_full = train_full(FitnessModel(m), batch)
nn_full = train_full(
    NeuralFitnessModel(m, hidden_dim=HIDDEN_DIM_NN),
    batch,
    lam_l1=0.0,
    weight_decay=WEIGHT_DECAY_NN,
)

linear_metrics = evaluate_model(linear_full, batch.V, batch.j)
nn_metrics = evaluate_model(nn_full, batch.V, batch.j)
print("\n=== Full-data training metrics (in-sample) ===")
print(f"  Linear : NLL={linear_metrics['nll']:.4f}  Top-1={linear_metrics['top1']:.3f}  Top-3={linear_metrics['top3']:.3f}  Top-5={linear_metrics['top5']:.3f}")
print(f"  Neural : NLL={nn_metrics['nll']:.4f}  Top-1={nn_metrics['top1']:.3f}  Top-3={nn_metrics['top3']:.3f}  Top-5={nn_metrics['top5']:.3f}")


# %% [markdown]
# ## 3. 5-fold patient-level cross-validation

# %%
print("\n=== 5-fold CV: Linear (alpha + beta) ===")
cv_linear = cross_validate(
    trees,
    n_mutations=m,
    model_factory=lambda: FitnessModel(m),
    n_folds=5,
    n_epochs=N_EPOCHS,
    lr=LR,
    lam_l1=LAM_L1,
    weight_decay=0.0,
    seed=SEED,
    model_name="linear",
)
for f in cv_linear.folds:
    print(f"  fold {f.fold}: train_top1={f.train_topk[1]:.3f}  test_top1={f.test_topk[1]:.3f}  "
          f"train_top3={f.train_topk[3]:.3f}  test_top3={f.test_topk[3]:.3f}  "
          f"test_NLL={f.test_nll:.3f}  (n_train={f.n_train_edges}, n_test={f.n_test_edges})")
linear_summary = cv_linear.summary()
print(f"\n  MEAN±STD train: top1={linear_summary['train_top1_mean']:.3f}±{linear_summary['train_top1_std']:.3f}, "
      f"top3={linear_summary['train_top3_mean']:.3f}±{linear_summary['train_top3_std']:.3f}, "
      f"top5={linear_summary['train_top5_mean']:.3f}±{linear_summary['train_top5_std']:.3f}")
print(f"  MEAN±STD  test: top1={linear_summary['test_top1_mean']:.3f}±{linear_summary['test_top1_std']:.3f}, "
      f"top3={linear_summary['test_top3_mean']:.3f}±{linear_summary['test_top3_std']:.3f}, "
      f"top5={linear_summary['test_top5_mean']:.3f}±{linear_summary['test_top5_std']:.3f}")

print("\n=== 5-fold CV: Neural (2-layer MLP, hidden=5, ReLU) ===")
cv_nn = cross_validate(
    trees,
    n_mutations=m,
    model_factory=lambda: NeuralFitnessModel(m, hidden_dim=HIDDEN_DIM_NN),
    n_folds=5,
    n_epochs=N_EPOCHS,
    lr=LR,
    lam_l1=0.0,
    weight_decay=WEIGHT_DECAY_NN,
    seed=SEED,
    model_name="neural",
)
for f in cv_nn.folds:
    print(f"  fold {f.fold}: train_top1={f.train_topk[1]:.3f}  test_top1={f.test_topk[1]:.3f}  "
          f"train_top3={f.train_topk[3]:.3f}  test_top3={f.test_topk[3]:.3f}  "
          f"test_NLL={f.test_nll:.3f}  (n_train={f.n_train_edges}, n_test={f.n_test_edges})")
nn_summary = cv_nn.summary()
print(f"\n  MEAN±STD train: top1={nn_summary['train_top1_mean']:.3f}±{nn_summary['train_top1_std']:.3f}, "
      f"top3={nn_summary['train_top3_mean']:.3f}±{nn_summary['train_top3_std']:.3f}, "
      f"top5={nn_summary['train_top5_mean']:.3f}±{nn_summary['train_top5_std']:.3f}")
print(f"  MEAN±STD  test: top1={nn_summary['test_top1_mean']:.3f}±{nn_summary['test_top1_std']:.3f}, "
      f"top3={nn_summary['test_top3_mean']:.3f}±{nn_summary['test_top3_std']:.3f}, "
      f"top5={nn_summary['test_top5_mean']:.3f}±{nn_summary['test_top5_std']:.3f}")


# %% [markdown]
# ## 4. β heatmap comparison: xlsx (correlation) vs oncotree2vec (causation)

# %%
trees_xlsx, gene_names_xlsx, _ = load_dataset(source="xlsx")
m_x = len(gene_names_xlsx)
batch_xlsx = trees_to_edge_pairs(trees_xlsx, n_mutations=m_x)
torch.manual_seed(SEED)
linear_xlsx = train_full(FitnessModel(m_x), batch_xlsx)

beta_xlsx = linear_xlsx.beta_eff.detach().cpu().numpy()
beta_onco = linear_full.beta_eff.detach().cpu().numpy()

# Single panels
fig_x, ax_x = plt.subplots(figsize=(10, 8))
plot_beta_heatmap(beta_xlsx, gene_names_xlsx, title="Learned β — xlsx VAF chains (correlation)", ax=ax_x)
fig_x.savefig(FIG_DIR / "beta_xlsx.png", dpi=140, bbox_inches="tight")

fig_o, ax_o = plt.subplots(figsize=(10, 8))
plot_beta_heatmap(beta_onco, gene_names, title="Learned β — oncotree2vec branching trees (causation)", ax=ax_o)
fig_o.savefig(FIG_DIR / "beta_oncotree2vec.png", dpi=140, bbox_inches="tight")

# Side-by-side over the intersection
fig_cmp = plot_beta_comparison(
    beta_xlsx, gene_names_xlsx, "xlsx VAF chains (correlation)",
    beta_onco, gene_names, "oncotree2vec branching (causation)",
    title="β heatmaps over the common gene panel",
)
fig_cmp.savefig(FIG_DIR / "beta_comparison.png", dpi=140, bbox_inches="tight")

print(f"\nFigures saved under {FIG_DIR}:")
for fn in ("beta_xlsx.png", "beta_oncotree2vec.png", "beta_comparison.png"):
    p = FIG_DIR / fn
    print(f"  {p}  ({p.stat().st_size//1024} KB)")


# %% [markdown]
# ## 5. Final §5 Results table

# %%
def fmt(mean, std):
    return f"{mean:.3f}±{std:.3f}"

print("\n" + "=" * 78)
print("§5 Results — quantitative summary (oncotree2vec branching trees, m=30)")
print("=" * 78)
print(f"  cohort: 123 patients, {len(batch)} edges, chance Top-1 = 1/{m} ≈ {1/m:.3f}")
print()
print(f"{'Model':<22} {'Top-1 (train)':>14} {'Top-3 (train)':>14} {'Top-5 (train)':>14}")
print(f"{'Linear (α + β)':<22} {linear_metrics['top1']:>14.3f} {linear_metrics['top3']:>14.3f} {linear_metrics['top5']:>14.3f}")
print(f"{'Neural (2-FC + ReLU)':<22} {nn_metrics['top1']:>14.3f} {nn_metrics['top3']:>14.3f} {nn_metrics['top5']:>14.3f}")
print()
print(f"{'Model':<22} {'Top-1 (CV test)':>16} {'Top-3 (CV test)':>16} {'Top-5 (CV test)':>16} {'NLL (test)':>12}")
print(f"{'Linear':<22} "
      f"{fmt(linear_summary['test_top1_mean'], linear_summary['test_top1_std']):>16} "
      f"{fmt(linear_summary['test_top3_mean'], linear_summary['test_top3_std']):>16} "
      f"{fmt(linear_summary['test_top5_mean'], linear_summary['test_top5_std']):>16} "
      f"{linear_summary['test_nll_mean']:>12.3f}")
print(f"{'Neural':<22} "
      f"{fmt(nn_summary['test_top1_mean'], nn_summary['test_top1_std']):>16} "
      f"{fmt(nn_summary['test_top3_mean'], nn_summary['test_top3_std']):>16} "
      f"{fmt(nn_summary['test_top5_mean'], nn_summary['test_top5_std']):>16} "
      f"{nn_summary['test_nll_mean']:>12.3f}")
print()
print(f"  Generalization gap (Top-1 train vs CV test):")
print(f"    Linear  : {linear_summary['train_top1_mean']:.3f} -> {linear_summary['test_top1_mean']:.3f}  "
      f"(Δ = {linear_summary['train_top1_mean'] - linear_summary['test_top1_mean']:+.3f})")
print(f"    Neural  : {nn_summary['train_top1_mean']:.3f} -> {nn_summary['test_top1_mean']:.3f}  "
      f"(Δ = {nn_summary['train_top1_mean'] - nn_summary['test_top1_mean']:+.3f})")
print("=" * 78)
