# %% [markdown]
# # AML Clonal Evolution — Fitness Model Training
#
# End-to-end pipeline: load (Morita real-data if present, else simulator) →
# tree-to-edge preprocessing → train alpha/beta with L1 → visualize.
#
# Run as a script (`python notebooks/01_train_and_visualize.py`) or open as a
# notebook via jupytext (`# %%` cell delimiters).

# %%
import sys
from pathlib import Path

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
sys.path.insert(0, str(HERE.parent))

import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import trange

from data import load_dataset
from utils import (
    trees_to_edge_pairs,
    plot_alpha_bars,
    plot_beta_heatmap,
    plot_beta_recovery,
    plot_top_trajectories,
    plot_training_curve,
)
from models import FitnessModel, supervised_loss, gumbel_softmax_loss

torch.manual_seed(0)
np.random.seed(0)

# %% [markdown]
# ## 1. Load data

# %%
trees, gene_names, gt = load_dataset(prefer_real=True, n_simulated=300, seed=0)
m = len(gene_names)
print(f"Loaded {len(trees)} trees over {m} mutations.")
if gt is not None:
    print("Synthetic mode — planted ground-truth beta available for recovery check.")

# %% [markdown]
# ## 2. Preprocess trees to (V_parent, j_target) edge pairs

# %%
batch = trees_to_edge_pairs(trees, n_mutations=m)
print(f"Total training edges: {len(batch)}")
print(f"V shape: {tuple(batch.V.shape)}, j shape: {tuple(batch.j.shape)}")

# %% [markdown]
# ## 3. Train the fitness model
#
# Loss: masked-softmax NLL over observed transitions + lambda * |beta|_1.

# %%
device = "cuda" if torch.cuda.is_available() else "cpu"
model = FitnessModel(n_mutations=m).to(device)
batch = batch.to(device)

opt = torch.optim.Adam(model.parameters(), lr=5e-2)
n_epochs = 1000
lam_l1 = 1e-2
history = []

for _ in trange(n_epochs, desc="train"):
    opt.zero_grad()
    loss, nll, l1 = supervised_loss(model, batch.V, batch.j, lam_l1=lam_l1)
    loss.backward()
    opt.step()
    history.append((float(loss), float(nll), float(l1)))

print(f"Final NLL: {history[-1][1]:.4f}   |beta|_1: {history[-1][2]:.4f}")

# %% [markdown]
# ## 4. (Optional) Gumbel-Softmax surrogate
#
# Smooths the discrete next-mutation choice for multi-step trajectory training.
# Computed once here for inspection — not needed in the basic edge-supervised
# loop above, since the cross-entropy gradient is already exact.

# %%
loss_gs, nll_gs, _ = gumbel_softmax_loss(model, batch.V, batch.j, tau=0.5, lam_l1=lam_l1)
print(f"Gumbel-Softmax NLL (tau=0.5): {float(nll_gs):.4f}")

# %% [markdown]
# ## 5. Visualize

# %%
plot_training_curve(history)
plt.show()

plot_alpha_bars(model.alpha, gene_names)
plt.show()

plot_beta_heatmap(model.beta_eff, gene_names, title="Learned beta")
plt.show()

if gt is not None:
    plot_beta_recovery(gt.beta, model.beta_eff, gene_names)
    plt.show()

    beta_t = gt.beta.flatten()
    beta_l = model.beta_eff.detach().cpu().numpy().flatten()
    corr = float(np.corrcoef(beta_t, beta_l)[0, 1])
    print(f"Pearson(beta_true, beta_learned) = {corr:.3f}")

    planted_neg = [(gene_names.index(a), gene_names.index(b)) for a, b in
                   [("IDH1", "IDH2"), ("IDH2", "IDH1"), ("NRAS", "KRAS"),
                    ("KRAS", "NRAS"), ("FLT3", "KIT"), ("KIT", "FLT3")]]
    planted_pos = [(gene_names.index(a), gene_names.index(b)) for a, b in
                   [("DNMT3A", "NPM1"), ("NPM1", "FLT3"),
                    ("DNMT3A", "FLT3"), ("TET2", "SRSF2")]]
    learned = model.beta_eff.detach().cpu().numpy()
    sign_correct = (
        sum(learned[i, j] < 0 for i, j in planted_neg) +
        sum(learned[i, j] > 0 for i, j in planted_pos)
    ) / (len(planted_neg) + len(planted_pos))
    print(f"Sign accuracy on planted entries: {sign_correct:.0%}")

plot_top_trajectories(model, gene_names, k=5, max_steps=4, device=device)
plt.show()
