"""Dataset loader.

Source priority (when `prefer_real=True`):
  1. MASTRO professor-curated AML trees (`data/raw/mastro_trees.txt`).
     Highest priority: hand-curated cohort released alongside Pellegrina &
     Vandin's MASTRO 2023 paper, with explicit ancestor / branch / ambiguous
     edge typing. Used as the primary benchmark dataset.
  2. CloMu authors' curated AML.npy (`data/raw/clomu_AML.npy`) — 77-patient
     subset with full B-SCITE top-3 candidate trees per patient.
  3. oncotree2vec branching mutation phylogenies + recovered label->gene
     mapping (`data/raw/oncotree2vec_trees/`).
  4. Morita SD4 xlsx with VAF-based linear-chain order inference.
  5. Synthetic simulator fallback (planted ground truth on 15 genes).

All paths return the same `(trees, gene_names, ground_truth_or_None)` triple.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import networkx as nx

from .clomu_ingest import build_clomu_aml_trees
from .mastro_ingest import build_mastro_trees
from .morita_ingest import build_morita_trees
from .oncotree2vec_ingest import build_oncotree2vec_trees
from .simulator import AML_DRIVERS, GroundTruth, simulate_cohort

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
MORITA_XLSX = RAW_DIR / "41467_2020_19119_MOESM4_ESM.xlsx"
ONCOTREE2VEC_DIR = RAW_DIR / "oncotree2vec_trees"
ONCOTREE2VEC_MAPPING = RAW_DIR / "oncotree2vec_label_to_gene.csv"
CLOMU_AML_NPY = RAW_DIR / "clomu_AML.npy"
MASTRO_TXT = RAW_DIR / "mastro_trees.txt"

MORITA_GENES = AML_DRIVERS  # legacy 15-gene panel used by the simulator


def load_dataset(
    prefer_real: bool = True,
    n_simulated: int = 200,
    seed: int = 0,
    min_vaf_cell: float = 0.01,
    min_mut_cells: int = 2,
    gene_panel: Optional[List[str]] = None,
    source: str = "auto",
    clomu_tree_idx: int = 0,
) -> Tuple[List[nx.DiGraph], List[str], Optional[GroundTruth]]:
    """source ∈ {"auto","mastro","clomu","oncotree2vec","xlsx","simulator"}.
    "auto" applies the priority chain mastro > clomu > oncotree2vec > xlsx >
    simulator. Other values force a specific source.
    """
    use_mastro = source in {"auto", "mastro"} and prefer_real and MASTRO_TXT.exists()
    if use_mastro:
        trees, gene_names, _stats = build_mastro_trees(MASTRO_TXT)
        return trees, gene_names, None

    use_clomu = source in {"auto", "clomu"} and prefer_real and CLOMU_AML_NPY.exists()
    if use_clomu:
        trees, gene_names, _stats = build_clomu_aml_trees(
            CLOMU_AML_NPY, tree_idx=clomu_tree_idx
        )
        return trees, gene_names, None

    use_oncotree2vec = source in {"auto", "oncotree2vec"} and prefer_real and (
        ONCOTREE2VEC_DIR.exists() and ONCOTREE2VEC_MAPPING.exists()
    )
    if use_oncotree2vec:
        trees, gene_names, _stats = build_oncotree2vec_trees(
            ONCOTREE2VEC_DIR, ONCOTREE2VEC_MAPPING
        )
        return trees, gene_names, None

    use_xlsx = source in {"auto", "xlsx"} and prefer_real and MORITA_XLSX.exists()
    if use_xlsx:
        trees, gene_names = build_morita_trees(
            MORITA_XLSX,
            gene_panel=gene_panel,
            min_vaf_cell=min_vaf_cell,
            min_mut_cells=min_mut_cells,
        )
        return trees, gene_names, None

    if prefer_real and source == "auto":
        warnings.warn(
            f"No real data found at {MASTRO_TXT} / {CLOMU_AML_NPY} / "
            f"{ONCOTREE2VEC_DIR} / {MORITA_XLSX}; falling back to synthetic "
            "simulator. See data/README.md.",
            stacklevel=2,
        )
    trees, gt = simulate_cohort(n_patients=n_simulated, seed=seed)
    return trees, gt.gene_names, gt
