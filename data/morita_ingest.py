"""Morita 2020 Supplementary Data 4 ingestion.

The supplement is mutation-level (one row per patient-mutation call) with
WT / Het / Homo cell counts. This module:
  1. reads and validates the xlsx,
  2. computes a per-call cell fraction,
  3. filters low-confidence calls,
  4. collapses multi-variant gene calls per patient (max cell fraction),
  5. infers a per-patient mutation acquisition order from the cell fractions,
  6. emits the result as an `nx.DiGraph` chain tree per patient — the same
     format the rest of the pipeline already consumes.

Order-inference rationale
-------------------------
Under the infinite-sites assumption (Nowell 1976; Gerstung et al. 2020), an
older mutation has had time to expand into more cells. For each patient we
sort surviving calls by descending

    vaf_cell = (Het + Homo) / (WT + Het + Homo)

and emit a single linear chain  emptyset -> {m1} -> {m1, m2} -> ...

This is a deliberate simplification — no branching, no within-clone co-
occurrence — but preserves the *which-mutation-tends-to-follow-which* signal
that the fitness-model beta matrix is designed to capture.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

SAMPLE_COL = "sample ID"
GENE_COL = "gene"
WT_COL = "WT\n(No. of cells)"
HET_COL = "Het\n(No. of cells)"
HOMO_COL = "Homo\n(No. of cells)"


def load_morita_xlsx(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    needed = {SAMPLE_COL, GENE_COL, WT_COL, HET_COL, HOMO_COL}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Morita xlsx missing required columns: {missing}")
    return df


def compute_cell_fraction(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wt = df[WT_COL].fillna(0).astype(float)
    het = df[HET_COL].fillna(0).astype(float)
    hom = df[HOMO_COL].fillna(0).astype(float)
    denom = wt + het + hom
    df["mut_cells"] = het + hom
    df["vaf_cell"] = np.where(denom > 0, df["mut_cells"] / denom, 0.0)
    return df


def filter_calls(
    df: pd.DataFrame,
    min_vaf_cell: float = 0.01,
    min_mut_cells: int = 2,
) -> pd.DataFrame:
    return df[(df["vaf_cell"] >= min_vaf_cell) & (df["mut_cells"] >= min_mut_cells)].copy()


def collapse_to_gene_level(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values("vaf_cell", ascending=False)
        .drop_duplicates(subset=[SAMPLE_COL, GENE_COL], keep="first")
        .reset_index(drop=True)
    )


def _patient_chain(
    patient_df: pd.DataFrame,
    gene_to_idx: dict,
    m: int,
) -> nx.DiGraph:
    ordered = patient_df.sort_values(["vaf_cell", GENE_COL], ascending=[False, True])
    T = nx.DiGraph()
    V = np.zeros(m, dtype=np.int8)
    T.add_node(0, genotype=V.copy())
    prev_id = 0
    for i, (_, row) in enumerate(ordered.iterrows(), start=1):
        j = gene_to_idx[row[GENE_COL]]
        V = V.copy()
        V[j] = 1
        T.add_node(i, genotype=V.copy())
        T.add_edge(prev_id, i, mutation=int(j))
        prev_id = i
    return T


def build_morita_trees(
    xlsx_path: Path,
    gene_panel: Optional[List[str]] = None,
    min_vaf_cell: float = 0.01,
    min_mut_cells: int = 2,
) -> Tuple[List[nx.DiGraph], List[str]]:
    """xlsx -> (list of per-patient linear chain trees, gene_names panel)."""
    df = load_morita_xlsx(xlsx_path)
    df = compute_cell_fraction(df)
    df = filter_calls(df, min_vaf_cell=min_vaf_cell, min_mut_cells=min_mut_cells)
    df = collapse_to_gene_level(df)

    if gene_panel is None:
        gene_panel = sorted(df[GENE_COL].unique().tolist())
    df = df[df[GENE_COL].isin(gene_panel)]

    gene_to_idx = {g: i for i, g in enumerate(gene_panel)}
    m = len(gene_panel)

    trees: List[nx.DiGraph] = []
    for _, patient_df in df.groupby(SAMPLE_COL, sort=True):
        if len(patient_df) < 2:
            continue
        trees.append(_patient_chain(patient_df, gene_to_idx, m))
    return trees, list(gene_panel)
