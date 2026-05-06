"""Ingest the CloMu paper's curated AML.npy.

Source: elkebir-group/CloMu — `data/realData/AML.npy`. This is the dataset the
CloMu authors themselves used in their Genome Research 2023 paper, derived
from Morita et al. 2020. It is the highest-fidelity AML tree dataset publicly
available for our task.

Format
------
A length-77 object array (77 curated patients, a subset of Morita's 123).
Each patient is a 3-tuple of candidate tree edge lists (top-3 most-likely
B-SCITE inferences). Each edge list is a (E, 2) ndarray of (parent_label,
child_label) strings, e.g.

    [['Root',                'SF3B1_p.K666N'],
     ['SF3B1_p.K666N',       'SRSF2_p.P95H'],
     ['SRSF2_p.P95H',        'FLT3-ITD'],
     ['SRSF2_p.P95H',        'FLT3_p.D835E'],
     ['SRSF2_p.P95H',        'NRAS_p.G12D'],
     ['NRAS_p.G12D',         'IDH1_p.R132C'],
     ...]

Labels carry full variant resolution (gene + amino-acid change). FLT3-ITD is
a special tag the paper keeps separate from FLT3 point mutations because of
its distinct oncogenic mechanism (per CloMu's own categoryNames.npy).

We collapse to gene-level (default) so the panel stays compatible with our
xlsx and oncotree2vec sources, while preserving FLT3-ITD as its own category.
Two known typos in the source ('ASXL' -> ASXL1, 'SFB1' -> SF3B1) are
normalized.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import List, Tuple

import networkx as nx
import numpy as np

ROOT_LABEL = "Root"
TYPO_FIXES = {"ASXL": "ASXL1", "SFB1": "SF3B1"}


def _variant_to_gene(label: str) -> str:
    """Map a CloMu variant label to a gene-level category.

    Strips everything after the first underscore. Labels without an underscore
    (notably 'FLT3-ITD') are kept verbatim as their own category — this matches
    CloMu's `categoryNames.npy` convention where FLT3-ITD is treated as a
    distinct entity from FLT3 point mutations.
    """
    if "_" not in label:
        return TYPO_FIXES.get(label, label)
    gene = label.split("_", 1)[0]
    return TYPO_FIXES.get(gene, gene)


def _build_one_tree(
    edges: np.ndarray,
    gene_to_idx: dict,
    m: int,
) -> nx.DiGraph:
    """Convert a (E,2) array of (parent_label, child_label) strings into our
    nx.DiGraph format with binary genotypes per node and integer mutation
    indices per edge.
    """
    children_of: dict = {}
    for p, c in edges:
        children_of.setdefault(str(p), []).append(str(c))

    T = nx.DiGraph()
    T.add_node(0, genotype=np.zeros(m, dtype=np.int8))
    next_id = 1

    if ROOT_LABEL not in children_of:
        return T

    queue: deque = deque([(ROOT_LABEL, 0, np.zeros(m, dtype=np.int8))])
    visited = {ROOT_LABEL}

    while queue:
        cur_lbl, cur_id, V_cur = queue.popleft()
        for child_lbl in children_of.get(cur_lbl, []):
            if child_lbl in visited:
                continue
            visited.add(child_lbl)
            gene = _variant_to_gene(child_lbl)
            j = gene_to_idx[gene]
            if V_cur[j] == 1:
                continue  # re-acquisition (parallel evolution) — skip subtree
            V_new = V_cur.copy()
            V_new[j] = 1
            T.add_node(next_id, genotype=V_new)
            T.add_edge(cur_id, next_id, mutation=int(j))
            queue.append((child_lbl, next_id, V_new))
            next_id += 1

    return T


def build_clomu_aml_trees(
    npy_path: Path,
    tree_idx: int = 0,
) -> Tuple[List[nx.DiGraph], List[str], dict]:
    """Load CloMu's AML.npy and return (trees, gene_names, stats).

    Parameters
    ----------
    npy_path : Path to data/raw/clomu_AML.npy (or wherever you placed it).
    tree_idx : Which of the top-3 candidate B-SCITE trees per patient to use.
               0 = most-likely (default), 1/2 = alternatives. Set to None to
               concatenate all three (3x more edges, captures B-SCITE
               inference uncertainty).
    """
    data = np.load(npy_path, allow_pickle=True)

    # Pass 1: gene panel from the union over the chosen tree(s)
    all_genes: set = set()
    for patient in data:
        candidates = patient if tree_idx is None else [patient[tree_idx]]
        for edges in candidates:
            for parent_lbl, child_lbl in edges:
                for lbl in (str(parent_lbl), str(child_lbl)):
                    if lbl != ROOT_LABEL:
                        all_genes.add(_variant_to_gene(lbl))
    gene_names = sorted(all_genes)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    m = len(gene_names)

    # Pass 2: build trees
    trees: List[nx.DiGraph] = []
    n_empty = 0
    n_branching = 0
    n_total_edges = 0
    for pat_idx, patient in enumerate(data):
        candidates = patient if tree_idx is None else [patient[tree_idx]]
        for ti, edges in enumerate(candidates):
            T = _build_one_tree(edges, gene_to_idx, m)
            if T.number_of_edges() == 0:
                n_empty += 1
                continue
            T.graph["patient_idx"] = int(pat_idx)
            T.graph["tree_alt"] = int(ti)
            trees.append(T)
            n_total_edges += T.number_of_edges()
            if any(T.out_degree(n) > 1 for n in T.nodes()):
                n_branching += 1

    stats = {
        "n_trees": len(trees),
        "n_patients": len(data),
        "n_empty_trees": n_empty,
        "n_total_edges": n_total_edges,
        "n_branching_trees": n_branching,
        "n_genes": m,
        "tree_idx": tree_idx,
    }
    return trees, gene_names, stats
