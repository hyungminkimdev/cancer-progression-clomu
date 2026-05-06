"""Ingest the 123 Morita-2020 mutation phylogenies shipped by cbg-ethz/oncotree2vec.

Each file `data/raw/oncotree2vec_trees/<i>.gexf` is a SCITE/B-SCITE-style
mutation tree: an undirected (but rooted at node id "0") graph where every
non-root node carries a `Label` attribute = the integer index of the mutation
gained on the edge entering that node from its parent. The tree topology can
be branching, so a parent clone can split into multiple sub-clones each
acquiring a different next mutation. This is the *true* phylogeny output we
were missing — the xlsx supplement has only per-mutation cell counts.

The repo ships integer labels but no label-to-gene mapping. We recover the
mapping by Hungarian assignment against per-patient gene sets from the Morita
SD4 xlsx (overlap of 108 patients) and store it at
`data/raw/oncotree2vec_label_to_gene.csv`. High-confidence mappings cover all
the driver genes that carry biological signal (NPM1, FLT3, DNMT3A, IDH1/2,
NRAS, KRAS, TET2, ASXL1, RUNX1, TP53, SRSF2, ...). Low-confidence rare
genes are kept (the panel needs them) but will naturally shrink under the
β L1 prior.

Edges that re-acquire an already-present mutation (parallel evolution that
would violate infinite-sites and break the masked-softmax NLL) are dropped,
along with their entire subtree.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd

ROOT_NODE_ID = "0"


def load_label_to_gene(path: Path) -> Dict[int, str]:
    df = pd.read_csv(path)
    return dict(zip(df["label"].astype(int), df["gene"].astype(str)))


def _gexf_to_chain_or_branching(
    gexf_path: Path,
    label_to_gene: Dict[int, str],
    gene_to_idx: Dict[str, int],
    m: int,
) -> Tuple[Optional[nx.DiGraph], int]:
    """Read one GEXF tree and convert to our nx.DiGraph format with directed
    edges from root, integer mutation indices, and per-node binary genotypes.

    Returns (tree, n_dropped_edges). tree is None if the result has zero edges.
    """
    G = nx.read_gexf(gexf_path)
    if ROOT_NODE_ID not in G.nodes():
        return None, 0

    T = nx.DiGraph()
    T.add_node(ROOT_NODE_ID, genotype=np.zeros(m, dtype=np.int8))
    visited = {ROOT_NODE_ID}
    queue: deque = deque([(ROOT_NODE_ID, np.zeros(m, dtype=np.int8))])
    dropped = 0

    while queue:
        u, V_u = queue.popleft()
        for v in G.neighbors(u):
            if v in visited:
                continue
            visited.add(v)
            label = int(G.nodes[v].get("Label", 0))
            if label == 0 or label not in label_to_gene:
                dropped += 1
                continue  # unmapped or root-self loop; skip subtree
            gene = label_to_gene[label]
            j = gene_to_idx[gene]
            if V_u[j] == 1:
                dropped += 1
                continue  # re-acquisition; skip this edge and the subtree below
            V_v = V_u.copy()
            V_v[j] = 1
            T.add_node(v, genotype=V_v)
            T.add_edge(u, v, mutation=int(j))
            queue.append((v, V_v))

    if T.number_of_edges() == 0:
        return None, dropped
    return T, dropped


def build_oncotree2vec_trees(
    trees_dir: Path,
    mapping_csv: Path,
) -> Tuple[List[nx.DiGraph], List[str], dict]:
    """Convert all gexf trees to nx.DiGraph format. Returns (trees, gene_names, stats).

    `gene_names` is the panel ordered alphabetically over the union of mapped
    genes — the loader's m. `stats` carries diagnostic counts useful for the
    notebook to report.
    """
    label_to_gene = load_label_to_gene(mapping_csv)
    gene_names = sorted(set(label_to_gene.values()))
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    m = len(gene_names)

    idx_df = pd.read_csv(
        trees_dir / "filename_index.csv", header=None, names=["tree_idx", "sample_id"]
    )

    trees: List[nx.DiGraph] = []
    n_total_edges = 0
    n_dropped_total = 0
    n_empty = 0
    n_branching = 0
    for _, row in idx_df.iterrows():
        T, dropped = _gexf_to_chain_or_branching(
            trees_dir / f"{row.tree_idx}.gexf",
            label_to_gene,
            gene_to_idx,
            m,
        )
        n_dropped_total += dropped
        if T is None:
            n_empty += 1
            continue
        T.graph["sample_id"] = row.sample_id
        trees.append(T)
        n_total_edges += T.number_of_edges()
        if any(T.out_degree(n) > 1 for n in T.nodes()):
            n_branching += 1

    stats = {
        "n_trees": len(trees),
        "n_empty_trees": n_empty,
        "n_total_edges": n_total_edges,
        "n_dropped_edges": n_dropped_total,
        "n_branching_trees": n_branching,
        "n_genes": m,
    }
    return trees, gene_names, stats
