"""Ingest the MASTRO professor-curated AML cohort.

Source: VandinLab/MASTRO — `data/trees-aml.txt` (Pellegrina & Vandin, MASTRO
2023). One patient per line; each line is a space-separated edge list of the
patient's *expanded tumor graph* (transitive closure of the inferred tree),
with three edge types:

    A->-B   directed: A is an ancestor of B (A occurred before B)
    A-/-B   branching: A and B occur on disjoint clonal lineages
    A-?-B   ambiguous: relationship under-determined by the data

Because the file stores the transitive closure of the underlying tree, we
apply `networkx.transitive_reduction` on the directed (`->-`) subgraph to
recover the true parent-child edges. We then walk that reduced DAG from each
root via BFS to emit our standard `(V_parent, j_target)` supervised pairs.

Branching (`-/-`) and ambiguous (`-?-`) edges are *not* used for training —
they encode "no parental relationship" and "unknown", neither of which gives
us a clean (V_parent -> j) example. They are still parsed so that mutations
appearing only on those edges are added to the gene panel.

Output is the same `nx.DiGraph` format used by clomu_ingest / oncotree2vec_ingest:
- Implicit empty root node with `genotype=zeros(m)` (id=0).
- Edges carry an integer `mutation` attribute.
- Nodes carry a binary `genotype` attribute (np.int8 array, length m).
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import List, Tuple

import networkx as nx
import numpy as np

EDGE_DIRECTED = "->-"
EDGE_BRANCH = "-/-"
EDGE_AMBIGUOUS = "-?-"
EDGE_SEPS = (EDGE_DIRECTED, EDGE_BRANCH, EDGE_AMBIGUOUS)


def _parse_edge_token(token: str) -> Tuple[str, str, str]:
    """Split a token like 'A->-B' into (A, B, sep). Raises on unknown format."""
    for sep in EDGE_SEPS:
        if sep in token:
            left, right = token.split(sep, 1)
            return left.strip(), right.strip(), sep
    raise ValueError(f"unrecognized MASTRO edge token: {token!r}")


def _parse_patient_line(line: str):
    """Parse one MASTRO line into (directed_edges, mutations).

    Returns:
        directed_edges : list[(str, str)] — only `->-` edges
        mutations      : set[str] — all mutations appearing in this patient
    """
    directed = []
    mutations: set = set()
    for tok in line.strip().split():
        if not tok:
            continue
        a, b, sep = _parse_edge_token(tok)
        mutations.update([a, b])
        if sep == EDGE_DIRECTED:
            directed.append((a, b))
    return directed, mutations


def _build_one_tree(
    directed_edges: List[Tuple[str, str]],
    mutations_in_patient: set,
    gene_to_idx: dict,
    m: int,
) -> nx.DiGraph:
    """Reduce the patient's directed transitive-closure graph to the tree, then
    walk it from the (implicit) empty root."""
    # Directed graph over mutations; nodes from `mutations_in_patient` so that
    # singleton mutations (no -> edges) still appear and become roots.
    G = nx.DiGraph()
    G.add_nodes_from(mutations_in_patient)
    G.add_edges_from(directed_edges)

    # If the directed subgraph contains a cycle (shouldn't happen for a valid
    # MASTRO transitive closure), bail out with an empty tree rather than fail.
    if not nx.is_directed_acyclic_graph(G):
        return nx.DiGraph()

    # Transitive reduction: collapses the closure back to the underlying tree
    # (or forest, if multiple founders).
    G_red = nx.transitive_reduction(G)

    # Roots = mutations with no incoming directed edge in the reduced graph.
    roots = [n for n in G_red.nodes() if G_red.in_degree(n) == 0]

    T = nx.DiGraph()
    T.add_node(0, genotype=np.zeros(m, dtype=np.int8))
    next_id = 1

    # BFS from the implicit empty root: each mutation node becomes an event
    # with V_parent = genotype-so-far on this lineage.
    queue: deque = deque()
    for r in roots:
        if r in gene_to_idx:
            queue.append((r, 0, np.zeros(m, dtype=np.int8)))

    visited: set = set()  # MASTRO trees are forests of true trees; no re-visit

    while queue:
        cur_lbl, cur_id, V_cur = queue.popleft()
        if cur_lbl in visited:
            continue
        visited.add(cur_lbl)
        if cur_lbl not in gene_to_idx:
            continue
        j = gene_to_idx[cur_lbl]
        if V_cur[j] == 1:
            # Already have this gene on the lineage — skip (parallel evolution
            # of the same gene). Should be rare in MASTRO.
            continue
        V_new = V_cur.copy()
        V_new[j] = 1
        T.add_node(next_id, genotype=V_new)
        T.add_edge(cur_id, next_id, mutation=int(j))
        new_id = next_id
        next_id += 1
        for child in G_red.successors(cur_lbl):
            queue.append((child, new_id, V_new))

    return T


def build_mastro_trees(
    txt_path: Path,
) -> Tuple[List[nx.DiGraph], List[str], dict]:
    """Load MASTRO trees-aml.txt and return (trees, gene_names, stats).

    Each non-empty line in the file is one patient. Lines with no directed
    edges (e.g., a single `-/-` token) yield no training signal but still
    register their mutations in the gene panel.
    """
    txt_path = Path(txt_path)
    raw_lines = [ln for ln in txt_path.read_text().splitlines() if ln.strip()]

    # Pass 1: gene panel = union of all mutations seen anywhere
    parsed = []
    all_genes: set = set()
    for line in raw_lines:
        directed, mutations = _parse_patient_line(line)
        parsed.append((directed, mutations))
        all_genes.update(mutations)
    gene_names = sorted(all_genes)
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    m = len(gene_names)

    # Pass 2: build trees
    trees: List[nx.DiGraph] = []
    n_empty = 0
    n_branching = 0
    n_total_edges = 0
    for pat_idx, (directed, mutations) in enumerate(parsed):
        T = _build_one_tree(directed, mutations, gene_to_idx, m)
        if T.number_of_edges() == 0:
            n_empty += 1
            continue
        T.graph["patient_idx"] = int(pat_idx)
        trees.append(T)
        n_total_edges += T.number_of_edges()
        if any(T.out_degree(n) > 1 for n in T.nodes()):
            n_branching += 1

    stats = {
        "n_trees": len(trees),
        "n_patients": len(raw_lines),
        "n_empty_trees": n_empty,
        "n_total_edges": n_total_edges,
        "n_branching_trees": n_branching,
        "n_genes": m,
    }
    return trees, gene_names, stats
