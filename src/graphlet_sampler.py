import random
from collections import defaultdict

import graph_tool as gt
from graph_tool import clustering


# TODO: Generate probability distribution learned over a random graph for a smoke test

def _local_search(
    g: gt.Graph,
    seed: gt.Vertex,
    graphlet: gt.Graph,
    prob_map: dict[gt.Vertex, list[float]],
) -> gt.Graph:
    """TODO: Implement the following pseudocode:
    V' <- {v}; E' <- {}
    l <- something like 2 - Pr[v]; increase search width with uncertainty
    while |V'| != min{l*|graphlet nodes|, |V|} do
        v' <- v sampled according to weights over neighbors of V'
        E' <- E' u cut(V', {v'}); V' <- V' u {v'}
    return (V', E')"""
    pass


def heuristic_count(
    g: gt.Graph,
    prob_map: dict[gt.Vertex, list[float]],
    graphlets: list[gt.Graph],
    num_roots: int,
) -> defaultdict[gt.Graph, int]:
    """Counts a sample of subgraphs induced on G by each graphlet.
    Randomly samples ``num_roots`` subgraphs per graphlet in ``graphlets`` according to
    a learned probability distribution over the vertices of ``g``. ``num_roots`` should
    be set high enough to obtain a decent sample, but not so high as to compete in work
    done with a uniform graphlet-agnostic search algorithm.
    NOTE: This is an unoptimized implementation, only for a proof of concept."""
    graphlet_counts = defaultdict(int)
    for i, graphlet in enumerate(graphlets):
        h_weights = [weights[i] for weights in prob_map.values()]
        seeds = random.choices(list(prob_map.keys()), weights=h_weights, k=num_roots)

        for seed in seeds:
            subgraph = _local_search(g, seed, graphlet, prob_map)
            _, count = clustering.motifs(
                g=gt.GraphView(subgraph, directed=False),
                k=4,
                motif_list=[graphlet],
            )
            # Safety check in case motifs() behaves differently for single motif
            count = count[0] if hasattr(count, '__iter__') else count
            graphlet_counts[graphlet] += count

    return graphlet_counts
