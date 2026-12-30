import pandas as pd
import numpy as np
from itertools import product
from scipy.sparse.csgraph import connected_components
from functools import lru_cache
from itertools import permutations, combinations
import subprocess
from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

MOTIVO_DIR = PROJECT_ROOT / "external" / "motivo"
MOTIVO_BUILD = MOTIVO_DIR / "build"

from src.graph_loader import load_mtx

# Save the results to a CSV file
def save_data(results, output_path):
    results.to_csv(output_path, index=False)

# Load the results from a CSV file
def load_data(file_path, header=0):
    return pd.read_csv(file_path, header=header)

# Convert mtx file to txt format for MOTIVO
def mtx_to_motivo_txt(graph_path, output_path):
    g = load_mtx(graph_path, directed=False)

    with open(output_path, "w") as f:
        # Write number of vertices and edges
        f.write(f"{g.num_vertices()} {g.num_edges()}\n")

        # Write adjacency list for each vertex
        for v in g.vertices():
            neighbors = sorted(g.get_all_neighbors(v))
            degree = len(neighbors)
            line = " ".join(map(str, [degree, *neighbors]))
            f.write(line + "\n")

# Convert txt format to binary format for MOTIVO
def txt_to_motivo_binary(text_path, graph_basename):
    subprocess.run(
        [
            str(MOTIVO_BUILD / "bin" / "motivo-graph"),
            "--format", "NODE_DEGREE",
            "--input", str(Path(text_path).resolve()),
            "--output", str(Path(graph_basename).resolve())
        ],
        check=True
    )

# Convert an adjacency matrix to its canonical graphlet key. IMPORTANT: Works only for undirected graphs
def canonical_graphlet_key(A):
    A = np.asarray(A)
    k = A.shape[0]  # Number of vertices in the graphlet
    keys = []

    for p in permutations(range(k)): # Generate all permutations of vertex indices
        B = A[np.ix_(p, p)] # Permute the adjacency matrix according to the permutation p
        key = tuple(int(B[i, j]) for i in range(k) for j in range(i + 1, k)) # Create a tuple representation of the upper triangular part of the permuted adjacency matrix
        keys.append(key)

    return min(keys) # Return the lexicographically smallest key among all permutations, which serves as the canonical representation of the graphlet (could be any permutation)



# Return the list of canonical graphlet keys for a given size k. IMPORTANT: Works only for undirected graphs 
@lru_cache(maxsize=None)
def get_graphlet_keys(k):
    edges = list(combinations(range(k), 2)) # List of all possible edges in a complete graph of size k
    keys = set()

    for bits in product([0, 1], repeat=len(edges)): # Generate all possible combinations of edges (present or absent) for the graphlet
        # Create the adjacency matrix
        A = np.zeros((k, k), dtype=int)
        for (u, v), bit in zip(edges, bits):
            A[u, v] = bit
            A[v, u] = bit

        # Check if the graphlet is connected
        n_components = connected_components(A, directed=False, return_labels=False)
        if n_components == 1:
            keys.add(canonical_graphlet_key(A)) # Add the canonical key of the graphlet

    return tuple(sorted(keys))

# Return an array of graphlet counts in the order of canonical keys for a given size k
def counts_to_vector(counts, k):
    keys = get_graphlet_keys(k)
    return [float(counts.get(key, 0.0)) for key in keys] # Count is 0 if the graphlet is not present in the counts dictionary