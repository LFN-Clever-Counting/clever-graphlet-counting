import subprocess
import tempfile
import sys
import time

import numpy as np
import pandas as pd

from pathlib import Path
from scipy.io import mmread

from graph_tool import Graph, clustering, spectral
from utils import mtx_to_motivo_txt, txt_to_motivo_binary, canonical_graphlet_key, counts_to_vector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.graph_loader import load_mtx

MOTIVO_DIR = PROJECT_ROOT / "external" / "motivo"
MOTIVO_BUILD = MOTIVO_DIR / "build"

sys.path.insert(0, str(MOTIVO_DIR / "scripts"))

from motivo_utils import signature_to_matrix

def motivo(graph_path, k, samples=100000):
    graph_path = Path(graph_path).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        text_path = tmp / "graph.txt"
        graph_basename = tmp / "graph"  # Path to the converted graph file
        output_basename = tmp / "output"# Path to the output file

        # Convert the graph to MOTIVO format
        mtx_to_motivo_txt(graph_path, text_path)
        txt_to_motivo_binary(text_path, graph_basename)

        # Execute MOTIVO
        cmd = [
            "bash",
            str(MOTIVO_DIR / "scripts" / "motivo.sh"),
            "-g", str(graph_basename),
            "-k", str(k),
            "-o", str(output_basename),
            "-s", str(samples),
            "-t", "1"   # Number of threads to use
        ]

        start = time.perf_counter() # Measure execution time
        subprocess.run(
            cmd,
            cwd=MOTIVO_BUILD,
            check=True
        )
        execution_time = time.perf_counter() - start

        results = pd.read_csv(
            str(output_basename) + ".csv",
            skipinitialspace=True
        )
        graphlet_counts = {}

        for _, row in results.iterrows():
            # Uniform output
            A = signature_to_matrix(row["motif"])
            key = canonical_graphlet_key(A)
            graphlet_counts[key] = float(row["est_occurrences"])

        return {"estimate": counts_to_vector(graphlet_counts, k), "execution_time": execution_time}

def ESU(graph_path, k):
    # Convert the graph to a graph-tool Graph object
    graph = load_mtx(graph_path, directed=False)

    start = time.perf_counter() # Measure execution time
    motifs_found, counts = clustering.motifs(graph, k)
    execution_time = time.perf_counter() - start

    graphlet_counts = {}

    for motif, count in zip(motifs_found, counts):
        # Uniform output
        A = spectral.adjacency(motif).toarray()
        key = canonical_graphlet_key(A)
        graphlet_counts[key] = float(count)

    return {"estimate": counts_to_vector(graphlet_counts, k), "execution_time": execution_time}