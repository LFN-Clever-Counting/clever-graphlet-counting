import time
import numpy as np
import pandas as pd
from utils import save_data
from wrappers import motivo, ESU

# TODO: Parallelize code

# Run a single instance of the algorithm on the graph and k
def single_run(graph, algorithm, graph_name, algorithm_name, k):
    
    result = algorithm(graph, k)
    
    return {
        "graph": graph_name,
        "algorithm": algorithm_name,
        "k": k,
        "estimate": result["estimate"],
        "execution_time": result["execution_time"]
    }

# Run the algorithm multiple times and collect results
def multiple_runs(graph, algorithm, graph_name, algorithm_name, k, num_runs=10):
    results = []

    for run in range(num_runs):
        print(f"Run {run + 1}/{num_runs} for {algorithm_name} on {graph_name} with k={k}")
        result = {"iteration": run + 1} | single_run(graph, algorithm, graph_name, algorithm_name, k)
        results.append(result)

    return results

# Run experiments for all combinations of graphs and algorithms
def experiment(graphs, algorithms, k, num_runs=10):
    print("---------------------- Starting Experiments----------------------")
    print(f"Starting experiments with {len(graphs)} graphs, {len(algorithms)} algorithms, and k values: {k}. Each combination will be run {num_runs} times.")
    all_results = []
    start = time.perf_counter() # Measure execution time
    for graph_name, graph in graphs.items():
        for algorithm_name, algorithm in algorithms.items():
            print(f"Running {algorithm_name} on {graph_name}...")
            for k_val in k:
                print(f"Running for k={k_val}...")
                results = multiple_runs(graph, algorithm, graph_name, algorithm_name, k_val, num_runs)
                all_results.extend(results)

    df = pd.DataFrame(all_results)
    print(df)
    end = time.perf_counter()
    print(f"Total execution time: {end - start} seconds")
    return df



if __name__ == "__main__":
    datasets={
        "bio-celegans":"../data/bio-celegans/bio-celegans.mtx",
        "bio-diseasome":"../data/bio-diseasome/bio-diseasome.mtx",
        "bio-yeast":"../data/bio-yeast/bio-yeast.mtx"
    }

    algorithms = {
        "ESU": ESU,
        "MOTIVO": motivo
    }

    k=[3, 4]  # Size of the motifs

    raw_results = experiment(datasets, algorithms, k, num_runs=10)
    save_data(raw_results, "../output/raw_results.csv")
    