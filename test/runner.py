
import time
import numpy as np
import pandas as pd
from utils import save_data

# TODO: Define a common interface for algorithms (input and output)

# Run a single instance of the algorithm on the graph and k
def single_run(graph, algorithm, graph_name, algorithm_name, k):
    start = time.perf_counter() # Measure execution time
    result = algorithm(graph, k)
    execution_time = time.perf_counter() - start
    return {
        "graph": graph_name,
        "algorithm": algorithm_name,
        "k": k,
        "estimate": result["estimate"],
        "execution_time": execution_time
    }

# Run the algorithm multiple times and collect results
def multiple_runs(graph, algorithm, graph_name, algorithm_name, k, num_runs=10):
    results = []

    for run in range(num_runs):
        result = {"iteration": run + 1} | single_run(graph, algorithm, graph_name, algorithm_name, k)
        results.append(result)

    return results

# Run experiments for all combinations of graphs and algorithms
def experiment(graphs, algorithms, k, num_runs=10):
    all_results = []

    for graph_name, graph in graphs.items():
        for algorithm_name, algorithm in algorithms.items():
            print(f"Running {algorithm_name} on {graph_name}...")
            for k_val in k:
                results = multiple_runs(graph, algorithm, graph_name, algorithm_name, k_val, num_runs)
                all_results.extend(results)

    df = pd.DataFrame(all_results)
    print(df)
    return df





def mock_alg1(graph, k):
    time.sleep(0.1)  # Simulate some computation time
    return {"estimate": [np.random.normal(43, 5), np.random.normal(3, 5), np.random.normal(4, 5), np.random.normal(10, 5)]}  # Mock result

def mock_alg2(graph, k):
    time.sleep(0.2)  # Simulate some computation time
    return {"estimate": [np.random.normal(332, 10), np.random.normal(32, 10), np.random.normal(100, 10), np.random.normal(3, 10)]}  # Mock result

if __name__ == "__main__":
    datasets={
        "bio-celegans":"../data/bio-celegans/bio-celegans.mtx",
        "bio-diseasome":"../data/bio-disease/bio-disease.mtx",
        "bio-yeast":"../data/bio-yeast/bio-yeast.mtx"
    }

    algorithms = {
        "mock_algorithm1": mock_alg1,
        "mock_algorithm2": mock_alg2
    }

    k=[3, 4]  # Size of the motifs

    raw_results = experiment(datasets, algorithms, k)
    save_data(raw_results, "../output/raw_results.csv")
    