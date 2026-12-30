import pandas as pd
import numpy as np
import math
from scipy.stats import t, ttest_ind
import matplotlib
matplotlib.use('Agg')  # Use a non-interactive backend for plotting
import matplotlib.pyplot as plt
from utils import save_data, load_data
import ast

# TODO: implement a comparison of errors based on the range of the exact counts (e.g., low, medium, high) to see if the error is more pronounced in certain ranges

# Compute the mean, standard deviation, and 95% confidence interval for each group of results
def aggregated_data(results, metrics):
    results["estimate"] = results["estimate"].apply(ast.literal_eval)
    grouped = results.groupby(["graph", "algorithm", "k"])

    #summary = grouped[metrics].agg(["mean", "median", "var", "std"]).reset_index()

    # Calculate 95% confidence interval for the mean
    confidence_intervals = []
    summary_rows = []

    for (graph_name, algorithm_name, k_val), group in grouped:
        row = {
            "graph": graph_name,
            "algorithm": algorithm_name,
            "k": k_val
        }
        ci_row = row.copy()
        for metric in metrics:
            if metric == "estimate":
                values = np.vstack(group[metric].to_numpy())
                for i in range(values.shape[1]):
                    name = f"g_{i}"
                    column = values[:, i]
                    row[name] = {
                        "mean": float(np.mean(column)),
                        "median": float(np.median(column)),
                        "var": float(np.var(column, ddof=1)),
                        "std": float(np.std(column, ddof=1))
                    }
                    n = len(column)
                    mean = np.mean(column)
                    std = np.std(column, ddof=1)
                    if n > 1:
                        margin = t.ppf(0.975, n - 1) * std / np.sqrt(n)  # 95% CI using t-distribution
                        ci_row[name] = np.array([mean - margin, mean + margin])
                    else:
                        ci_row[name] = np.array([None, None])
            else:
                column = group[metric]
                n = len(column)
                row[metric] = {
                    "mean": float(column.mean()),
                    "median": float(column.median()),
                    "var": float(column.var()),
                    "std": float(column.std())
                }
                if n > 1:
                    mean = column.mean()
                    std = column.std()
                    margin = t.ppf(0.975, n - 1) * std / np.sqrt(n)  # 95% CI using t-distribution
                    ci_row[metric] = np.array([mean - margin, mean + margin])
                else:
                    ci_row[metric] = np.array([None, None])

        summary_rows.append(row)
        confidence_intervals.append(ci_row)

    return {
        "summary": pd.DataFrame(summary_rows),
        "ci": pd.DataFrame(confidence_intervals)
    }

# Generate boxplots for each metric across different algorithms for each graph
def compare_boxplots(results, metrics):
    grouped = results.groupby(["graph", "k"])
    for (graph_name, k_val), group in grouped:
        for metric in metrics:
            plt.figure()
            alg_g = group.groupby("algorithm")
            plt.boxplot([alg[metric].values for _, alg in alg_g], tick_labels=alg_g.groups.keys())
            plt.ylabel(metric)
            plt.xlabel("Algorithms")
            plt.title(f"Compare {metric} for {graph_name} with k={k_val}")
            print(f"Saving boxplot for {graph_name}-{k_val}-{metric}")
            plt.savefig(f'../output/{graph_name}_{k_val}_{metric}_boxplot.png')
            plt.close()

# Perform hypothesis testing between two algorithms for a given metric
def hypothesis_test(results, algorithm1_name, algorithm2_name, metric): # Use Welch's t-test for unequal variances
    g_list = results["graph"].unique()
    k_list = results["k"].unique()
    p_values = []
    print(f"Performing hypothesis testing between {algorithm1_name} and {algorithm2_name} for metric: {metric}")
    for graph_name in g_list:
        for k in k_list:
            data_A = results[(results["graph"] == graph_name) & (results["k"] == k) & (results["algorithm"] == algorithm1_name)][metric].values
            data_B = results[(results["graph"] == graph_name) & (results["k"] == k) & (results["algorithm"] == algorithm2_name)][metric].values
            _, p_value = ttest_ind(data_A, data_B, equal_var=False)
            p_values.append({
                "graph": graph_name,
                "k": k,
                "p_value": p_value
            })
            print(f"Testing in {graph_name} with k = {k}: p-value: {p_value}")
    return p_values

# Returns vector of estimates for a given algorithm, graph, and k value from a summary
def get_vectors(results, graph_name, algorithm_name, k_val):
    vector = []
    filtered = results[(results["graph"] == graph_name) & (results["algorithm"] == algorithm_name) & (results["k"] == k_val)]
    if filtered.empty:
        return None
    else:
        for col in filtered.columns:
            if col.startswith("g_"):
                value = filtered[col].iloc[0]
                if pd.notna(value):
                    mean = ast.literal_eval(value)["mean"]
                    if pd.notna(mean):
                        vector.append(mean)
        return vector

# Compute difference between vectors and Mean Absolute Error (MAE)
def vector_metrics(vec1, vec2):
    diff = np.array(vec2) - np.array(vec1)
    mae = np.mean(np.abs(diff))
    relative_error = np.abs(diff) / np.where(np.array(vec1) != 0, np.array(vec1), np.nan)
    return diff, mae, relative_error

def pairwise_compare_estimates_with_exact(results, exact_algorithm, algorithm_name):
    g_list = results["graph"].unique()
    k_list = results["k"].unique()
    stats = []
    for graph_name in g_list:
        for k in k_list:
            vec1 = get_vectors(results, graph_name, exact_algorithm, k)
            vec2 = get_vectors(results, graph_name, algorithm_name, k)
            diff, mae, relative_error = vector_metrics(vec1, vec2)
            print("-----------------------")
            print(f"Graph: {graph_name}, k: {k}, between {exact_algorithm} and {algorithm_name}")
            print(f"Difference vector: {diff}")
            print(f"Relative error: {relative_error}")
            print(f"Mean absolute error: {mae}")
            stats.append({
                "graph": graph_name,
                "k": k,
                "mae": mae,
                "diff_vector": diff,
                "relative_error": relative_error
            })
    return stats

def estimate_comparison_plots(results, algs):
    g_list = results["graph"].unique()
    k_list = results["k"].unique()
    vectors = {}
    print("\n")
    for graph_name in g_list:
        for k in k_list:
            plt.figure()
            for alg in algs:
                vec = get_vectors(results, graph_name, alg, k)
                if vec is not None:
                    vectors[alg] = vec
            if not vectors:
                continue
            n_graphlets = len(next(iter(vectors.values())))
            n_algs = len(vectors)
            x = np.arange(n_graphlets)
            width = 0.8 / n_algs
            plt.figure()
            for i, (alg, vec) in enumerate(vectors.items()):
                offset = (i - (n_algs - 1) / 2) * width
                plt.bar(x + offset, vec, width=width, label=alg)
            plt.title(f"Estimate Comparison for {graph_name} with k={k}")
            plt.xlabel("Graphlet Index")
            plt.ylabel("Estimated Count")
            plt.xticks(x, [f"g_{i}" for i in x])
            plt.legend()
            plt.grid(axis="y", alpha=0.3)
            plt.tight_layout()
            plt.savefig(f"../output/{graph_name}_{k}_estimate_comparison.png")
            plt.close()
            print(f"Saving estimate comparison plot for {graph_name}-{k}")

if __name__ == "__main__":
    metrics = [
        "execution_time",
        "estimate"
    ]
    results = aggregated_data(load_data("../output/raw_results.csv"), metrics)
    save_data(results["summary"], "../output/summary_results.csv")
    save_data(results["ci"], "../output/confidence_intervals.csv")
    print("\nSummary:\n")
    print(results["summary"])
    print("\n95% CI:\n")
    print(results["ci"])
    print("\nGenerating Box Plots:\n")
    compare_boxplots(load_data("../output/raw_results.csv"), ["execution_time"])
    print("\nHypothesis Testing:\n")
    hypothesis_results = hypothesis_test(load_data("../output/raw_results.csv"), "ESU", "MOTIVO", "execution_time")
    print("\nEstimates Comparison:\n")
    stats = pairwise_compare_estimates_with_exact(load_data("../output/summary_results.csv"), "ESU", "MOTIVO")
    estimate_comparison_plots(load_data("../output/summary_results.csv"), ["ESU", "MOTIVO"])