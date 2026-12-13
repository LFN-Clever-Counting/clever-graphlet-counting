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
    grouped = results.groupby("graph")
    for graph_name, group in grouped:
        for metric in metrics:
            plt.figure()
            alg_g = group.groupby("algorithm")
            plt.boxplot([alg[metric].values for _, alg in alg_g], tick_labels=alg_g.groups.keys())
            plt.ylabel(metric)
            plt.xlabel("Algorithms")
            plt.title(f"Compare {metric} in Algorithms")
            print(f"Saving boxplot for {graph_name}-{metric}")
            plt.savefig(f'../output/{graph_name}_{metric}_boxplot.png')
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

"""
def relative_error(results, exact_algorithm):
    results.columns = (["graph", "algorithm"] + [f"{col[0]}_{col[1]}" for col in results.columns[2:]])
    exact_counts = (results[results["algorithm"] == exact_algorithm][["graph", "estimate_mean"]].rename(columns={"estimate_mean": "exact_count"}))
    approximate = results[results["algorithm"] != exact_algorithm][["graph", "algorithm", "estimate_mean"]].copy()
    approximate = approximate.merge(exact_counts, on="graph", how="left")
    approximate["absolute_error"] = (approximate["estimate_mean"] - approximate["exact_count"]).abs()
    approximate["relative_error"] = (approximate["absolute_error"] / approximate["exact_count"].abs().replace(0, float("nan")))
    print(approximate)
    return approximate
"""

# Returns vector of estimates for a given algorithm, graph, and k value from a summary
def get_vectors(results, graph_name, algorithm_name, k_val):
    vector = []
    filtered = results[(results["graph"] == graph_name) & (results["algorithm"] == algorithm_name) & (results["k"] == k_val)]
    if filtered.empty:
        return None
    else:
        for col in filtered.columns:
            if col.startswith("g_"):
                vector.append(filtered[col].apply(ast.literal_eval).iloc[0]["mean"])
        return vector

# Compute difference between vectors and Mean Absolute Error (MAE)
def vector_metrics(vec1, vec2):
    diff = np.array(vec1) - np.array(vec2)
    mae = np.mean(np.abs(diff))
    return diff, mae

def compare_estimates(results, algorithm1_name, algorithm2_name):
    g_list = results["graph"].unique()
    k_list = results["k"].unique()
    stats = []
    for graph_name in g_list:
        for k in k_list:
            vec1 = get_vectors(results, graph_name, algorithm1_name, k)
            vec2 = get_vectors(results, graph_name, algorithm2_name, k)
            diff, mae = vector_metrics(vec1, vec2)
            print(f"Graph: {graph_name}, k: {k}, MAE between {algorithm1_name} and {algorithm2_name}: {mae}")
            print(f"Difference vector: {diff}")
            stats.append({
                "graph": graph_name,
                "k": k,
                "mae": mae,
                "diff_vector": diff
            })
    return stats

if __name__ == "__main__":
    metrics = [
        "estimate",
        "execution_time"
    ]
    results = aggregated_data(load_data("../output/raw_results.csv"), metrics)
    save_data(results["summary"], "../output/summary_results.csv")
    save_data(results["ci"], "../output/confidence_intervals.csv")
    print("\nSummary:\n")
    print(results["summary"])
    print("\n95% CI:\n")
    print(results["ci"])
    #compare_boxplots(load_data("../output/raw_results.csv"), metrics)
    print("\nHypothesis Testing:\n")
    hypothesis_results = hypothesis_test(load_data("../output/raw_results.csv"), "mock_algorithm1", "mock_algorithm2", "execution_time")
    #print("\nRelative Errors:\n")
    #errors = relative_error(load_data("../output/summary_results.csv", header=[0, 1]), "mock_algorithm1")
    print("\nEstimates Comparison:\n")
    stats = compare_estimates(load_data("../output/summary_results.csv"), "mock_algorithm1", "mock_algorithm2")