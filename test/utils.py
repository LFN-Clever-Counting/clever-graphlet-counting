import pandas as pd

# Save the results to a CSV file
def save_data(results, output_path):
    results.to_csv(output_path, index=False)

# Load the results from a CSV file
def load_data(file_path, header=0):
    return pd.read_csv(file_path, header=header)