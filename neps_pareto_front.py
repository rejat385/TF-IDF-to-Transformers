from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from automl.pareto import pareto, nDS

"""
Generates visualizations and logs for analyzing NEPS Hyperband search results.
This script:
- Loads NEPS summary from CSV
- Computes non-dominated fronts using Pareto optimization
- Plots Pareto front, tuning time vs. accuracy, and a heatmap of accuracy vs. budget
- Saves plots to the figures directory
"""


plt.style.use('default')  # Force white background

# --------------------- SETUP ---------------------
neps_path = Path("neps_runs")
summary_path = neps_path / "summary" / "full.csv"
pareto_out_path = neps_path / "summary" / "pareto_format.csv"
figures_dir = Path("figures")
figures_dir.mkdir(exist_ok=True)

# --------------------- LOAD & FORMAT ---------------------
df_full = pd.read_csv(summary_path)
df_success = df_full[df_full["state"] == "success"].copy()

# Sanitize column names (dot to underscore)
df_success.columns = df_success.columns.str.replace('.', '_')

# Prepare cost matrix and config IDs
cost_matrix = df_success[['objective_to_minimize', 'cost']].to_numpy()
config_ids = df_success['id'].to_numpy()

# --------------------- LOGGING nDS ---------------------
print("\n--- nDS (Non-Dominated Sorting) Fronts ---")
nds_fronts = nDS(cost_matrix)
max_index = len(df_success)

for i, front in enumerate(nds_fronts):
    print(f"Front {i + 1}:")
    front_flat = np.array(front).flatten().astype(int)

    for idx in front_flat:
        if 0 <= idx < max_index:
            row = df_success.iloc[idx]
            print(f"    ID: {row['id']}, Objective: {row['objective_to_minimize']:.4f}, Cost: {row['cost']:.4f}")
        else:
            print(f"    Skipped invalid index: {idx}")

# Iteratively extract Pareto fronts by masking out dominated solutions
# Manual Pareto Front Extraction
fronts = []
remaining_costs = cost_matrix.copy()
remaining_ids = config_ids.copy()

while len(remaining_costs) > 0:
    pareto_mask = pareto(remaining_costs)
    front_ids = remaining_ids[pareto_mask]
    fronts.append(front_ids.tolist())

    remaining_costs = remaining_costs[~pareto_mask]
    remaining_ids = remaining_ids[~pareto_mask]

print("--- Sorted Pareto Fronts (by Config ID) ---")
for i, front in enumerate(fronts):
    print(f"Front {i + 1}: {front}")
print("---------------------------------------------------------")

# Visualizes the first Pareto front (non-dominated configs) vs. all others
# X-axis: Objective to Minimize, Y-axis: Cost (log-scaled)
# --------------------- PLOT 1: Pareto Front (Zoomed & Log Cost) ---------------------
first_front_ids = fronts[0]
first_front_mask = np.isin(config_ids, first_front_ids)

pareto_front = cost_matrix[first_front_mask]
dominated = cost_matrix[~first_front_mask]
pareto_labels = config_ids[first_front_mask]

# Sort Pareto front by objective (column 0)
sort_idx = np.argsort(pareto_front[:, 0])
pareto_front = pareto_front[sort_idx]
pareto_labels = pareto_labels[sort_idx]

plt.figure(figsize=(8, 6))
plt.scatter(dominated[:, 0], dominated[:, 1], color='gray', label='Dominated', alpha=0.5)
plt.scatter(pareto_front[:, 0], pareto_front[:, 1], color='green', label='Pareto Front', zorder=5)
plt.plot(pareto_front[:, 0], pareto_front[:, 1], linestyle='--', color='green', zorder=4)

for i, (x, y) in enumerate(pareto_front):
    if 0.075 <= x <= 0.2:
        plt.annotate(str(pareto_labels[i]), (x + 0.002, y), fontsize=8)

plt.xlabel("Objective to Minimize (e.g. 1 - Accuracy)")
plt.ylabel("Cost (e.g. Tuning Time in sec)")
plt.title("Pareto Front from NEPS Hyperband Search")

plt.xlim(0.075, 0.2)
plt.yscale("log")
plt.grid(True, which="both", linestyle="-", linewidth=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(figures_dir / "plot_1_pareto_front_zoomed.png", dpi=300)
plt.close()

# Shows accuracy vs. tuning cost across all NEPS configurations
# Separate subplots for each AutoML approach
# --------------------- PLOT 2: Tuning Time vs Accuracy ---------------------
group_col = "config_approach"
df_success['accuracy'] = 100 * (1 - df_success['objective_to_minimize'])

unique_approaches = df_success[group_col].unique()
num_approaches = len(unique_approaches)
cols = 2
rows = (num_approaches + 1) // cols

fig, axs = plt.subplots(rows, cols, figsize=(12, 8), sharey=True)
axs = axs.flatten()

for i, approach in enumerate(unique_approaches):
    ax = axs[i]
    group_df = df_success[df_success[group_col] == approach]
    group_df_sorted = group_df.sort_values(by="cost")

    ax.plot(group_df_sorted["cost"], group_df_sorted["accuracy"], marker='o', linestyle='-')
    ax.set_title(f"{approach}")
    ax.set_xlabel("Tuning Time (minutes)")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True)

    min_cost, max_cost = group_df_sorted["cost"].min(), group_df_sorted["cost"].max()
    ax.set_xlim(left=0, right=max_cost * 1.05)

# Turn off unused subplots
for j in range(i + 1, len(axs)):
    axs[j].axis("off")

fig.suptitle("Tuning Time vs Accuracy by Approach", fontsize=14)
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig(figures_dir / "plot_2_tuning_vs_accuracy_subplots_adjusted.png", dpi=300)
plt.close()

# Heatmap comparing validation accuracy vs. budget levels
# Aggregated by encoding approach and cost quantiles
# --------------------- PLOT 3: Accuracy vs Budget Heatmap ---------------------
df_success['budget_bin'] = pd.qcut(df_success['cost'], q=3, labels=['Low', 'Med', 'High'])

pivot = df_success.pivot_table(
    index=group_col,
    columns='budget_bin',
    values='accuracy',
    aggfunc='mean'
)

plt.figure(figsize=(8, 6))
sns.heatmap(
    pivot,
    annot=True,
    cmap='YlGnBu',
    fmt=".1f",
    cbar_kws={'label': 'Mean Validation Accuracy (%)'}
)

plt.xlabel("Search Budget (Quantile Based)")
plt.ylabel("Text Encoding Approach")
plt.title("Mean Validation Accuracy vs Tuning Budget per Approach")
plt.xticks(rotation=0)
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(figures_dir / "plot_3_accuracy_vs_budget_heatmap.png", dpi=300)
plt.close()

print("All NEPS plots saved in:", figures_dir.resolve())
