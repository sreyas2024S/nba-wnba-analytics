import json
import csv
import re
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# A. Configure directories

results_dir = Path("results")
figures_dir = Path("figures")

figures_dir.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# B. Load results

with open(results_dir / "kmeans_results.json") as f:
    kmeans = json.load(f)

with open(results_dir / "gmm_results.json") as f:
    gmm = json.load(f)

with open(results_dir / "gmm_plot_sample.csv") as f:
    sample = list(csv.DictReader(f))

with open(results_dir / "gmm_confidence_histogram.csv") as f:
    histogram = list(csv.DictReader(f))

with open(results_dir / "cluster_contingency.csv") as f:
    contingency = list(csv.DictReader(f))

colors = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#AA3377"
]

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        figures_dir / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

# C. Silhouette analysis

rows = kmeans["search_results"]

ks = [r["k"] for r in rows]
silhouettes = [r["silhouette"] for r in rows]
wcss = [r["wcss"] for r in rows]

best_k = kmeans["best_k"]

plt.figure(figsize=(8, 5))

plt.plot(
    ks,
    silhouettes,
    marker="o",
    linewidth=2
)

plt.axvline(
    best_k,
    linestyle="--",
    color="red",
    label=f"Selected k = {best_k}"
)

plt.xticks(ks)
plt.xlabel("Number of clusters (k)")
plt.ylabel("Silhouette score")
plt.title("K-means Silhouette Analysis")
plt.legend()

save_plot("phase4_silhouette.png")

# D. WCSS elbow analysis

plt.figure(figsize=(8, 5))

plt.plot(
    ks,
    np.array(wcss) / 1e6,
    marker="o",
    linewidth=2
)

plt.axvline(
    best_k,
    linestyle="--",
    color="red",
    label=f"Silhouette-selected k = {best_k}"
)

plt.xticks(ks)
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (millions)")
plt.title("K-means Elbow Analysis")
plt.legend()

save_plot("phase4_wcss.png")

# E. Prepare sampled shot coordinates

x = np.array([
    float(r["xLegacy"]) / 10
    for r in sample
])

y = np.array([
    float(r["yLegacy"]) / 10
    for r in sample
])

km_labels = np.array([
    int(r["kmeans_cluster"])
    for r in sample
])

gm_labels = np.array([
    int(r["gmm_cluster"])
    for r in sample
])

# F. K-means and GMM spatial plots

for name, labels, display_name in [
    ("kmeans", km_labels, "K-means"),
    ("gmm", gm_labels, "Gaussian Mixture Model")
]:

    plt.figure(figsize=(8, 9))

    for cluster in range(best_k):

        mask = labels == cluster

        plt.scatter(
            x[mask],
            y[mask],
            s=9,
            alpha=0.45,
            color=colors[cluster],
            label=f"Cluster {cluster}"
        )

    plt.scatter(
        0, 0,
        color="black",
        marker="x",
        s=100,
        label="Basket"
    )

    plt.xlabel("Horizontal shot position (ft)")
    plt.ylabel("Vertical shot position (ft)")

    plt.title(
        f"{display_name}: Shot Location Clusters\n"
        f"Visualization sample: {len(sample):,} shots"
    )

    plt.axis("equal")
    plt.legend()

    save_plot(f"phase4_{name}_clusters.png")

# G. Cluster sizes

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5),
    sharey=True
)

for ax, data, title in [
    (axes[0], kmeans, "K-means"),
    (axes[1], gmm, "GMM")
]:

    profiles = data["cluster_profiles"]

    ax.bar(
        range(len(profiles)),
        [p["percentage"] for p in profiles],
        color=colors
    )

    ax.set_xticks(range(len(profiles)))
    ax.set_xlabel("Cluster")
    ax.set_title(title)

axes[0].set_ylabel("Percentage of all shots")

fig.suptitle("Cluster Size Comparison")

save_plot("phase4_cluster_sizes.png")

# H. Cluster shooting percentages

fig, axes = plt.subplots(
    1, 2,
    figsize=(11, 5),
    sharey=True
)

for ax, data, title in [
    (axes[0], kmeans, "K-means"),
    (axes[1], gmm, "GMM")
]:

    profiles = data["cluster_profiles"]

    rates = [
        p["made_rate"] * 100
        for p in profiles
    ]

    bars = ax.bar(
        range(len(profiles)),
        rates,
        color=colors
    )

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3
    )

    ax.set_ylim(0, 75)
    ax.set_xticks(range(len(profiles)))
    ax.set_xlabel("Cluster")
    ax.set_title(title)

axes[0].set_ylabel("Made-shot percentage")

fig.suptitle("Shooting Percentage by Cluster")

save_plot("phase4_cluster_made_rates.png")

# I. Cluster assignment contingency matrix

matrix = np.zeros(
    (best_k, best_k),
    dtype=np.int64
)

for row in contingency:

    i = int(row["kmeans_cluster"])
    j = int(row["gmm_cluster"])

    matrix[i, j] = int(row["count"])

normalized = matrix / matrix.sum(
    axis=1,
    keepdims=True
)

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(
    normalized,
    cmap="Blues",
    vmin=0,
    vmax=1
)

for i in range(best_k):
    for j in range(best_k):

        value = normalized[i, j]

        ax.text(
            j,
            i,
            f"{matrix[i, j]:,}\n{value:.1%}",
            ha="center",
            va="center",
            color="white" if value > 0.5 else "black",
            fontsize=10
        )

ax.set_xticks(range(best_k))
ax.set_yticks(range(best_k))

ax.set_xlabel("GMM cluster")
ax.set_ylabel("K-means cluster")

ax.set_title(
    "Cluster Assignment Comparison\n"
    f'Adjusted Rand Index = {gmm["adjusted_rand_index"]:.4f}'
)

ax.grid(False)

fig.colorbar(
    image,
    ax=ax,
    label="Proportion within K-means cluster"
)

save_plot("phase4_cluster_contingency.png")

# J. GMM membership confidence

lower = np.array([
    float(r["lower_bound"])
    for r in histogram
])

upper = np.array([
    float(r["upper_bound"])
    for r in histogram
])

counts = np.array([
    int(r["count"])
    for r in histogram
])

plt.figure(figsize=(9, 5))

plt.bar(
    lower,
    counts / 1e6,
    width=upper - lower,
    align="edge",
    edgecolor="white"
)

plt.axvline(
    gmm["confidence_statistics"]["mean_confidence"],
    color="red",
    linestyle="--",
    label="Mean confidence"
)

plt.xlabel("Maximum membership probability")
plt.ylabel("Number of shots (millions)")
plt.title("Distribution of GMM Assignment Confidence")
plt.legend()

save_plot("phase4_gmm_confidence.png")

# K. Soft assignments for example shots

ordered = sorted(
    sample,
    key=lambda r: float(r["confidence"])
)

indices = np.linspace(
    0,
    len(ordered) - 1,
    10
).astype(int)

examples = [ordered[i] for i in indices]

positions = np.arange(len(examples))
bottom = np.zeros(len(examples))

plt.figure(figsize=(11, 6))

for cluster in range(best_k):

    probabilities = np.array([
        float(r[f"probability_{cluster}"])
        for r in examples
    ])

    plt.bar(
        positions,
        probabilities,
        bottom=bottom,
        color=colors[cluster],
        label=f"Cluster {cluster}"
    )

    bottom += probabilities

plt.xticks(
    positions,
    [f"Shot {i + 1}" for i in positions]
)

plt.xlabel("Example shots ordered by confidence")
plt.ylabel("Membership probability")
plt.ylim(0, 1)
plt.title("GMM Soft Membership Assignments")
plt.legend()

save_plot("phase4_soft_assignments.png")

# L. EM log-likelihood history

history_path = results_dir / "gmm_em_history.txt"

with open(history_path) as f:
    history = f.read()

matches = re.findall(
    r'logLikelihood@iter\**(\d+)\**"\s*:\s*([-+\d.eE]+)',
    history
)

if not matches:
    raise ValueError(
        "No EM iterations found in gmm_em_history.txt"
    )

iteration_values = {
    int(i): float(value)
    for i, value in matches
}

iterations = sorted(iteration_values)

likelihoods = [
    iteration_values[i] / 1e6
    for i in iterations
]

plt.figure(figsize=(9, 5))

plt.plot(
    iterations,
    likelihoods,
    marker="o",
    markersize=4
)

plt.xlabel("EM iteration")
plt.ylabel("Log-likelihood (millions)")
plt.title("GMM EM Optimization History")

save_plot("phase4_em_likelihood.png")

# M. Compare silhouette scores

plt.figure(figsize=(7, 5))

bars = plt.bar(
    ["K-means", "GMM"],
    [
        kmeans["best_silhouette"],
        gmm["gmm_silhouette"]
    ],
    color=["#4477AA", "#228833"]
)

plt.bar_label(
    bars,
    fmt="%.4f",
    padding=4
)

plt.ylim(0, 1)
plt.xlabel("Clustering algorithm")
plt.ylabel("Silhouette score")
plt.title("Clustering Separation Comparison")

save_plot("phase4_method_comparison.png")

# N. Export comparison table

with open(
    results_dir / "clustering_comparison.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "metric",
        "kmeans",
        "gmm"
    ])

    writer.writerows([
        [
            "Observations represented",
            kmeans["total_rows"],
            gmm["total_rows"]
        ],
        [
            "Training feature vectors",
            kmeans["total_rows"],
            gmm["unique_training_vectors"]
        ],
        [
            "Clusters",
            best_k,
            gmm["k"]
        ],
        [
            "Silhouette",
            kmeans["best_silhouette"],
            gmm["gmm_silhouette"]
        ],
        [
            "Assignment type",
            "Hard",
            "Soft"
        ]
    ])

# O. Finish

files = sorted(
    figures_dir.glob("phase4_*.png")
)

print("Phase IV figures:", len(files))

for file in files:
    print(file)

print("PHASE IV VISUALIZATIONS COMPLETE")
