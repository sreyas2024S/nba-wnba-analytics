import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import csv
import json
import os
import time

start = time.time()

os.makedirs("figures", exist_ok=True)

# A. Load results

def load_json(filename):
    with open("results/" + filename) as f:
        return json.load(f)

def load_csv(filename):
    with open("results/" + filename) as f:
        return list(csv.DictReader(f))

def load_matrix(filename):
    with open("results/" + filename) as f:
        reader = csv.reader(f)
        names = next(reader)[1:]
        matrix = np.array([
            [float(x) for x in row[1:]]
            for row in reader
        ])
    return names, matrix

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        "figures/" + filename + ".png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print("Saved:", filename, flush=True)

# B. PCA scree and cumulative variance plots

for name in ["classification", "regression"]:

    rows = load_csv(name + "_pca.csv")

    components = [
        int(r["component"]) for r in rows
    ]

    explained = [
        float(r["explained_variance"])
        for r in rows
    ]

    cumulative = [
        float(r["cumulative_variance"])
        for r in rows
    ]

    plt.figure(figsize=(10, 5))
    plt.bar(components, explained)

    plt.xlabel("Principal component")
    plt.ylabel("Explained variance ratio")
    plt.title(name.title() + " PCA Scree Plot")
    plt.grid(axis="y", alpha=0.2)

    save_plot(name + "_pca_scree")

    plt.figure(figsize=(10, 5))
    plt.plot(components, cumulative)

    for threshold in [0.90, 0.95, 0.99]:

        plt.axhline(
            threshold,
            linestyle="--",
            label=str(int(threshold * 100)) + "%"
        )

    plt.xlabel("Number of principal components")
    plt.ylabel("Cumulative explained variance")
    plt.title(name.title() + " PCA Cumulative Variance")
    plt.legend()
    plt.grid(alpha=0.2)

    save_plot(name + "_pca_cumulative")

# C. Correlation and covariance heatmaps

for name in ["classification", "regression"]:

    for version in ["", "_selected"]:

        for matrix_type in ["correlation", "covariance"]:

            filename = (
                name + version + "_" + matrix_type
            )

            names, matrix = load_matrix(
                filename + ".csv"
            )

            plt.figure(figsize=(12, 10))

            if matrix_type == "correlation":

                plt.imshow(
                    matrix,
                    cmap="coolwarm",
                    vmin=-1,
                    vmax=1,
                    aspect="auto"
                )

            else:

                limit = np.nanmax(np.abs(matrix))

                plt.imshow(
                    matrix,
                    cmap="coolwarm",
                    vmin=-limit,
                    vmax=limit,
                    aspect="auto"
                )

            plt.colorbar(label=matrix_type.title())

            if len(names) <= 25:

                plt.xticks(
                    range(len(names)),
                    names,
                    rotation=90,
                    fontsize=7
                )

                plt.yticks(
                    range(len(names)),
                    names,
                    fontsize=7
                )

            else:

                plt.xlabel("Feature index")
                plt.ylabel("Feature index")

            plt.title(
                filename.replace("_", " ").title()
            )

            save_plot(filename)

# D. Numerical feature correlation heatmaps

features = load_json("feature_results.json")

for name in ["classification", "regression"]:

    names, matrix = load_matrix(
        name + "_correlation.csv"
    )

    numeric = features[name]["numeric_features"]

    indices = [
        names.index(feature)
        for feature in numeric
        if feature in names
    ]

    labels = [names[i] for i in indices]

    matrix = matrix[np.ix_(indices, indices)]

    plt.figure(figsize=(9, 7))

    plt.imshow(
        matrix,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )

    plt.colorbar(label="Pearson correlation")

    plt.xticks(
        range(len(labels)),
        labels,
        rotation=45,
        ha="right"
    )

    plt.yticks(range(len(labels)), labels)

    for i in range(len(labels)):

        for j in range(len(labels)):

            plt.text(
                j, i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center"
            )

    plt.title(
        name.title() + " Numerical Feature Correlations"
    )

    save_plot(name + "_numeric_correlation")

# E. VIF comparison

before = load_json("dimensionality_results.json")
after = load_json("feature_selection_results.json")

for name in ["classification", "regression"]:

    numeric = features[name]["numeric_features"]

    common = [
        feature for feature in numeric
        if feature in before[name]["vif"]
        and feature in after[name]["vif"]
        and isinstance(
            before[name]["vif"][feature],
            (int, float)
        )
        and isinstance(
            after[name]["vif"][feature],
            (int, float)
        )
    ]

    old_values = [
        before[name]["vif"][feature]
        for feature in common
    ]

    new_values = [
        after[name]["vif"][feature]
        for feature in common
    ]

    x = np.arange(len(common))

    plt.figure(figsize=(11, 6))

    plt.bar(
        x - 0.2,
        old_values,
        width=0.4,
        label="Before selection"
    )

    plt.bar(
        x + 0.2,
        new_values,
        width=0.4,
        label="After selection"
    )

    plt.axhline(
        5,
        linestyle="--",
        color="red",
        label="VIF threshold"
    )

    plt.xticks(x, common, rotation=45, ha="right")
    plt.ylabel("Variance inflation factor")
    plt.title(name.title() + " VIF Comparison")
    plt.legend()

    save_plot(name + "_vif_comparison")

# F. Random forest feature importance

importance = load_json("importance_results.json")

for name in ["classification", "regression"]:

    grouped = importance[name]["grouped_importance"]

    ordered = sorted(
        grouped.items(),
        key=lambda item: item[1]
    )

    labels = [item[0] for item in ordered]
    values = [item[1] * 100 for item in ordered]

    plt.figure(figsize=(10, 6))
    plt.barh(labels, values)

    plt.xlabel("Feature importance (%)")
    plt.title(
        name.title() + " Grouped Feature Importance"
    )

    save_plot(name + "_grouped_importance")

    top = importance[name]["importance"][:15]
    top = list(reversed(top))

    labels = [
        item["feature"].replace("_encoded_", ": ")
        for item in top
    ]

    values = [
        item["importance"] * 100 for item in top
    ]

    plt.figure(figsize=(11, 8))
    plt.barh(labels, values)

    plt.xlabel("Feature importance (%)")
    plt.title(
        name.title() + " Top 15 Features"
    )

    save_plot(name + "_top_importance")

# G. Classification class balance

cleaning = load_json("cleaning_results.json")

distribution = cleaning["class_distribution"]

labels = ["Made", "Missed"]

counts = [
    distribution["made"]["count"],
    distribution["missed"]["count"]
]

plt.figure(figsize=(7, 5))
plt.bar(labels, counts)

for i, count in enumerate(counts):

    plt.text(
        i,
        count,
        f"{count:,}\n({100*count/sum(counts):.2f}%)",
        ha="center",
        va="bottom"
    )

plt.ylim(0, max(counts) * 1.2)
plt.ylabel("Number of shots")
plt.title("Shot Result Class Distribution")

save_plot("classification_balance")

# H. Outlier distance distributions

outliers = load_json("outlier_results.json")

for name in ["classification", "regression"]:

    histogram = outliers[name]["train"]["histogram"]

    buckets = [
        row["distanceBucket"] for row in histogram
    ]

    counts = [
        row["count"] for row in histogram
    ]

    plt.figure(figsize=(10, 5))

    plt.bar(
        buckets,
        counts,
        width=1,
        align="edge"
    )

    plt.axvline(
        outliers[name]["threshold_distance"],
        linestyle="--",
        color="red",
        label="Outlier threshold"
    )

    plt.yscale("log")
    plt.xlabel("Mahalanobis distance")
    plt.ylabel("Number of observations")
    plt.title(name.title() + " Outlier Distribution")
    plt.legend()

    save_plot(name + "_outlier_distribution")

# I. Compare outliers by league

for name in ["classification", "regression"]:

    stats = outliers[name]["train"]["league_statistics"]

    labels = [row["league"] for row in stats]
    values = [row["percentage"] for row in stats]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, values)

    for i, value in enumerate(values):

        plt.text(
            i,
            value,
            f"{value:.2f}%",
            ha="center",
            va="bottom"
        )

    plt.ylim(0, max(values) * 1.2)
    plt.ylabel("Outlier percentage")
    plt.title(name.title() + " Outliers by League")

    save_plot(name + "_outliers_by_league")

# J. Compare training and testing outlier percentages

labels = ["Classification", "Regression"]

train_values = [
    outliers[name]["train"]["outlier_percentage"]
    for name in ["classification", "regression"]
]

test_values = [
    outliers[name]["test"]["outlier_percentage"]
    for name in ["classification", "regression"]
]

x = np.arange(len(labels))

plt.figure(figsize=(8, 5))

plt.bar(
    x - 0.2,
    train_values,
    width=0.4,
    label="Training"
)

plt.bar(
    x + 0.2,
    test_values,
    width=0.4,
    label="Testing"
)

plt.xticks(x, labels)
plt.ylabel("Outlier percentage")
plt.title("Training and Testing Outlier Comparison")
plt.legend()

save_plot("outlier_train_test_comparison")

# K. Report completion

print(
    "Runtime seconds:",
    time.time() - start,
    flush=True
)

print(
    "\nPHASE I VISUALIZATIONS COMPLETE",
    flush=True
)
