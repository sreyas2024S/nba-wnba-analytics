import json
import csv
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

def load_json(filename):
    with open(results_dir / filename) as f:
        return json.load(f)

baseline = {
    **load_json("classification_baselines.json"),
    **load_json("advanced_baselines.json")
}

tuned = {
    **load_json("basic_tuning_results.json"),
    **load_json("ensemble_tuning_results.json"),
    **load_json("mlp_tuning_results.json")
}

models = [
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "gradient_boosted_trees",
    "mlp"
]

names = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "GBT",
    "MLP"
]

short_names = ["LR", "DT", "RF", "GBT", "MLP"]

colors = [
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#AA3377"
]

metrics = [
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "auc"
]

def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        figures_dir / filename,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

# C. Export final comparison table

with open(
    results_dir / "classification_comparison.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "model",
        "version",
        "split",
        *metrics
    ])

    for model, name in zip(models, names):

        for version, data in [
            ("baseline", baseline),
            ("tuned", tuned)
        ]:

            for split in ["train", "test"]:

                writer.writerow([
                    name,
                    version,
                    split,
                    *[
                        data[model][split][metric]
                        for metric in metrics
                    ]
                ])

# D. Compare all tuned metrics

x = np.arange(len(metrics))
width = 0.15

plt.figure(figsize=(12, 6))

for i, model in enumerate(models):

    values = [
        tuned[model]["test"][metric]
        for metric in metrics
    ]

    plt.bar(
        x + (i - 2) * width,
        values,
        width=width,
        label=names[i],
        color=colors[i]
    )

plt.xticks(
    x,
    ["Accuracy", "Precision", "Recall",
     "Specificity", "F1", "AUC"]
)

plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("Tuned Classifier Performance on Test Data")
plt.legend()

save_plot("phase3_model_comparison.png")

# E. Compare baseline and tuned AUC

x = np.arange(len(models))

plt.figure(figsize=(9, 5))

plt.bar(
    x - 0.18,
    [baseline[m]["test"]["auc"] for m in models],
    width=0.36,
    label="Baseline"
)

plt.bar(
    x + 0.18,
    [tuned[m]["test"]["auc"] for m in models],
    width=0.36,
    label="Tuned"
)

plt.xticks(x, short_names)
plt.ylim(0.5, 0.72)
plt.ylabel("Test AUC")
plt.title("Effect of Hyperparameter Tuning")
plt.legend()

save_plot("phase3_auc_improvement.png")

# F. Compare ROC curves

plt.figure(figsize=(8, 7))

for model, name, color in zip(
    models, names, colors
):

    with open(
        results_dir / f"{model}_tuned_roc.csv"
    ) as f:

        rows = list(csv.DictReader(f))

    fpr = [float(row["fpr"]) for row in rows]
    tpr = [float(row["tpr"]) for row in rows]

    auc = tuned[model]["test"]["auc"]

    plt.plot(
        fpr,
        tpr,
        color=color,
        linewidth=2,
        label=f"{name} (AUC = {auc:.4f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    "k--",
    label="Random classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves of Tuned Classifiers")
plt.legend(loc="lower right")

save_plot("phase3_roc_curves.png")

# G. Confusion matrices

for model, name in zip(models, names):

    cm = tuned[model]["test"]["confusion_matrix"]

    matrix = np.array([
        [cm["tn"], cm["fp"]],
        [cm["fn"], cm["tp"]]
    ])

    normalized = (
        matrix / matrix.sum(axis=1, keepdims=True)
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    for i in range(2):
        for j in range(2):

            value = normalized[i, j]

            ax.text(
                j,
                i,
                f"{matrix[i, j]:,}\n{value:.1%}",
                ha="center",
                va="center",
                color="white" if value > 0.5 else "black",
                fontsize=13
            )

    ax.set_xticks([0, 1], ["Missed", "Made"])
    ax.set_yticks([0, 1], ["Missed", "Made"])

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title(f"{name}: Test Confusion Matrix")

    ax.grid(False)

    fig.colorbar(image, ax=ax)

    save_plot(f"phase3_{model}_confusion.png")

# H. Misclassification comparison

x = np.arange(len(models))

fp = [
    tuned[m]["test"]["confusion_matrix"]["fp"]
    for m in models
]

fn = [
    tuned[m]["test"]["confusion_matrix"]["fn"]
    for m in models
]

plt.figure(figsize=(10, 5))

plt.bar(
    x - 0.18,
    fp,
    width=0.36,
    label="False positives"
)

plt.bar(
    x + 0.18,
    fn,
    width=0.36,
    label="False negatives"
)

plt.xticks(x, short_names)
plt.ylabel("Number of incorrect predictions")
plt.title("Misclassification Types by Model")
plt.legend()

save_plot("phase3_misclassification.png")

# I. Compare training and testing accuracy

plt.figure(figsize=(9, 5))

plt.bar(
    x - 0.18,
    [tuned[m]["train"]["accuracy"] for m in models],
    width=0.36,
    label="Training"
)

plt.bar(
    x + 0.18,
    [tuned[m]["test"]["accuracy"] for m in models],
    width=0.36,
    label="Testing"
)

plt.xticks(x, short_names)
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Training vs. Testing Accuracy")
plt.legend()

save_plot("phase3_train_test_accuracy.png")

# J. Logistic regression regularization

rows = tuned["logistic_regression"]["grid_results"]

plt.figure(figsize=(8, 5))

for elastic, name in [
    (0.0, "L2"),
    (1.0, "L1")
]:

    subset = [
        row for row in rows
        if row["elasticNetParam"] == elastic
    ]

    plt.plot(
        [row["regParam"] for row in subset],
        [row["cv_auc"] for row in subset],
        marker="o",
        label=name
    )

plt.xscale("symlog", linthresh=0.001)
plt.xlabel("Regularization parameter")
plt.ylabel("Cross-validation AUC")
plt.title("Logistic Regression Regularization")
plt.legend()

save_plot("phase3_logistic_tuning.png")

# K. Decision tree hyperparameter tuning

rows = tuned["decision_tree"]["grid_results"]

plt.figure(figsize=(11, 7))

labels = [
    (
        f'Depth={r["maxDepth"]}, '
        f'Min={r["minInstancesPerNode"]}, '
        f'{r["impurity"]}, '
        f'Bins={r["maxBins"]}'
    )
    for r in rows
]

values = [r["cv_auc"] for r in rows]

plt.barh(labels, values)

plt.xlim(0.60, 0.65)
plt.xlabel("Cross-validation AUC")
plt.title("Decision Tree Hyperparameter Search")

save_plot("phase3_decision_tree_tuning.png")

# L. Random forest hyperparameter tuning

rows = tuned["random_forest"]["grid_results"]

plt.figure(figsize=(9, 5))

for trees in [20, 40]:

    for strategy in ["sqrt", "log2"]:

        subset = sorted(
            [
                r for r in rows
                if r["numTrees"] == trees
                and r["featureSubsetStrategy"] == strategy
            ],
            key=lambda r: r["maxDepth"]
        )

        plt.plot(
            [r["maxDepth"] for r in subset],
            [r["cv_auc"] for r in subset],
            marker="o",
            label=f"{trees} trees, {strategy}"
        )

plt.xticks([5, 10])
plt.xlabel("Maximum depth")
plt.ylabel("Cross-validation AUC")
plt.title("Random Forest Hyperparameter Search")
plt.legend()

save_plot("phase3_random_forest_tuning.png")

# M. GBT hyperparameter tuning

rows = tuned["gradient_boosted_trees"]["grid_results"]

plt.figure(figsize=(8, 5))

for iterations in [20, 40]:

    subset = sorted(
        [
            r for r in rows
            if r["maxIter"] == iterations
        ],
        key=lambda r: r["maxDepth"]
    )

    plt.plot(
        [r["maxDepth"] for r in subset],
        [r["cv_auc"] for r in subset],
        marker="o",
        label=f"{iterations} trees"
    )

plt.xticks([5, 8])
plt.xlabel("Maximum depth")
plt.ylabel("Cross-validation AUC")
plt.title("GBT Hyperparameter Search")
plt.legend()

save_plot("phase3_gbt_tuning.png")

# N. MLP hyperparameter tuning

rows = tuned["mlp"]["grid_results"]

labels = [
    " - ".join(map(str, r["layers"]))
    + f'\n{r["maxIter"]} iterations'
    for r in rows
]

values = [r["cv_auc"] for r in rows]

plt.figure(figsize=(10, 5))

plt.bar(labels, values)

plt.ylim(0.60, 0.68)
plt.ylabel("Cross-validation AUC")
plt.title("MLP Architecture and Iteration Search")

save_plot("phase3_mlp_tuning.png")

# O. Compare baseline training times

plt.figure(figsize=(9, 5))

plt.bar(
    short_names,
    [baseline[m]["training_seconds"] for m in models],
    color=colors
)

plt.yscale("log")
plt.ylabel("Training time (seconds, log scale)")
plt.title("Baseline Model Training Cost")

save_plot("phase3_training_time.png")

# P. Compare cross-validation performance

plt.figure(figsize=(9, 5))

plt.bar(
    short_names,
    [tuned[m]["best_cv_auc"] for m in models],
    color=colors
)

plt.ylim(0.60, 0.70)
plt.ylabel("Cross-validation AUC")
plt.title("Best Cross-Validation Performance")

save_plot("phase3_cv_comparison.png")

# Q. Finish

files = sorted(
    figures_dir.glob("phase3_*.png")
)

print("Phase III figures:", len(files))

for file in files:
    print(file)

print("Comparison table:")
print(results_dir / "classification_comparison.csv")

print("PHASE III VISUALIZATIONS COMPLETE")
