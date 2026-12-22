import csv
import json
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# A. Set up directories

results = Path("results")
figures = Path("figures")

figures.mkdir(exist_ok=True)

def read_csv(filename):
    with open(results / filename) as f:
        return list(csv.DictReader(f))

def save(filename):
    plt.tight_layout()
    plt.savefig(figures / filename, dpi=300)
    plt.close()
    print("Created:", filename)

# B. Actual and predicted values

rows = read_csv("linear_regression_predictions.csv")

train = [r for r in rows if r["split"] == "train"]
test = [r for r in rows if r["split"] == "test"]

train_actual = np.array([
    float(r["actual"]) for r in train
])

train_predicted = np.array([
    float(r["predicted"]) for r in train
])

test_actual = np.array([
    float(r["actual"]) for r in test
])

test_predicted = np.array([
    float(r["predicted"]) for r in test
])

plt.figure(figsize=(10, 7))

plt.scatter(
    train_predicted,
    train_actual,
    alpha=0.12,
    s=12,
    label="Training actual"
)

plt.scatter(
    test_predicted,
    test_actual,
    alpha=0.12,
    s=12,
    label="Testing actual"
)

low = min(train_predicted.min(), test_predicted.min())
high = max(train_predicted.max(), test_predicted.max())

plt.plot(
    [low, high],
    [low, high],
    "k--",
    linewidth=2,
    label="Predicted values (y = x)"
)

plt.xlabel("Predicted points")
plt.ylabel("Actual points")
plt.title("Linear Regression: Actual vs. Predicted Points")
plt.legend()
plt.grid(alpha=0.2)

save("phase2_actual_vs_predicted.png")

# C. Residual plot

residuals = test_actual - test_predicted

plt.figure(figsize=(10, 6))

plt.scatter(
    test_predicted,
    residuals,
    alpha=0.15,
    s=12
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Predicted points")
plt.ylabel("Residual (actual - predicted)")
plt.title("Linear Regression: Testing Residuals")
plt.grid(alpha=0.2)

save("phase2_residuals.png")

# D. Coefficients and confidence intervals

rows = read_csv("linear_regression_coefficients.csv")

rows = [
    r for r in rows
    if r["feature"] != "Intercept"
]

names = [
    r["feature"]
    .replace("actionType_encoded_", "")
    .replace("league_encoded_", "")
    for r in rows
]

coefficients = np.array([
    float(r["coefficient"]) for r in rows
])

lower = np.array([
    float(r["ci_lower_95"]) for r in rows
])

upper = np.array([
    float(r["ci_upper_95"]) for r in rows
])

plt.figure(figsize=(11, 9))

plt.errorbar(
    coefficients,
    np.arange(len(names)),
    xerr=[
        coefficients - lower,
        upper - coefficients
    ],
    fmt="o",
    capsize=3
)

plt.yticks(np.arange(len(names)), names)
plt.axvline(0, color="black", linestyle="--")
plt.xlabel("Coefficient")
plt.title("OLS Coefficients with 95% Confidence Intervals")
plt.gca().invert_yaxis()
plt.grid(axis="x", alpha=0.2)

save("phase2_coefficient_intervals.png")

# E. Lasso coefficient paths

rows = read_csv("lasso_coefficient_paths.csv")

lambdas = np.array([
    float(r["regParam"]) for r in rows
])

features = [
    name for name in rows[0]
    if name != "regParam"
]

plt.figure(figsize=(13, 8))

for feature in features:

    values = [
        float(r[feature]) for r in rows
    ]

    name = (
        feature
        .replace("actionType_encoded_", "")
        .replace("league_encoded_", "")
    )

    plt.plot(
        lambdas,
        values,
        marker="o",
        markersize=3,
        label=name
    )

plt.xscale("symlog", linthresh=0.0001)
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Regularization strength (lambda)")
plt.ylabel("Coefficient")
plt.title("Lasso Regression Coefficient Paths")
plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8
)
plt.grid(alpha=0.2)

save("phase2_lasso_coefficient_paths.png")

# F. Number of retained features

rows = read_csv("lasso_path_metrics.csv")

lambdas = [
    float(r["regParam"]) for r in rows
]

nonzero = [
    int(r["nonzero_coefficients"]) for r in rows
]

plt.figure(figsize=(10, 6))

plt.plot(
    lambdas,
    nonzero,
    marker="o"
)

plt.xscale("symlog", linthresh=0.0001)
plt.xlabel("Regularization strength (lambda)")
plt.ylabel("Number of nonzero coefficients")
plt.title("Lasso Feature Selection")
plt.yticks(range(0, 19, 2))
plt.grid(alpha=0.2)

save("phase2_lasso_feature_selection.png")

# G. Training and cross-validation MSE

cv_rows = read_csv("lasso_cv_metrics.csv")

train_mse = [
    float(r["train_mse"]) for r in rows
]

cv_mse = [
    float(r["cv_mse"]) for r in cv_rows
]

best_index = np.argmin(cv_mse)
best_lambda = lambdas[best_index]

plt.figure(figsize=(10, 6))

plt.plot(
    lambdas,
    train_mse,
    marker="o",
    label="Training MSE"
)

plt.plot(
    lambdas,
    cv_mse,
    marker="s",
    linestyle="--",
    label="Cross-validation MSE"
)

plt.axvline(
    best_lambda,
    color="black",
    linestyle=":",
    label=f"Best lambda = {best_lambda}"
)

plt.xscale("symlog", linthresh=0.0001)
plt.xlabel("Regularization strength (lambda)")
plt.ylabel("Mean squared error")
plt.title("Lasso Training and Cross-Validation Error")
plt.legend()
plt.grid(alpha=0.2)

save("phase2_lasso_cv_error.png")

print("PHASE II VISUALIZATIONS COMPLETE")
