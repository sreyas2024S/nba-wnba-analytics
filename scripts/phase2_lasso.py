import csv
import json
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark import StorageLevel

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase2Lasso")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# B. Load datasets

train = spark.read.parquet(
    "processed/regression_train_selected"
).select(
    "selectedFeatures", "label", "league", "gameId"
)

test = spark.read.parquet(
    "processed/regression_test_selected"
).select(
    "selectedFeatures", "label", "league", "gameId"
)

# C. Assign game-based cross-validation folds

train = train.withColumn(
    "fold",
    F.pmod(
        F.xxhash64("league", "gameId", F.lit(42)),
        F.lit(3)
    ).cast("int")
).persist(StorageLevel.MEMORY_AND_DISK)

test = test.persist(StorageLevel.MEMORY_AND_DISK)

n_train = train.count()
n_test = test.count()

with open("results/regression_selected_covariance.csv") as f:
    names = next(csv.reader(f))[1:]

p = len(names)

assert p == len(train.first()["selectedFeatures"])

print("Training rows:", n_train)
print("Testing rows:", n_test)
print("Predictors:", p)

print("Cross-validation fold distribution:")

train.groupBy("fold").count().orderBy("fold").show()

# D. Configure Lasso regression

reg_values = [
    0.0,
    0.0001,
    0.001,
    0.005,
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0
]

lr = LinearRegression(
    featuresCol="selectedFeatures",
    labelCol="label",
    predictionCol="prediction",
    fitIntercept=True,
    elasticNetParam=1.0,
    standardization=True,
    solver="normal",
    maxIter=100,
    tol=1e-6
)

evaluator = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="mse"
)

# E. Calculate Lasso coefficient paths

path_results = []
coefficient_paths = []
first_zero = {}

for reg in reg_values:

    print("Training Lasso with regParam:", reg, flush=True)

    model = lr.copy({
        lr.regParam: reg
    }).fit(train)

    coefficients = model.coefficients.toArray().tolist()

    predictions = model.transform(train)

    train_mse = evaluator.evaluate(predictions)

    zero_features = [
        name
        for name, coefficient in zip(names, coefficients)
        if abs(coefficient) < 1e-8
    ]

    for name in zero_features:
        if name not in first_zero:
            first_zero[name] = reg

    row = {
        "regParam": reg,
        "train_mse": float(train_mse),
        "nonzero_coefficients": p - len(zero_features),
        "zero_coefficients": len(zero_features),
        "zero_features": zero_features
    }

    path_results.append(row)

    coefficient_row = {"regParam": reg}

    for name, coefficient in zip(names, coefficients):
        coefficient_row[name] = float(coefficient)

    coefficient_paths.append(coefficient_row)

    print(json.dumps(row), flush=True)

results["lasso_path"] = path_results
results["first_zero"] = first_zero

# F. Save coefficient paths

with open(
    "results/lasso_coefficient_paths.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["regParam"] + names
    )

    writer.writeheader()
    writer.writerows(coefficient_paths)

with open(
    "results/lasso_path_metrics.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "regParam",
            "train_mse",
            "nonzero_coefficients",
            "zero_coefficients"
        ],
        extrasaction="ignore"
    )

    writer.writeheader()
    writer.writerows(path_results)

print("Coefficient elimination order:")

for name, reg in first_zero.items():
    print(name, reg)

# G. Configure cross-validation

param_grid = (
    ParamGridBuilder()
    .addGrid(lr.regParam, reg_values)
    .build()
)

cv = CrossValidator(
    estimator=lr,
    estimatorParamMaps=param_grid,
    evaluator=evaluator,
    numFolds=3,
    foldCol="fold",
    parallelism=1,
    seed=42
)

# H. Run cross-validation

print("Starting cross-validation", flush=True)

cv_start = time.time()

cv_model = cv.fit(train)

results["cv_seconds"] = time.time() - cv_start

cv_results = []

for reg, mse in zip(reg_values, cv_model.avgMetrics):

    row = {
        "regParam": reg,
        "cv_mse": float(mse)
    }

    cv_results.append(row)

    print(row)

results["cross_validation"] = cv_results

with open(
    "results/lasso_cv_metrics.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=["regParam", "cv_mse"]
    )

    writer.writeheader()
    writer.writerows(cv_results)

# I. Evaluate best model

best_model = cv_model.bestModel

best_reg = best_model.getRegParam()

print("Best regParam:", best_reg)

def evaluate(model, data, n, effective_p):

    predictions = model.transform(data)

    metrics = {}

    for metric in ["mse", "rmse", "mae", "r2"]:

        metrics[metric] = float(
            RegressionEvaluator(
                labelCol="label",
                predictionCol="prediction",
                metricName=metric
            ).evaluate(predictions)
        )

    metrics["adjusted_r2"] = (
        1 - (1 - metrics["r2"]) *
        (n - 1) / (n - effective_p - 1)
    )

    return metrics

best_coefficients = (
    best_model.coefficients.toArray().tolist()
)

retained_features = [
    name
    for name, coefficient in zip(names, best_coefficients)
    if abs(coefficient) >= 1e-8
]

removed_features = [
    name
    for name, coefficient in zip(names, best_coefficients)
    if abs(coefficient) < 1e-8
]

results["best_model"] = {
    "regParam": best_reg,
    "intercept": float(best_model.intercept),
    "retained_features": retained_features,
    "removed_features": removed_features,
    "nonzero_coefficients": len(retained_features),
    "coefficients": dict(
        zip(names, best_coefficients)
    ),
    "train": evaluate(
        best_model, train, n_train,
        len(retained_features)
    ),
    "test": evaluate(
        best_model, test, n_test,
        len(retained_features)
    )
}

# J. Compare against ordinary least squares

with open("results/linear_regression_results.json") as f:
    ols_results = json.load(f)

results["comparison"] = {
    "ols_test_mse": ols_results["test"]["mse"],
    "lasso_test_mse": results["best_model"]["test"]["mse"],
    "ols_test_r2": ols_results["test"]["r2"],
    "lasso_test_r2": results["best_model"]["test"]["r2"],
    "ols_predictors": p,
    "lasso_predictors": len(retained_features)
}

# K. Save model and results

best_model.write().overwrite().save(
    "processed/lasso_model"
)

results["training_rows"] = n_train
results["testing_rows"] = n_test
results["runtime_seconds"] = time.time() - start

with open("results/lasso_results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train.unpersist()
test.unpersist()

spark.stop()

print("LASSO AND CROSS-VALIDATION COMPLETE")
