import csv
import json
import time
import math

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark import StorageLevel

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase2LinearRegression")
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
).persist(StorageLevel.MEMORY_AND_DISK)

test = spark.read.parquet(
    "processed/regression_test_selected"
).select(
    "selectedFeatures", "label", "league", "gameId"
).persist(StorageLevel.MEMORY_AND_DISK)

n_train = train.count()
n_test = test.count()

with open("results/regression_selected_covariance.csv") as f:
    names = next(csv.reader(f))[1:]

p = len(names)

assert p == len(train.first()["selectedFeatures"])

print("Training rows:", n_train)
print("Testing rows:", n_test)
print("Predictors:", p)
print("Feature names:", names)

# C. Train linear regression

training_start = time.time()

lr = LinearRegression(
    featuresCol="selectedFeatures",
    labelCol="label",
    predictionCol="prediction",
    fitIntercept=True,
    regParam=0.0,
    elasticNetParam=0.0,
    solver="normal",
    standardization=True,
    maxIter=100
)

model = lr.fit(train)
summary = model.summary

results["training_seconds"] = (
    time.time() - training_start
)

print("Training complete")

# D. Generate predictions

train_predictions = model.transform(train).persist(
    StorageLevel.MEMORY_AND_DISK
)

test_predictions = model.transform(test).persist(
    StorageLevel.MEMORY_AND_DISK
)

# E. Evaluate model

def evaluate(predictions, n):

    metrics = {}

    for metric in ["mse", "rmse", "mae", "r2"]:

        evaluator = RegressionEvaluator(
            labelCol="label",
            predictionCol="prediction",
            metricName=metric
        )

        metrics[metric] = float(
            evaluator.evaluate(predictions)
        )

    metrics["adjusted_r2"] = (
        1 - (1 - metrics["r2"]) *
        (n - 1) / (n - p - 1)
    )

    return metrics


results["train"] = evaluate(
    train_predictions, n_train
)

results["test"] = evaluate(
    test_predictions, n_test
)

print("Training metrics:", results["train"])
print("Testing metrics:", results["test"])

# F. Mean prediction baseline

baseline_mean = train.agg(
    F.avg("label")
).first()[0]

baseline_predictions = test.withColumn(
    "prediction", F.lit(baseline_mean)
)

baseline_mse = RegressionEvaluator(
    labelCol="label",
    predictionCol="prediction",
    metricName="mse"
).evaluate(baseline_predictions)

results["baseline"] = {
    "training_mean": float(baseline_mean),
    "test_mse": float(baseline_mse),
    "test_rmse": math.sqrt(baseline_mse)
}

print("Baseline:", results["baseline"])

# G. Coefficient statistics

coefficients = model.coefficients.toArray().tolist()
intercept = float(model.intercept)

standard_errors = summary.coefficientStandardErrors
t_values = summary.tValues
p_values = summary.pValues

all_names = names + ["Intercept"]
all_coefficients = coefficients + [intercept]

coefficient_results = []

for i, name in enumerate(all_names):

    coefficient = float(all_coefficients[i])
    se = float(standard_errors[i])
    t_stat = float(t_values[i])
    p_value = float(p_values[i])

    row = {
        "feature": name,
        "coefficient": coefficient,
        "standard_error": se,
        "t_statistic": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "ci_lower_95": coefficient - 1.96 * se,
        "ci_upper_95": coefficient + 1.96 * se
    }

    coefficient_results.append(row)

    print(row)

results["coefficients"] = coefficient_results

with open(
    "results/linear_regression_coefficients.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=coefficient_results[0].keys()
    )

    writer.writeheader()
    writer.writerows(coefficient_results)

# H. Overall F-test

r2 = results["train"]["r2"]

df_numerator = p
df_denominator = n_train - p - 1

f_statistic = (
    (r2 / df_numerator) /
    ((1 - r2) / df_denominator)
)

try:
    from scipy.stats import f as f_distribution

    f_p_value = float(
        f_distribution.sf(
            f_statistic,
            df_numerator,
            df_denominator
        )
    )

except ImportError:
    f_p_value = None

results["f_test"] = {
    "f_statistic": float(f_statistic),
    "df_numerator": df_numerator,
    "df_denominator": df_denominator,
    "p_value": f_p_value
}

print("F-test:", results["f_test"])

# I. Regression equation

equation = f"y_hat = {intercept:.8f}"

for name, coefficient in zip(names, coefficients):

    if coefficient >= 0:
        equation += f" + {coefficient:.8f}*{name}"
    else:
        equation += f" - {abs(coefficient):.8f}*{name}"

results["equation"] = equation

with open("results/regression_equation.txt", "w") as f:
    f.write(equation + "\n")

print("Regression equation:")
print(equation)

# J. Export prediction samples

with open(
    "results/linear_regression_predictions.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "split", "actual", "predicted", "residual"
    ])

    for split, predictions, n in [
        ("train", train_predictions, n_train),
        ("test", test_predictions, n_test)
    ]:

        sample = predictions.select(
            "label", "prediction"
        ).sample(
            False,
            min(1.0, 5500.0 / n),
            seed=42
        ).limit(5000).collect()

        for row in sample:

            actual = float(row["label"])
            predicted = float(row["prediction"])

            writer.writerow([
                split,
                actual,
                predicted,
                actual - predicted
            ])

        results[split]["plot_sample_rows"] = len(sample)

# K. Save model and results

model.write().overwrite().save(
    "processed/linear_regression_model"
)

results["training_rows"] = n_train
results["testing_rows"] = n_test
results["predictors"] = p
results["runtime_seconds"] = time.time() - start

with open(
    "results/linear_regression_results.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train_predictions.unpersist()
test_predictions.unpersist()
train.unpersist()
test.unpersist()

spark.stop()

print("LINEAR REGRESSION COMPLETE")
