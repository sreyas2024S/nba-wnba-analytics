import json
import csv
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from pyspark.ml.classification import (
    MultilayerPerceptronClassifier
)

from pyspark.ml.tuning import (
    CrossValidator,
    ParamGridBuilder
)

from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator
)

from pyspark import StorageLevel

from classification_utils import evaluate, save_roc

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase3MLPTuning")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# B. Load datasets

columns = [
    "league",
    "gameId",
    "selectedScaledFeatures",
    "label"
]

train = spark.read.parquet(
    "processed/classification_train_selected"
).select(*columns)

test = spark.read.parquet(
    "processed/classification_test_selected"
).select(*columns).persist(
    StorageLevel.MEMORY_AND_DISK
)

# C. Create stratified game-level folds

games = train.groupBy("league", "gameId").agg(
    F.avg("label").alias("made_rate"),
    F.count("*").alias("shots")
)

games = games.withColumn(
    "stratum",
    F.floor(F.col("made_rate") * 10).cast("int")
)

window = Window.partitionBy(
    "league", "stratum"
).orderBy(
    F.xxhash64("league", "gameId", F.lit(42)),
    "gameId"
)

games = games.withColumn(
    "fold",
    F.pmod(
        F.row_number().over(window) - 1,
        F.lit(3)
    ).cast("int")
)

train = train.join(
    games.select("league", "gameId", "fold"),
    ["league", "gameId"],
    "inner"
).persist(StorageLevel.MEMORY_AND_DISK)

n_train = train.count()
n_test = test.count()

assert n_train == 5554484
assert n_test == 1357117

p = len(train.first()["selectedScaledFeatures"])

print("Training rows:", n_train, flush=True)
print("Testing rows:", n_test, flush=True)
print("Predictors:", p, flush=True)

fold_rows = train.groupBy("fold").agg(
    F.count("*").alias("rows"),
    F.sum("label").alias("made"),
    F.avg("label").alias("made_rate")
).orderBy("fold").collect()

results["fold_distribution"] = [
    row.asDict() for row in fold_rows
]

for row in fold_rows:
    print(row.asDict(), flush=True)

# D. Configure neural network

mlp = MultilayerPerceptronClassifier(
    featuresCol="selectedScaledFeatures",
    labelCol="label",
    layers=[p, 16, 2],
    blockSize=128,
    solver="l-bfgs",
    tol=1e-6,
    seed=42
)

grid = (
    ParamGridBuilder()
    .addGrid(
        mlp.layers,
        [
            [p, 16, 2],
            [p, 32, 16, 2]
        ]
    )
    .addGrid(mlp.maxIter, [50, 100])
    .build()
)

baseline_grid = (
    ParamGridBuilder()
    .addGrid(mlp.layers, [[p, 64, 32, 2]])
    .addGrid(mlp.maxIter, [100])
    .build()
)

grid += baseline_grid

# E. Configure cross-validation

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="probability",
    metricName="areaUnderROC"
)

cv = CrossValidator(
    estimator=mlp,
    estimatorParamMaps=grid,
    evaluator=evaluator,
    numFolds=3,
    foldCol="fold",
    parallelism=1,
    seed=42
)

print("Tuning MLP", flush=True)
print("Configurations:", len(grid), flush=True)

# F. Run cross-validation

cv_start = time.time()

cv_model = cv.fit(train)

cv_seconds = time.time() - cv_start

best_model = cv_model.bestModel

# G. Record grid search results

grid_results = []

for params, metric in zip(
    grid, cv_model.avgMetrics
):

    row = {
        param.name: value
        for param, value in params.items()
    }

    row["cv_auc"] = float(metric)

    grid_results.append(row)

best_index = max(
    range(len(grid_results)),
    key=lambda i: grid_results[i]["cv_auc"]
)

best_params = {
    param.name: value
    for param, value in grid[best_index].items()
}

with open(
    "results/mlp_cv_metrics.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(grid_results[0].keys())
    )

    writer.writeheader()
    writer.writerows(grid_results)

print("Best parameters:", best_params, flush=True)
print("CV seconds:", cv_seconds, flush=True)

# H. Save cross-validation results

results["mlp"] = {
    "best_parameters": best_params,
    "best_cv_auc": float(
        cv_model.avgMetrics[best_index]
    ),
    "cv_seconds": cv_seconds,
    "configurations": len(grid),
    "grid_results": grid_results,
    "num_weights": len(best_model.weights)
}

with open(
    "results/mlp_tuning_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

best_model.write().overwrite().save(
    "processed/mlp_tuned_model"
)

# I. Evaluate best model

train_predictions = best_model.transform(
    train
).select(
    "label", "prediction", "probability"
).persist(StorageLevel.MEMORY_AND_DISK)

test_predictions = best_model.transform(
    test
).select(
    "label", "prediction", "probability"
).persist(StorageLevel.MEMORY_AND_DISK)

train_metrics = evaluate(train_predictions)
test_metrics = evaluate(test_predictions)

results["mlp"]["train"] = train_metrics
results["mlp"]["test"] = test_metrics

# J. Save ROC curve

save_roc(
    test_predictions,
    "results/mlp_tuned_roc.csv"
)

# K. Save final results

results["runtime_seconds"] = time.time() - start

with open(
    "results/mlp_tuning_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train_predictions.unpersist()
test_predictions.unpersist()

train.unpersist()
test.unpersist()

spark.stop()

print("MLP TUNING COMPLETE")
