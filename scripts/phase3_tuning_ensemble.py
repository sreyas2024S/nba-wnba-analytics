import json
import csv
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from pyspark.ml.classification import (
    RandomForestClassifier,
    GBTClassifier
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
    .appName("Phase3EnsembleTuning")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# B. Load datasets

columns = [
    "league",
    "gameId",
    "selectedFeatures",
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

print("Training rows:", n_train, flush=True)
print("Testing rows:", n_test, flush=True)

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

# D. Configure random forest

rf = RandomForestClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    maxBins=32,
    minInstancesPerNode=1,
    impurity="gini",
    seed=42
)

rf_grid = (
    ParamGridBuilder()
    .addGrid(rf.numTrees, [20, 40])
    .addGrid(rf.maxDepth, [5, 10])
    .addGrid(
        rf.featureSubsetStrategy,
        ["sqrt", "log2"]
    )
    .build()
)

# E. Configure gradient-boosted trees

gbt = GBTClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    maxBins=32,
    minInstancesPerNode=1,
    stepSize=0.1,
    subsamplingRate=1.0,
    seed=42
)

gbt_grid = (
    ParamGridBuilder()
    .addGrid(gbt.maxIter, [20, 40])
    .addGrid(gbt.maxDepth, [5, 8])
    .build()
)

# F. Configure cross-validation evaluator

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="probability",
    metricName="areaUnderROC"
)

models = {
    "random_forest": (rf, rf_grid),
    "gradient_boosted_trees": (gbt, gbt_grid)
}

# G. Tune each classifier

for name, (estimator, grid) in models.items():

    print("Tuning:", name, flush=True)
    print("Configurations:", len(grid), flush=True)

    cv = CrossValidator(
        estimator=estimator,
        estimatorParamMaps=grid,
        evaluator=evaluator,
        numFolds=3,
        foldCol="fold",
        parallelism=1,
        seed=42
    )

    cv_start = time.time()

    cv_model = cv.fit(train)

    cv_seconds = time.time() - cv_start

    best_model = cv_model.bestModel

    # H. Record grid search results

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
        f"results/{name}_cv_metrics.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(grid_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(grid_results)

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

    results[name] = {
        "best_parameters": best_params,
        "best_cv_auc": float(
            cv_model.avgMetrics[best_index]
        ),
        "cv_seconds": cv_seconds,
        "configurations": len(grid),
        "grid_results": grid_results,
        "train": train_metrics,
        "test": test_metrics,
        "feature_importances": (
            best_model.featureImportances
            .toArray().tolist()
        ),
        "total_nodes": best_model.totalNumNodes,
        "num_trees": len(best_model.trees)
    }

    # J. Save model and ROC curve

    save_roc(
        test_predictions,
        f"results/{name}_tuned_roc.csv"
    )

    best_model.write().overwrite().save(
        f"processed/{name}_tuned_model"
    )

    train_predictions.unpersist()
    test_predictions.unpersist()

    print("Best parameters:", best_params, flush=True)
    print("CV seconds:", cv_seconds, flush=True)

    print("Testing metrics:", flush=True)
    print(json.dumps(test_metrics, indent=4))

    # K. Save intermediate results

    results["runtime_seconds"] = time.time() - start

    with open(
        "results/ensemble_tuning_results.json",
        "w"
    ) as f:
        json.dump(results, f, indent=4)

# L. Finish

results["runtime_seconds"] = time.time() - start

with open(
    "results/ensemble_tuning_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train.unpersist()
test.unpersist()

spark.stop()

print("ENSEMBLE CLASSIFIER TUNING COMPLETE")
