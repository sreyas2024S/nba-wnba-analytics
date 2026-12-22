import json
import csv
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier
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
    .appName("Phase3BasicTuning")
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

# C. Create approximately stratified game-level folds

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

print("Training rows:", n_train, flush=True)
print("Testing rows:", n_test, flush=True)

assert n_train == 5554484
assert n_test == 1357117

fold_rows = train.groupBy("fold").agg(
    F.count("*").alias("rows"),
    F.sum("label").alias("made"),
    F.avg("label").alias("made_rate")
).orderBy("fold").collect()

results["fold_distribution"] = [
    row.asDict() for row in fold_rows
]

print("Fold distributions:")

for row in fold_rows:
    print(row.asDict())

# D. Configure logistic regression

lr = LogisticRegression(
    featuresCol="selectedScaledFeatures",
    labelCol="label",
    family="binomial",
    maxIter=100,
    standardization=False,
    tol=1e-6
)

lr_grid = (
    ParamGridBuilder()
    .addGrid(
        lr.regParam,
        [0.0, 0.001, 0.01, 0.1]
    )
    .addGrid(
        lr.elasticNetParam,
        [0.0, 1.0]
    )
    .build()
)

# E. Configure decision tree

dt = DecisionTreeClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    seed=42
)

dt_grid = (
    ParamGridBuilder()
    .addGrid(dt.maxDepth, [5, 10])
    .addGrid(dt.minInstancesPerNode, [1, 100])
    .addGrid(dt.impurity, ["gini", "entropy"])
    .addGrid(dt.maxBins, [32, 64])
    .build()
)

# F. Configure cross-validation evaluator

evaluator = BinaryClassificationEvaluator(
    labelCol="label",
    rawPredictionCol="probability",
    metricName="areaUnderROC"
)

models = {
    "logistic_regression": (lr, lr_grid),
    "decision_tree": (dt, dt_grid)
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
        "test": test_metrics
    }

    # J. Save model-specific information

    if name == "logistic_regression":

        results[name]["coefficients"] = (
            best_model.coefficients.toArray().tolist()
        )

        results[name]["intercept"] = float(
            best_model.intercept
        )

    elif name == "decision_tree":

        results[name]["depth"] = best_model.depth

        results[name]["num_nodes"] = (
            best_model.numNodes
        )

        results[name]["feature_importances"] = (
            best_model.featureImportances
            .toArray().tolist()
        )

        with open(
            "results/decision_tree_tuned_structure.txt",
            "w"
        ) as f:
            f.write(best_model.toDebugString)

    # K. Save model and ROC curve

    save_roc(
        test_predictions,
        f"results/{name}_tuned_roc.csv"
    )

    best_model.write().overwrite().save(
        f"processed/{name}_tuned_model"
    )

    train_predictions.unpersist()
    test_predictions.unpersist()

    print("Best parameters:", best_params)
    print("CV seconds:", cv_seconds)

    print("Testing metrics:")
    print(json.dumps(test_metrics, indent=4))

    # L. Save intermediate results

    results["runtime_seconds"] = time.time() - start

    with open(
        "results/basic_tuning_results.json",
        "w"
    ) as f:
        json.dump(results, f, indent=4)

# M. Finish

results["runtime_seconds"] = time.time() - start

with open(
    "results/basic_tuning_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train.unpersist()
test.unpersist()

spark.stop()

print("BASIC CLASSIFIER TUNING COMPLETE")
