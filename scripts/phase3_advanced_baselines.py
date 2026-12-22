import json
import time

from pyspark.sql import SparkSession
from pyspark.ml.classification import (
    RandomForestClassifier,
    GBTClassifier,
    MultilayerPerceptronClassifier
)
from pyspark import StorageLevel

from classification_utils import evaluate, save_roc

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase3AdvancedBaselines")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# B. Load datasets

columns = [
    "selectedFeatures",
    "selectedScaledFeatures",
    "label"
]

train = spark.read.parquet(
    "processed/classification_train_selected"
).select(*columns).persist(
    StorageLevel.MEMORY_AND_DISK
)

test = spark.read.parquet(
    "processed/classification_test_selected"
).select(*columns).persist(
    StorageLevel.MEMORY_AND_DISK
)

n_train = train.count()
n_test = test.count()

p = len(train.first()["selectedFeatures"])

print("Training rows:", n_train, flush=True)
print("Testing rows:", n_test, flush=True)
print("Predictors:", p, flush=True)

results["training_rows"] = n_train
results["testing_rows"] = n_test
results["predictors"] = p

# C. Configure random forest

rf = RandomForestClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    numTrees=20,
    maxDepth=5,
    maxBins=32,
    minInstancesPerNode=1,
    impurity="gini",
    featureSubsetStrategy="sqrt",
    seed=42
)

# D. Configure gradient-boosted trees

gbt = GBTClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    maxIter=20,
    maxDepth=5,
    maxBins=32,
    minInstancesPerNode=1,
    stepSize=0.1,
    subsamplingRate=1.0,
    seed=42
)

# E. Configure neural network

layers = [p, 64, 32, 2]

mlp = MultilayerPerceptronClassifier(
    featuresCol="selectedScaledFeatures",
    labelCol="label",
    layers=layers,
    maxIter=100,
    blockSize=128,
    solver="l-bfgs",
    tol=1e-6,
    seed=42
)

# F. Train and evaluate classifiers

models = {
    "random_forest": rf,
    "gradient_boosted_trees": gbt,
    "mlp": mlp
}

for name, estimator in models.items():

    print("Training:", name, flush=True)

    training_start = time.time()

    model = estimator.fit(train)

    training_seconds = time.time() - training_start

    print(
        "Training seconds:",
        training_seconds,
        flush=True
    )

    train_predictions = model.transform(train).select(
        "label", "prediction", "probability"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    test_predictions = model.transform(test).select(
        "label", "prediction", "probability"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    train_metrics = evaluate(train_predictions)
    test_metrics = evaluate(test_predictions)

    results[name] = {
        "training_seconds": training_seconds,
        "train": train_metrics,
        "test": test_metrics
    }

    # G. Save ROC curve

    save_roc(
        test_predictions,
        f"results/{name}_baseline_roc.csv"
    )

    # H. Save model-specific information

    if name == "random_forest":

        results[name]["parameters"] = {
            "numTrees": 20,
            "maxDepth": 5,
            "maxBins": 32,
            "minInstancesPerNode": 1,
            "impurity": "gini",
            "featureSubsetStrategy": "sqrt"
        }

        results[name]["feature_importances"] = (
            model.featureImportances.toArray().tolist()
        )

        results[name]["total_nodes"] = (
            model.totalNumNodes
        )

    elif name == "gradient_boosted_trees":

        results[name]["parameters"] = {
            "maxIter": 20,
            "maxDepth": 5,
            "maxBins": 32,
            "minInstancesPerNode": 1,
            "stepSize": 0.1,
            "subsamplingRate": 1.0
        }

        results[name]["feature_importances"] = (
            model.featureImportances.toArray().tolist()
        )

        results[name]["total_nodes"] = (
            model.totalNumNodes
        )

    elif name == "mlp":

        results[name]["parameters"] = {
            "layers": layers,
            "maxIter": 100,
            "blockSize": 128,
            "solver": "l-bfgs"
        }

        results[name]["num_weights"] = len(
            model.weights
        )

    # I. Save trained model

    model.write().overwrite().save(
        f"processed/{name}_baseline_model"
    )

    print(name, "training metrics:", flush=True)
    print(json.dumps(train_metrics, indent=4))

    print(name, "testing metrics:", flush=True)
    print(json.dumps(test_metrics, indent=4))

    train_predictions.unpersist()
    test_predictions.unpersist()

    # J. Save intermediate results

    results["runtime_seconds"] = time.time() - start

    with open(
        "results/advanced_baselines.json",
        "w"
    ) as f:
        json.dump(results, f, indent=4)

# K. Finish

results["runtime_seconds"] = time.time() - start

with open(
    "results/advanced_baselines.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train.unpersist()
test.unpersist()

spark.stop()

print("ADVANCED CLASSIFICATION BASELINES COMPLETE")
