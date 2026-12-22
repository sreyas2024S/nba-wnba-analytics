import json
import time

from pyspark.sql import SparkSession
from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier
)
from pyspark import StorageLevel

from classification_utils import evaluate, save_roc

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase3ClassificationBaselines")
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

print("Training rows:", n_train)
print("Testing rows:", n_test)
print("Predictors:", p)

print("Training class distribution:")
train.groupBy("label").count().show()

print("Testing class distribution:")
test.groupBy("label").count().show()

results["training_rows"] = n_train
results["testing_rows"] = n_test
results["predictors"] = p

# C. Configure logistic regression

lr = LogisticRegression(
    featuresCol="selectedScaledFeatures",
    labelCol="label",
    family="binomial",
    maxIter=100,
    regParam=0.0,
    elasticNetParam=0.0,
    standardization=False,
    tol=1e-6
)

# D. Configure decision tree

dt = DecisionTreeClassifier(
    featuresCol="selectedFeatures",
    labelCol="label",
    maxDepth=5,
    minInstancesPerNode=1,
    impurity="gini",
    maxBins=32,
    seed=42
)

# E. Train and evaluate classifiers

models = {
    "logistic_regression": lr,
    "decision_tree": dt
}

for name, estimator in models.items():

    print("Training:", name, flush=True)

    training_start = time.time()

    model = estimator.fit(train)

    training_seconds = time.time() - training_start

    print("Training seconds:", training_seconds)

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

    # F. Save ROC curve

    save_roc(
        test_predictions,
        f"results/{name}_baseline_roc.csv"
    )

    # G. Save model-specific information

    if name == "logistic_regression":

        results[name]["intercept"] = float(
            model.intercept
        )

        results[name]["coefficients"] = (
            model.coefficients.toArray().tolist()
        )

        results[name]["total_iterations"] = (
            model.summary.totalIterations
        )

        results[name]["parameters"] = {
            "maxIter": 100,
            "regParam": 0.0,
            "elasticNetParam": 0.0
        }

    if name == "decision_tree":

        results[name]["depth"] = model.depth
        results[name]["num_nodes"] = model.numNodes

        results[name]["parameters"] = {
            "maxDepth": 5,
            "minInstancesPerNode": 1,
            "impurity": "gini",
            "maxBins": 32
        }

        results[name]["feature_importances"] = (
            model.featureImportances.toArray().tolist()
        )

        with open(
            "results/decision_tree_baseline_structure.txt",
            "w"
        ) as f:
            f.write(model.toDebugString)

    # H. Save trained model

    model.write().overwrite().save(
        f"processed/{name}_baseline_model"
    )

    print(name, "training metrics:")
    print(json.dumps(train_metrics, indent=4))

    print(name, "testing metrics:")
    print(json.dumps(test_metrics, indent=4))

    train_predictions.unpersist()
    test_predictions.unpersist()

# I. Majority-class baseline

class_counts = train.groupBy("label").count().collect()

majority_label = max(
    class_counts,
    key=lambda row: row["count"]
)["label"]

majority_correct = test.filter(
    test.label == majority_label
).count()

results["majority_baseline"] = {
    "predicted_label": float(majority_label),
    "test_accuracy": majority_correct / n_test
}

# J. Save results

results["runtime_seconds"] = time.time() - start

with open(
    "results/classification_baselines.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

train.unpersist()
test.unpersist()

spark.stop()

print("CLASSIFICATION BASELINES COMPLETE")
