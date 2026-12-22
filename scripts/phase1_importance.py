from pyspark.sql import SparkSession
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.regression import RandomForestRegressor
from pyspark import StorageLevel
import json
import csv
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("RandomForestFeatureImportance")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Load feature names

with open("results/feature_selection_results.json") as f:

    selection = json.load(f)

# B. Train random forest

def analyze_importance(name):

    print("\nANALYZING", name.upper(), flush=True)

    df = spark.read.parquet(
        "processed/" + name + "_train_selected"
    ).select(
        "selectedFeatures", "label"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    rows = df.count()

    print("Training rows:", rows, flush=True)

    names = selection[name]["selected_features"]

    if name == "classification":

        rf = RandomForestClassifier(
            featuresCol="selectedFeatures",
            labelCol="label",
            numTrees=20,
            maxDepth=5,
            maxBins=32,
            seed=42
        )

    else:

        rf = RandomForestRegressor(
            featuresCol="selectedFeatures",
            labelCol="label",
            numTrees=20,
            maxDepth=5,
            maxBins=32,
            seed=42
        )

    model_start = time.time()

    model = rf.fit(df)

    runtime = time.time() - model_start

    # C. Extract feature importance

    values = model.featureImportances.toArray()

    importance = sorted(
        [
            {
                "feature": feature,
                "importance": float(value)
            }
            for feature, value in zip(names, values)
        ],
        key=lambda x: x["importance"],
        reverse=True
    )

    print("\nTOP 20 FEATURES", flush=True)

    for item in importance[:20]:

        print(
            item["feature"],
            item["importance"],
            flush=True
        )

    # D. Aggregate categorical importance

    grouped = {}

    for item in importance:

        feature = item["feature"]

        if "_encoded_" in feature:

            feature = feature.split("_encoded_")[0]

        grouped[feature] = (
            grouped.get(feature, 0.0) +
            item["importance"]
        )

    grouped = dict(sorted(
        grouped.items(),
        key=lambda x: x[1],
        reverse=True
    ))

    print("\nGROUPED FEATURE IMPORTANCE", flush=True)

    print(json.dumps(grouped, indent=4), flush=True)

    # E. Save importance results

    with open(
        "results/" + name + "_importance.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["feature", "importance"])

        for item in importance:

            writer.writerow([
                item["feature"],
                item["importance"]
            ])

    with open(
        "results/" + name + "_grouped_importance.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["feature", "importance"])

        for feature, value in grouped.items():

            writer.writerow([feature, value])

    results[name] = {
        "training_rows": rows,
        "num_trees": 20,
        "max_depth": 5,
        "training_seconds": runtime,
        "importance": importance,
        "grouped_importance": grouped
    }

    df.unpersist()

# F. Analyze both datasets

analyze_importance("classification")

analyze_importance("regression")

# G. Save summary

results["runtime_seconds"] = time.time() - start

with open("results/importance_results.json", "w") as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nFEATURE IMPORTANCE COMPLETE", flush=True)

spark.stop()
