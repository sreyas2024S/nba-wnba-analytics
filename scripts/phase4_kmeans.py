import json
import csv
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler
)

from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

from pyspark import StorageLevel

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase4KMeans")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# B. Load cleaned shot data

columns = [
    "league",
    "gameId",
    "actionId",
    "xLegacy",
    "yLegacy",
    "shotDistance",
    "label"
]

data = spark.read.parquet(
    "processed/classification"
).select(*columns)

n = data.count()

print("Total shot attempts:", n, flush=True)

assert n == 6911601

# C. Assemble and standardize features

feature_columns = [
    "xLegacy",
    "yLegacy",
    "shotDistance"
]

assembler = VectorAssembler(
    inputCols=feature_columns,
    outputCol="rawClusterFeatures"
)

assembled = assembler.transform(data)

scaler = StandardScaler(
    inputCol="rawClusterFeatures",
    outputCol="clusterFeatures",
    withMean=True,
    withStd=True
)

scaler_model = scaler.fit(assembled)

data = scaler_model.transform(
    assembled
).select(
    *columns,
    "clusterFeatures"
).persist(StorageLevel.MEMORY_AND_DISK)

data.count()

scaler_model.write().overwrite().save(
    "processed/clustering_scaler"
)

means = scaler_model.mean.toArray()
stds = scaler_model.std.toArray()

print("Feature means:", means.tolist())
print("Feature standard deviations:", stds.tolist())

data.write.mode("overwrite").parquet(
    "processed/clustering_features"
)

# D. Configure silhouette evaluator

evaluator = ClusteringEvaluator(
    featuresCol="clusterFeatures",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

# E. Train models for different cluster counts

k_values = list(range(2, 11))

search_results = []

best_model = None
best_silhouette = -1.0
best_k = None

for k in k_values:

    print("Training K-means with k =", k, flush=True)

    model_start = time.time()

    estimator = KMeans(
        featuresCol="clusterFeatures",
        predictionCol="prediction",
        k=k,
        initMode="k-means||",
        initSteps=2,
        maxIter=30,
        tol=1e-4,
        seed=42
    )

    model = estimator.fit(data)

    predictions = model.transform(data)

    silhouette = evaluator.evaluate(predictions)

    wcss = model.summary.trainingCost

    row = {
        "k": k,
        "silhouette": float(silhouette),
        "wcss": float(wcss),
        "iterations": model.summary.numIter,
        "training_evaluation_seconds": (
            time.time() - model_start
        )
    }

    search_results.append(row)

    print(json.dumps(row, indent=4), flush=True)

    if silhouette > best_silhouette:

        best_silhouette = silhouette
        best_model = model
        best_k = k

        best_model.write().overwrite().save(
            "processed/kmeans_model"
        )

    with open(
        "results/kmeans_search.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(search_results[0].keys())
        )

        writer.writeheader()
        writer.writerows(search_results)

# F. Analyze the best model

print("Best k:", best_k, flush=True)
print("Best silhouette:", best_silhouette, flush=True)

predictions = best_model.transform(
    data
).withColumnRenamed(
    "prediction", "kmeans_cluster"
).persist(StorageLevel.MEMORY_AND_DISK)

cluster_rows = predictions.groupBy(
    "kmeans_cluster"
).agg(
    F.count("*").alias("shots"),
    F.avg("xLegacy").alias("mean_x"),
    F.avg("yLegacy").alias("mean_y"),
    F.avg("shotDistance").alias("mean_distance"),
    F.avg("label").alias("made_rate")
).orderBy(
    "kmeans_cluster"
).collect()

cluster_profiles = []

for row in cluster_rows:

    profile = row.asDict()

    profile["percentage"] = (
        100 * profile["shots"] / n
    )

    cluster_profiles.append(profile)

    print(json.dumps(profile, indent=4))

# G. Export cluster centers in original units

centers = []

for i, center in enumerate(
    best_model.clusterCenters()
):

    original = center * stds + means

    centers.append({
        "cluster": i,
        "xLegacy": float(original[0]),
        "yLegacy": float(original[1]),
        "shotDistance": float(original[2])
    })

# H. Analyze clusters by league

league_profiles = [
    row.asDict()
    for row in predictions.groupBy(
        "league",
        "kmeans_cluster"
    ).agg(
        F.count("*").alias("shots"),
        F.avg("shotDistance").alias("mean_distance"),
        F.avg("label").alias("made_rate")
    ).orderBy(
        "league",
        "kmeans_cluster"
    ).collect()
]

# I. Save cluster profiles

with open(
    "results/kmeans_cluster_profiles.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(cluster_profiles[0].keys())
    )

    writer.writeheader()
    writer.writerows(cluster_profiles)

# J. Save predictions for GMM comparison

predictions.write.mode("overwrite").parquet(
    "processed/kmeans_predictions"
)

# K. Export a small visualization sample

sample = predictions.select(
    "xLegacy",
    "yLegacy",
    "shotDistance",
    "league",
    "label",
    "kmeans_cluster"
).sample(
    False,
    6000 / n,
    seed=42
).limit(5000).collect()

with open(
    "results/kmeans_plot_sample.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "xLegacy",
        "yLegacy",
        "shotDistance",
        "league",
        "label",
        "kmeans_cluster"
    ])

    writer.writerows(sample)

# L. Save final results

results = {
    "total_rows": n,
    "features": feature_columns,
    "feature_means": means.tolist(),
    "feature_stds": stds.tolist(),
    "search_results": search_results,
    "best_k": best_k,
    "best_silhouette": float(best_silhouette),
    "cluster_profiles": cluster_profiles,
    "cluster_centers": centers,
    "league_profiles": league_profiles,
    "plot_sample_rows": len(sample),
    "runtime_seconds": time.time() - start
}

with open(
    "results/kmeans_results.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

predictions.unpersist()
data.unpersist()

spark.stop()

print("K-MEANS CLUSTERING COMPLETE")
