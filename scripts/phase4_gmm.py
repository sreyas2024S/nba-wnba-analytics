import json
import csv
import time

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml.clustering import GaussianMixture
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import vector_to_array

from pyspark import StorageLevel

start = time.time()

# A. Initialize Spark

spark = (
    SparkSession.builder
    .appName("Phase4GaussianMixture")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("INFO")

# B. Load K-means results and features

with open("results/kmeans_results.json") as f:
    kmeans_results = json.load(f)

k = kmeans_results["best_k"]

data = spark.read.parquet(
    "processed/kmeans_predictions"
).persist(StorageLevel.MEMORY_AND_DISK)

n = data.count()

assert n == 6911601

print("Total observations:", n, flush=True)
print("Number of components:", k, flush=True)

# C. Train Gaussian mixture model

gmm = GaussianMixture(
    featuresCol="clusterFeatures",
    predictionCol="gmm_cluster",
    probabilityCol="gmm_probability",
    k=k,
    maxIter=30,
    weightCol="frequency",
    tol=1e-2,
    seed=42
)

print("Training GMM", flush=True)

training_start = time.time()

weighted_data = data.groupBy(
    "clusterFeatures"
).agg(
    F.count("*").cast("double").alias("frequency")
).repartition(64).persist(
    StorageLevel.MEMORY_AND_DISK
)

unique_rows = weighted_data.count()

total_weight = weighted_data.agg(
    F.sum("frequency")
).first()[0]

assert int(total_weight) == n

print("Unique feature vectors:", unique_rows, flush=True)
print("Total observation weight:", total_weight, flush=True)
print("Compression ratio:", n / unique_rows, flush=True)

model = gmm.fit(weighted_data)

weighted_data.unpersist()

training_seconds = time.time() - training_start

print(
    "Training seconds:",
    training_seconds,
    flush=True
)

model.write().overwrite().save(
    "processed/gmm_model"
)

# D. Generate soft cluster assignments

predictions = model.transform(data)

predictions = predictions.withColumn(
    "probabilities",
    vector_to_array("gmm_probability")
)

predictions = predictions.withColumn(
    "confidence",
    F.array_max("probabilities")
)

predictions = predictions.withColumn(
    "entropy",
    F.aggregate(
        F.col("probabilities"),
        F.lit(0.0),
        lambda acc, p: acc - F.when(
            p > 0,
            p * F.log(p)
        ).otherwise(0.0)
    )
)

predictions = predictions.persist(
    StorageLevel.MEMORY_AND_DISK
)

predictions.count()

# E. Evaluate hard GMM assignments

evaluator = ClusteringEvaluator(
    featuresCol="clusterFeatures",
    predictionCol="gmm_cluster",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

gmm_silhouette = evaluator.evaluate(
    predictions
)

print(
    "GMM silhouette:",
    gmm_silhouette,
    flush=True
)

# F. Analyze GMM cluster profiles

cluster_rows = predictions.groupBy(
    "gmm_cluster"
).agg(
    F.count("*").alias("shots"),
    F.avg("xLegacy").alias("mean_x"),
    F.avg("yLegacy").alias("mean_y"),
    F.avg("shotDistance").alias("mean_distance"),
    F.avg("label").alias("made_rate"),
    F.avg("confidence").alias("mean_confidence"),
    F.avg("entropy").alias("mean_entropy")
).orderBy(
    "gmm_cluster"
).collect()

cluster_profiles = []

for row in cluster_rows:

    profile = row.asDict()

    profile["percentage"] = (
        100 * profile["shots"] / n
    )

    cluster_profiles.append(profile)

    print(json.dumps(profile, indent=4))

# G. Analyze assignment confidence

confidence_stats = predictions.agg(
    F.avg("confidence").alias("mean_confidence"),
    F.stddev("confidence").alias("std_confidence"),
    F.min("confidence").alias("min_confidence"),
    F.max("confidence").alias("max_confidence"),
    F.avg("entropy").alias("mean_entropy"),

    F.sum(
        F.when(
            F.col("confidence") < 0.60, 1
        ).otherwise(0)
    ).alias("low_confidence"),

    F.sum(
        F.when(
            (F.col("confidence") >= 0.60)
            & (F.col("confidence") < 0.80),
            1
        ).otherwise(0)
    ).alias("moderate_confidence"),

    F.sum(
        F.when(
            (F.col("confidence") >= 0.80)
            & (F.col("confidence") < 0.95),
            1
        ).otherwise(0)
    ).alias("high_confidence"),

    F.sum(
        F.when(
            F.col("confidence") >= 0.95, 1
        ).otherwise(0)
    ).alias("very_high_confidence")

).first().asDict()

confidence_quantiles = predictions.approxQuantile(
    "confidence",
    [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99],
    0.001
)

print(
    json.dumps(confidence_stats, indent=4)
)

# H. Compare K-means and GMM assignments

contingency = [
    row.asDict()
    for row in predictions.groupBy(
        "kmeans_cluster",
        "gmm_cluster"
    ).count().orderBy(
        "kmeans_cluster",
        "gmm_cluster"
    ).collect()
]

with open(
    "results/cluster_contingency.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "kmeans_cluster",
            "gmm_cluster",
            "count"
        ]
    )

    writer.writeheader()
    writer.writerows(contingency)

# I. Calculate adjusted Rand index

def choose2(x):
    return x * (x - 1) / 2

row_totals = {}
col_totals = {}

for row in contingency:

    a = row["kmeans_cluster"]
    b = row["gmm_cluster"]
    count = row["count"]

    row_totals[a] = (
        row_totals.get(a, 0) + count
    )

    col_totals[b] = (
        col_totals.get(b, 0) + count
    )

index = sum(
    choose2(row["count"])
    for row in contingency
)

row_index = sum(
    choose2(v)
    for v in row_totals.values()
)

col_index = sum(
    choose2(v)
    for v in col_totals.values()
)

expected_index = (
    row_index * col_index / choose2(n)
)

max_index = (
    row_index + col_index
) / 2

denominator = max_index - expected_index

ari = (
    (index - expected_index) / denominator
    if denominator != 0
    else 1.0
)

print(
    "Adjusted Rand index:",
    ari,
    flush=True
)

# J. Export Gaussian component parameters

components = []

gaussians = model.gaussiansDF.collect()

for i, row in enumerate(gaussians):

    components.append({
        "component": i,
        "weight": float(model.weights[i]),
        "mean": row["mean"].toArray().tolist(),
        "covariance": (
            row["cov"].toArray().tolist()
        )
    })

# K. Compare cluster profiles by league

league_profiles = [
    row.asDict()
    for row in predictions.groupBy(
        "league",
        "gmm_cluster"
    ).agg(
        F.count("*").alias("shots"),
        F.avg("shotDistance").alias("mean_distance"),
        F.avg("label").alias("made_rate"),
        F.avg("confidence").alias("mean_confidence")
    ).orderBy(
        "league",
        "gmm_cluster"
    ).collect()
]

# L. Export confidence histogram

histogram = predictions.withColumn(
    "confidence_bin",
    F.least(
        F.floor(F.col("confidence") * 20),
        F.lit(19)
    ).cast("int")
).groupBy(
    "confidence_bin"
).count().orderBy(
    "confidence_bin"
).collect()

with open(
    "results/gmm_confidence_histogram.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "lower_bound",
        "upper_bound",
        "count"
    ])

    for row in histogram:

        b = row["confidence_bin"]

        writer.writerow([
            b / 20,
            (b + 1) / 20,
            row["count"]
        ])

# M. Export visualization sample

sample_columns = [
    "xLegacy",
    "yLegacy",
    "shotDistance",
    "league",
    "label",
    "kmeans_cluster",
    "gmm_cluster",
    "confidence",
    "entropy"
]

sample = predictions.select(
    *sample_columns,
    "probabilities"
).sample(
    False,
    6000 / n,
    seed=42
).limit(5000).collect()

with open(
    "results/gmm_plot_sample.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        *sample_columns,
        *[
            f"probability_{i}"
            for i in range(k)
        ]
    ])

    for row in sample:

        writer.writerow([
            *[row[c] for c in sample_columns],
            *row["probabilities"]
        ])

# N. Save GMM cluster profiles

with open(
    "results/gmm_cluster_profiles.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=list(cluster_profiles[0].keys())
    )

    writer.writeheader()
    writer.writerows(cluster_profiles)

# O. Save full predictions

predictions.write.mode("overwrite").parquet(
    "processed/gmm_predictions"
)

# P. Save final results

results = {
    "total_rows": n,
    "k": k,
    "training_seconds": training_seconds,
    "unique_training_vectors": unique_rows,
    "total_observation_weight": total_weight,
    "weighted_training": True,
    "unique_training_vectors": unique_rows,
    "total_observation_weight": total_weight,
    "weighted_training": True,
    "iterations": model.summary.numIter,
    "log_likelihood": float(
        model.summary.logLikelihood
    ),
    "kmeans_silhouette": (
        kmeans_results["best_silhouette"]
    ),
    "gmm_silhouette": float(gmm_silhouette),
    "adjusted_rand_index": float(ari),
    "cluster_profiles": cluster_profiles,
    "confidence_statistics": confidence_stats,
    "confidence_quantiles": confidence_quantiles,
    "components": components,
    "contingency": contingency,
    "league_profiles": league_profiles,
    "plot_sample_rows": len(sample),
    "runtime_seconds": time.time() - start
}

with open(
    "results/gmm_results.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))

predictions.unpersist()
data.unpersist()

spark.stop()

print("GAUSSIAN MIXTURE CLUSTERING COMPLETE")
