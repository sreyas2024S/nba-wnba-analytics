from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Summarizer
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vectors
from pyspark import StorageLevel
import numpy as np
import json
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("OutlierDetection")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Define numerical features

classification_columns = [
    "period",
    "secondsRemaining",
    "shotDistance",
    "xLegacy",
    "yLegacy"
]

regression_columns = [
    "period",
    "secondsRemaining",
    "scoreDifference",
    "points_previous_120s",
    "events_previous_120s"
]

# Chi-square 99th percentile for five dimensions

threshold_squared = 15.0862724694

# B. Analyze a dataset

def detect_outliers(name, columns):

    print("\nANALYZING", name.upper(), flush=True)

    train = spark.read.parquet(
        "processed/" + name + "_train_selected"
    )

    test = spark.read.parquet(
        "processed/" + name + "_test_selected"
    )

    assembler = VectorAssembler(
        inputCols=columns,
        outputCol="outlierFeatures"
    )

    train = assembler.transform(train)

    test = assembler.transform(test)

    # C. Estimate training mean and covariance

    vectors = train.select(
        "outlierFeatures"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    mean = vectors.select(
        Summarizer.mean(
            F.col("outlierFeatures")
        ).alias("mean")
    ).first()["mean"].toArray()

    matrix = RowMatrix(
        vectors.rdd.map(
            lambda row: Vectors.fromML(row[0])
        )
    )

    covariance = matrix.computeCovariance().toArray()

    if np.linalg.matrix_rank(covariance) != len(columns):

        raise ValueError("Singular outlier covariance matrix")

    inverse = np.linalg.inv(covariance)

    vectors.unpersist()

    print("Mean:", mean.tolist(), flush=True)

    print("Covariance:", covariance.tolist(), flush=True)

    # D. Construct Mahalanobis distance expression

    distance_squared = F.lit(0.0)

    for i, col_i in enumerate(columns):

        for j, col_j in enumerate(columns):

            distance_squared = distance_squared + (
                F.lit(float(inverse[i, j])) *
                (F.col(col_i) - F.lit(float(mean[i]))) *
                (F.col(col_j) - F.lit(float(mean[j])))
            )

    results[name] = {
        "features": columns,
        "mean": mean.tolist(),
        "covariance": covariance.tolist(),
        "threshold_squared": threshold_squared,
        "threshold_distance": float(
            np.sqrt(threshold_squared)
        )
    }

    # E. Calculate distances for both splits

    for split, df in [
        ("train", train),
        ("test", test)
    ]:

        scored = df.withColumn(
            "mahalanobisDistance",
            F.sqrt(
                F.greatest(
                    distance_squared,
                    F.lit(0.0)
                )
            )
        ).withColumn(
            "isOutlier",
            F.col("mahalanobisDistance") >
            float(np.sqrt(threshold_squared))
        )

        scored = scored.persist(
            StorageLevel.MEMORY_AND_DISK
        )

        # F. Calculate outlier statistics

        stats = scored.agg(
            F.count("*").alias("rows"),
            F.sum(
                F.col("isOutlier").cast("long")
            ).alias("outliers"),
            F.avg(
                "mahalanobisDistance"
            ).alias("mean_distance"),
            F.max(
                "mahalanobisDistance"
            ).alias("max_distance")
        ).first().asDict()

        stats["outlier_percentage"] = (
            100.0 * stats["outliers"] / stats["rows"]
        )

        quantiles = scored.approxQuantile(
            "mahalanobisDistance",
            [0.50, 0.90, 0.95, 0.99, 0.999],
            0.0001
        )

        stats["distance_quantiles"] = {
            str(q): value
            for q, value in zip(
                [0.50, 0.90, 0.95, 0.99, 0.999],
                quantiles
            )
        }

        results[name][split] = stats

        print(
            "\n" + split.upper() + " STATISTICS",
            flush=True
        )

        print(
            json.dumps(stats, indent=4),
            flush=True
        )

        # G. Inspect extreme observations

        print("\nMOST EXTREME OBSERVATIONS", flush=True)

        scored.select(
            "league",
            "gameId",
            "actionId",
            *columns,
            "label",
            "mahalanobisDistance"
        ).orderBy(
            F.desc("mahalanobisDistance")
        ).show(20, False)

        # H. Summarize outliers by league

        league_stats = scored.groupBy(
            "league"
        ).agg(
            F.count("*").alias("rows"),
            F.sum(
                F.col("isOutlier").cast("long")
            ).alias("outliers")
        ).withColumn(
            "percentage",
            100.0 * F.col("outliers") / F.col("rows")
        )

        league_stats.show()

        results[name][split]["league_statistics"] = [
            row.asDict()
            for row in league_stats.collect()
        ]

        # I. Save distance histogram

        histogram = scored.withColumn(
            "distanceBucket",
            F.least(
                F.floor(
                    F.col("mahalanobisDistance")
                ),
                F.lit(20)
            )
        ).groupBy(
            "distanceBucket"
        ).count().orderBy("distanceBucket")

        results[name][split]["histogram"] = [
            row.asDict()
            for row in histogram.collect()
        ]

        # J. Save outlier flags

        scored.select(
            "league",
            "gameId",
            "actionId",
            "mahalanobisDistance",
            "isOutlier"
        ).write.mode("overwrite").parquet(
            "processed/" + name + "_" +
            split + "_outlier_flags"
        )

        scored.unpersist()

# K. Run outlier detection

detect_outliers(
    "classification",
    classification_columns
)

detect_outliers(
    "regression",
    regression_columns
)

# L. Save results

results["runtime_seconds"] = time.time() - start

with open("results/outlier_results.json", "w") as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nOUTLIER DETECTION COMPLETE", flush=True)

spark.stop()
