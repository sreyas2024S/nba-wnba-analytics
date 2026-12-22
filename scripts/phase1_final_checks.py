from pyspark.sql import SparkSession, functions as F
from pyspark.ml.functions import vector_to_array
from pyspark import StorageLevel
import numpy as np
import json
import time

start = time.time()

PROCESSED_DIR = "processed"
RESULTS_DIR = "results"
OUTLIER_RESULTS_PATH = RESULTS_DIR + "/outlier_results.json"

RARE_THRESHOLD = 0.001

spark = (
    SparkSession.builder
    .appName("Phase1FinalChecks")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

with open(OUTLIER_RESULTS_PATH) as f:
    previous = json.load(f)

configurations = {
    "classification": {
        "numeric": [
            "period",
            "secondsRemaining",
            "shotDistance",
            "xLegacy",
            "yLegacy"
        ],
        "categorical": [
            "league",
            "teamTricode",
            "subType"
        ]
    },
    "regression": {
        "numeric": [
            "period",
            "secondsRemaining",
            "scoreDifference",
            "points_previous_120s",
            "events_previous_120s"
        ],
        "categorical": [
            "league",
            "actionType"
        ]
    }
}

results = {}

# A. Analyze each modeling dataset

for name, config in configurations.items():

    print("\nCHECKING", name.upper(), flush=True)

    numeric = config["numeric"]
    categorical = config["categorical"]

    train = spark.read.parquet(
        f"{PROCESSED_DIR}/{name}_train_selected"
    )

    test = spark.read.parquet(
        f"{PROCESSED_DIR}/{name}_test_selected"
    )

    results[name] = {}

    # B. Verify game-level separation

    train_games = train.select(
        "league", "gameId"
    ).distinct()

    test_games = test.select(
        "league", "gameId"
    ).distinct()

    overlap = train_games.join(
        test_games,
        ["league", "gameId"],
        "inner"
    ).count()

    results[name]["train_test_game_overlap"] = overlap

    print("Game overlap:", overlap, flush=True)

    assert overlap == 0

    # C. Standardized Mahalanobis parameters

    mean = np.array(previous[name]["mean"])

    covariance = np.array(
        previous[name]["covariance"]
    )

    std = np.sqrt(np.diag(covariance))

    correlation = covariance / np.outer(std, std)

    inverse_correlation = np.linalg.inv(correlation)

    z = [
        (F.col(column) - float(mean[i])) / float(std[i])
        for i, column in enumerate(numeric)
    ]

    distance_squared = F.lit(0.0)

    for i in range(len(numeric)):
        for j in range(len(numeric)):

            distance_squared = distance_squared + (
                float(inverse_correlation[i, j]) *
                z[i] * z[j]
            )

    # D. Analyze each split

    for split, df in [
        ("train", train),
        ("test", test)
    ]:

        print(
            "\nChecking", name, split,
            flush=True
        )

        flags = spark.read.parquet(
            f"{PROCESSED_DIR}/{name}_{split}_outlier_flags"
        )

        keys = ["league", "gameId", "actionId"]

        rows = df.count()

        flags_count = flags.count()

        assert flags_count == rows

        scored = df.join(
            flags,
            keys,
            "left"
        ).persist(StorageLevel.MEMORY_AND_DISK)

        joined_rows = scored.count()

        assert joined_rows == rows

        missing_flags = scored.filter(
            F.col("isOutlier").isNull()
        ).count()

        assert missing_flags == 0

        # E. Verify standardized distances

        verification = scored.withColumn(
            "standardizedDistance",
            F.sqrt(
                F.greatest(
                    distance_squared,
                    F.lit(0.0)
                )
            )
        )

        verification_stats = verification.agg(
            F.max(
                F.abs(
                    F.col("standardizedDistance") -
                    F.col("mahalanobisDistance")
                )
            ).alias("max_distance_difference"),
            F.sum(
                (
                    (
                        F.col("standardizedDistance") >
                        previous[name]["threshold_distance"]
                    ) != F.col("isOutlier")
                ).cast("long")
            ).alias("flag_disagreements")
        ).first().asDict()

        print(
            "Standardization verification:",
            verification_stats,
            flush=True
        )

        # F. Numerical outlier profiles

        expressions = [
            F.count("*").alias("rows")
        ]

        for column in numeric:

            expressions.extend([
                F.avg(column).alias(column + "_mean"),
                F.stddev(column).alias(column + "_std"),
                F.min(column).alias(column + "_min"),
                F.max(column).alias(column + "_max")
            ])

        profiles = scored.groupBy(
            "isOutlier"
        ).agg(*expressions)

        profiles.show(truncate=False)

        # G. Missing-value verification

        columns = numeric + categorical + ["label"]

        missing_expressions = []

        for column in columns:

            condition = F.col(column).isNull()

            dtype = dict(scored.dtypes)[column]

            if dtype in ("float", "double"):
                condition = condition | F.isnan(column)

            missing_expressions.append(
                F.sum(
                    condition.cast("long")
                ).alias(column)
            )

        missing = scored.agg(
            *missing_expressions
        ).first().asDict()

        # H. Verify selected feature vectors

        feature_array = vector_to_array(
            F.col("selectedFeatures")
        )

        vector_stats = scored.agg(
            F.min(
                F.size(feature_array)
            ).alias("minimum_dimension"),
            F.max(
                F.size(feature_array)
            ).alias("maximum_dimension"),
            F.sum(
                F.exists(
                    feature_array,
                    lambda x: (
                        x.isNull() |
                        F.isnan(x) |
                        (F.abs(x) == float("inf"))
                    )
                ).cast("long")
            ).alias("invalid_feature_vectors")
        ).first().asDict()

        # I. Save split results

        results[name][split] = {
            "rows": rows,
            "outlier_flag_rows": flags_count,
            "missing_outlier_flags": missing_flags,
            "standardization_verification": verification_stats,
            "numerical_outlier_profiles": [
                row.asDict()
                for row in profiles.collect()
            ],
            "missing_values": missing,
            "feature_vector_statistics": vector_stats
        }

        # J. Identify rare categorical levels

        if split == "train":

            rarity = {}

            for column in categorical:

                frequencies = scored.groupBy(
                    column
                ).agg(
                    F.count("*").alias("count")
                ).withColumn(
                    "percentage",
                    100.0 * F.col("count") / rows
                )

                rare_levels = frequencies.filter(
                    F.col("count") / rows < RARE_THRESHOLD
                ).orderBy("count")

                rare_records = [
                    row.asDict()
                    for row in rare_levels.collect()
                ]

                rarity[column] = {
                    "total_levels": frequencies.count(),
                    "rare_level_count": len(rare_records),
                    "observations_in_rare_levels": sum(
                        row["count"]
                        for row in rare_records
                    ),
                    "rare_levels": rare_records
                }

                print(
                    "\nRARE LEVELS:", column,
                    flush=True
                )

                rare_levels.show(100, False)

            results[name]["categorical_rarity"] = rarity

        scored.unpersist()

# K. Save results

results["rare_frequency_threshold"] = RARE_THRESHOLD

results["runtime_seconds"] = time.time() - start

with open(
    RESULTS_DIR + "/phase1_final_checks.json",
    "w"
) as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nPHASE I FINAL CHECKS COMPLETE", flush=True)

spark.stop()
