from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
    Bucketizer
)
import json
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("FeaturePreprocessing")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Load cleaned datasets

classification = spark.read.parquet(
    "processed/classification"
)

regression = spark.read.parquet(
    "processed/regression"
).withColumn(
    "label", F.col("points_next_120s")
)

# B. Split datasets by game

def split_by_game(df):
    df = df.withColumn(
        "split",
        F.pmod(
            F.xxhash64("league", "gameId"),
            F.lit(100)
        )
    )

    train = df.filter(
        F.col("split") < 80
    ).drop("split")

    test = df.filter(
        F.col("split") >= 80
    ).drop("split")

    return train, test

# C. Discretize shot distance

bucketizer = Bucketizer(
    splits=[
        float("-inf"),
        4.0,
        10.0,
        16.0,
        24.0,
        float("inf")
    ],
    inputCol="shotDistance",
    outputCol="distanceBucket"
)

classification = bucketizer.transform(classification)

print("\nSHOT DISTANCE BUCKETS", flush=True)

classification.groupBy(
    "distanceBucket"
).agg(
    F.count("*").alias("shots"),
    F.avg("label").alias("makeRate")
).orderBy(
    "distanceBucket"
).show()

# D. Select classification features

classification_numeric = [
    "YEAR",
    "period",
    "secondsRemaining",
    "shotDistance",
    "xLegacy",
    "yLegacy"
]

classification_categorical = [
    "league",
    "teamTricode",
    "subType"
]

# E. Select regression features

regression_numeric = [
    "period",
    "secondsRemaining",
    "totalScore",
    "scoreDifference",
    "points_previous_120s",
    "events_previous_120s"
]

regression_categorical = [
    "league",
    "actionType"
]

# F. Create preprocessing pipeline

def create_pipeline(numeric, categorical):

    indexers = [
        StringIndexer(
            inputCol=col,
            outputCol=col + "_index",
            handleInvalid="keep"
        )
        for col in categorical
    ]

    encoder = OneHotEncoder(
        inputCols=[
            col + "_index"
            for col in categorical
        ],
        outputCols=[
            col + "_encoded"
            for col in categorical
        ],
        dropLast=True,
        handleInvalid="error"
    )

    numeric_assembler = VectorAssembler(
        inputCols=numeric,
        outputCol="numericFeatures"
    )

    scaler = StandardScaler(
        inputCol="numericFeatures",
        outputCol="scaledNumericFeatures",
        withMean=True,
        withStd=True
    )

    assembler = VectorAssembler(
        inputCols=numeric + [
            col + "_encoded"
            for col in categorical
        ],
        outputCol="features"
    )

    scaled_assembler = VectorAssembler(
        inputCols=["scaledNumericFeatures"] + [
            col + "_encoded"
            for col in categorical
        ],
        outputCol="scaledFeatures"
    )

    return Pipeline(
        stages=indexers + [
            encoder,
            numeric_assembler,
            scaler,
            assembler,
            scaled_assembler
        ]
    )

# G. Fit and transform datasets

def prepare_dataset(
    df, numeric, categorical, name
):

    print(
        "\nPREPARING " + name.upper(),
        flush=True
    )

    train, test = split_by_game(df)

    train = train.cache()
    test = test.cache()

    train_count = train.count()
    test_count = test.count()

    print("Training rows:", train_count, flush=True)
    print("Testing rows:", test_count, flush=True)

    # Fit preprocessing using training data only

    pipeline = create_pipeline(
        numeric, categorical
    )

    model = pipeline.fit(train)

    train_processed = model.transform(train)
    test_processed = model.transform(test)

    # Check feature dimensions

    example = train_processed.select(
        "features",
        "scaledFeatures"
    ).first()

    dimensions = len(example["features"])

    print(
        "Feature dimensions:",
        dimensions,
        flush=True
    )

    # Verify no game overlap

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

    print("Overlapping games:", overlap, flush=True)

    if overlap != 0:
        raise ValueError("Train/test game leakage")

    # Inspect feature scaling

    scaler_model = model.stages[
        len(categorical) + 2
    ]

    means = scaler_model.mean.toArray().tolist()
    stds = scaler_model.std.toArray().tolist()

    scaling_stats = {}

    for i, col in enumerate(numeric):
        scaling_stats[col] = {
            "mean": means[i],
            "stddev": stds[i]
        }

    print(
        "\nSCALING STATISTICS",
        flush=True
    )

    print(
        json.dumps(scaling_stats, indent=4),
        flush=True
    )

    # Check classification balance

    if name == "classification":

        print("\nTRAIN CLASS BALANCE", flush=True)

        train.groupBy("label").count().show()

        print("\nTEST CLASS BALANCE", flush=True)

        test.groupBy("label").count().show()

    # Save transformed datasets

    train_processed.write.mode(
        "overwrite"
    ).parquet(
        "processed/" + name + "_train"
    )

    test_processed.write.mode(
        "overwrite"
    ).parquet(
        "processed/" + name + "_test"
    )

    # Save fitted preprocessing pipeline

    model.write().overwrite().save(
        "processed/" + name + "_pipeline"
    )

    results[name] = {
        "training_rows": train_count,
        "testing_rows": test_count,
        "training_games": train_games.count(),
        "testing_games": test_games.count(),
        "overlapping_games": overlap,
        "feature_dimensions": dimensions,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "scaling_statistics": scaling_stats
    }

    train.unpersist()
    test.unpersist()

# H. Prepare classification dataset

prepare_dataset(
    classification,
    classification_numeric,
    classification_categorical,
    "classification"
)

# I. Prepare regression dataset

prepare_dataset(
    regression,
    regression_numeric,
    regression_categorical,
    "regression"
)

# J. Save preprocessing results

results["runtime_seconds"] = time.time() - start

with open("results/feature_results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nFEATURE PREPROCESSING COMPLETE", flush=True)

spark.stop()
