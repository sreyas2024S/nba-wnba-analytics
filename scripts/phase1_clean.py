from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
from pyspark import StorageLevel
import json
import os
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("BasketballPhase1Cleaning")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

base = "/home/sreyas/cs5644/term_project/nba_wnba/"
output = "/home/sreyas/cs5644/term_project/final/"

os.makedirs(output + "results", exist_ok=True)
os.makedirs(output + "processed", exist_ok=True)

results = {}

# A. LOAD DATASET

sources = [
    ("nbastatsv3.parquet", "NBA"),
    ("nbastatsv3_po.parquet", "NBA"),
    ("wnba_nbastatsv3.parquet", "WNBA"),
    ("wnba_nbastatsv3_po.parquet", "WNBA")
]

df = None

for filename, league in sources:
    part = spark.read.parquet(base + filename)
    part = part.withColumn("league", F.lit(league))

    df = part if df is None else df.unionByName(part)

original_count = df.count()

results["original_rows"] = original_count
results["original_columns"] = len(df.columns)

print("Original rows:", original_count, flush=True)


# B. REMOVE EXACT DUPLICATES

clean = df.dropDuplicates()

clean = clean.persist(StorageLevel.MEMORY_AND_DISK)

unique_count = clean.count()

results["unique_rows"] = unique_count
results["duplicates_removed"] = (
    original_count - unique_count
)

print("Unique rows:", unique_count, flush=True)
print("Duplicates removed:",
      original_count - unique_count, flush=True)

# Verify event identifier uniqueness

duplicate_ids = (
    clean.groupBy("league", "gameId", "actionId")
    .count()
    .filter(F.col("count") > 1)
    .count()
)

results["remaining_duplicate_ids"] = duplicate_ids

print("Remaining repeated event IDs:",
      duplicate_ids, flush=True)


# C. CONVERT GAME CLOCK

clock_pattern = r"^PT(\d+)M(\d+(?:\.\d+)?)S$"

valid_clock = F.col("clock").rlike(clock_pattern)

minutes = F.when(
    valid_clock,
    F.regexp_extract("clock", clock_pattern, 1)
    .cast("double")
)

seconds = F.when(
    valid_clock,
    F.regexp_extract("clock", clock_pattern, 2)
    .cast("double")
)

events = clean.withColumn(
    "secondsRemaining",
    minutes * 60 + seconds
)

invalid_clock = events.filter(
    F.col("secondsRemaining").isNull() |
    (F.col("secondsRemaining") < 0) |
    (seconds >= 60)
).count()

results["invalid_clocks"] = invalid_clock

print("Invalid clocks:", invalid_clock, flush=True)

events = events.filter(
    F.col("secondsRemaining").isNotNull() &
    (F.col("secondsRemaining") >= 0) &
    (seconds < 60)
)


# D. HANDLE MISSING CATEGORICAL VALUES

categorical_columns = [
    "teamTricode",
    "actionType",
    "subType"
]

missing_expressions = []

for name in categorical_columns:
    missing_expressions.append(
        F.count(
            F.when(
                F.col(name).isNull() |
                (F.trim(F.col(name)) == ""),
                1
            )
        ).alias(name)
    )

results["categorical_missing_before"] = (
    events.agg(*missing_expressions)
    .first()
    .asDict()
)

for name in categorical_columns:
    events = events.withColumn(
        name,
        F.when(
            F.col(name).isNull() |
            (F.trim(F.col(name)) == ""),
            F.lit("Unknown")
        ).otherwise(F.trim(F.col(name)))
    )

results["categorical_missing_after"] = (
    events.agg(*missing_expressions)
    .first()
    .asDict()
)

print("Missing categories before:",
      results["categorical_missing_before"],
      flush=True)

print("Missing categories after:",
      results["categorical_missing_after"],
      flush=True)


# E. PREPARE CLASSIFICATION DATA

shots = events.filter(F.col("isFieldGoal") == 1)

shots = shots.withColumn(
    "target",
    F.lower(F.trim(F.col("shotResult")))
)

shots_before = shots.count()

shots = shots.filter(
    F.col("target").isin("made", "missed")
)

valid_shots = shots.count()

results["field_goals_before_filter"] = shots_before
results["invalid_shot_labels"] = (
    shots_before - valid_shots
)

shots = shots.withColumn(
    "label",
    F.when(
        F.col("target") == "made", 1.0
    ).otherwise(0.0)
)


# F. PHYSICAL VALIDITY CHECK

invalid_shot = (
    F.col("shotDistance").isNull() |
    (F.col("shotDistance") < 0) |
    (F.col("shotDistance") > 100) |
    F.col("xLegacy").isNull() |
    F.col("yLegacy").isNull()
)

invalid_shot_count = shots.filter(
    invalid_shot
).count()

results["invalid_shots_removed"] = invalid_shot_count

print("Physically invalid shots:",
      invalid_shot_count, flush=True)

shots.filter(invalid_shot).select(
    "league",
    "gameId",
    "actionId",
    "shotDistance",
    "xLegacy",
    "yLegacy"
).show(20, truncate=False)

shots = shots.filter(~invalid_shot)


# G. CLASSIFICATION FEATURE SELECTION

classification = shots.select(
    "league",
    "gameId",
    "actionId",
    "YEAR",
    "period",
    "secondsRemaining",
    "shotDistance",
    "xLegacy",
    "yLegacy",
    "teamTricode",
    "subType",
    "label"
)

classification = classification.persist(
    StorageLevel.MEMORY_AND_DISK
)

classification_count = classification.count()

results["classification_rows"] = classification_count

print("Classification records:",
      classification_count, flush=True)

# Inspect subtype for potential target leakage

print("\nSHOT SUBTYPE DISTRIBUTION", flush=True)

classification.groupBy("subType").count().orderBy(
    F.desc("count")
).show(100, truncate=False)


# H. FINAL CLASS DISTRIBUTION

class_counts = (
    classification.groupBy("label")
    .count()
    .collect()
)

results["class_distribution"] = {}

for row in class_counts:
    label = "made" if row["label"] == 1.0 else "missed"

    count = row["count"]
    percentage = 100 * count / classification_count

    results["class_distribution"][label] = {
        "count": count,
        "percentage": percentage
    }

    print(
        f"{label}: {count:,} ({percentage:.2f}%)",
        flush=True
    )


# I. SAVE CLASSIFICATION DATASET

classification.write.mode("overwrite").parquet(
    output + "processed/classification"
)

print("Classification dataset saved.", flush=True)

classification.unpersist()


# J. SAVE CLEANED EVENT DATA

event_columns = [
    "league",
    "gameId",
    "actionId",
    "actionNumber",
    "YEAR",
    "period",
    "secondsRemaining",
    "scoreHome",
    "scoreAway",
    "actionType",
    "subType",
    "isFieldGoal",
    "shotDistance"
]

events.select(*event_columns).write.mode(
    "overwrite"
).parquet(
    output + "processed/events"
)

print("Cleaned event dataset saved.", flush=True)


# K. SAVE CLEANING RESULTS

results["runtime_seconds"] = time.time() - start

with open(output + "results/cleaning_results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nCLEANING COMPLETE", flush=True)

clean.unpersist()
spark.stop()
