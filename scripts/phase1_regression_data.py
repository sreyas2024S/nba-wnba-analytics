from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
from pyspark import StorageLevel
import json
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("RegressionDataPreparation")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Load cleaned events

events = spark.read.parquet("processed/events")

results["original_events"] = events.count()

print("Original events:", results["original_events"], flush=True)

# B. Identify placeholder scores

placeholder = (
    (F.col("scoreHome") == 0) &
    (F.col("scoreAway") == 0)
)

results["zero_score_records"] = events.filter(
    placeholder
).count()

events = events.withColumn(
    "validScore",
    F.when(
        (~placeholder) &
        F.col("scoreHome").isNotNull() &
        F.col("scoreAway").isNotNull(),
        F.struct("scoreHome", "scoreAway")
    )
)

# C. Forward-fill valid scores

game_window = Window.partitionBy(
    "league", "gameId"
).orderBy("actionId")

fill_window = game_window.rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

events = events.withColumn(
    "filledScore",
    F.last("validScore", ignorenulls=True).over(fill_window)
)

events = events.withColumn(
    "homeScore",
    F.coalesce(F.col("filledScore.scoreHome"), F.lit(0.0))
).withColumn(
    "awayScore",
    F.coalesce(F.col("filledScore.scoreAway"), F.lit(0.0))
).withColumn(
    "totalScore",
    F.col("homeScore") + F.col("awayScore")
)

# D. Calculate score changes

events = events.withColumn(
    "previousScore",
    F.coalesce(
        F.lag("totalScore").over(game_window),
        F.lit(0.0)
    )
).withColumn(
    "pointsScored",
    F.col("totalScore") - F.col("previousScore")
)

events = events.persist(StorageLevel.MEMORY_AND_DISK)

print("\nREPAIRED SCORE CHANGE DISTRIBUTION", flush=True)

events.groupBy(
    "league", "pointsScored"
).count().orderBy(
    "league", "pointsScored"
).show(100, False)

# E. Identify suspicious games

suspicious = events.filter(
    (F.col("pointsScored") < -3) |
    (F.col("pointsScored") > 4) |
    (F.col("homeScore") < 0) |
    (F.col("awayScore") < 0)
)

results["suspicious_score_events"] = suspicious.count()

print("\nSUSPICIOUS SCORE EVENTS", flush=True)

suspicious.select(
    "league", "gameId", "actionId",
    "actionType", "homeScore", "awayScore",
    "previousScore", "pointsScored"
).show(30, False)

bad_games = suspicious.select(
    "league", "gameId"
).distinct()

# F. Check game completeness

game_stats = events.groupBy(
    "league", "gameId"
).agg(
    F.max_by("totalScore", "actionId").alias("finalTotal"),
    F.min_by("secondsRemaining", "actionId").alias("startClock"),
    F.max_by("secondsRemaining", "actionId").alias("endClock")
)

invalid_games = game_stats.filter(
    (F.col("finalTotal") <= 0) |
    (F.col("endClock") != 0)
).select("league", "gameId")

bad_games = bad_games.union(
    invalid_games
).distinct()

results["excluded_games"] = bad_games.count()

print("Excluded games:", results["excluded_games"], flush=True)

valid_events = events.join(
    bad_games,
    ["league", "gameId"],
    "left_anti"
)

# G. Convert period clock to milliseconds

valid_events = valid_events.withColumn(
    "clockMillis",
    F.round(F.col("secondsRemaining") * 1000).cast("long")
)

# H. Construct future scoring target

future_window = Window.partitionBy(
    "league", "gameId", "period"
).orderBy(
    F.col("clockMillis").desc()
).rangeBetween(1, 120000)

valid_events = valid_events.withColumn(
    "points_next_120s",
    F.coalesce(
        F.sum("pointsScored").over(future_window),
        F.lit(0.0)
    )
)

# I. Construct historical scoring features

past_window = Window.partitionBy(
    "league", "gameId", "period"
).orderBy(
    F.col("clockMillis").desc()
).rangeBetween(-120000, -1)

valid_events = valid_events.withColumn(
    "points_previous_120s",
    F.coalesce(
        F.sum("pointsScored").over(past_window),
        F.lit(0.0)
    )
).withColumn(
    "events_previous_120s",
    F.count("*").over(past_window)
).withColumn(
    "scoreDifference",
    F.abs(F.col("homeScore") - F.col("awayScore"))
)

# J. Keep complete prediction windows

period_stats = valid_events.groupBy(
    "league", "gameId", "period"
).agg(
    F.max("secondsRemaining").alias("observedPeriodStart"),
    F.min("secondsRemaining").alias("observedPeriodEnd")
)

valid_events = valid_events.join(
    period_stats,
    ["league", "gameId", "period"],
    "inner"
)

regression = valid_events.filter(
    (F.col("secondsRemaining") >=
     F.col("observedPeriodEnd") + 120) &
    (F.col("secondsRemaining") <=
     F.col("observedPeriodStart") - 120) &
    (F.col("points_next_120s") >= 0)
)

# K. Select regression features

regression = regression.select(
    "league",
    "gameId",
    "actionId",
    "YEAR",
    "period",
    "secondsRemaining",
    "homeScore",
    "awayScore",
    "totalScore",
    "scoreDifference",
    "points_previous_120s",
    "events_previous_120s",
    "actionType",
    "points_next_120s"
).persist(StorageLevel.MEMORY_AND_DISK)

results["regression_rows"] = regression.count()

print(
    "Regression rows:",
    results["regression_rows"],
    flush=True
)

# L. Validate regression target

print("\nTARGET STATISTICS", flush=True)

target_stats = regression.agg(
    F.min("points_next_120s").alias("minimum"),
    F.max("points_next_120s").alias("maximum"),
    F.avg("points_next_120s").alias("mean"),
    F.stddev("points_next_120s").alias("stddev")
).first().asDict()

results["target_statistics"] = target_stats

print(target_stats, flush=True)

print("\nRECORDS BY LEAGUE", flush=True)

regression.groupBy("league").count().show()

print("\nTARGET DISTRIBUTION", flush=True)

regression.groupBy(
    "points_next_120s"
).count().orderBy(
    "points_next_120s"
).show(100, False)

print("\nEXAMPLE REGRESSION RECORDS", flush=True)

regression.show(20, False)

# M. Save regression dataset

regression.write.mode("overwrite").parquet(
    "processed/regression"
)

# N. Save results

results["runtime_seconds"] = time.time() - start

with open("results/regression_data_results.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nREGRESSION DATA PREPARATION COMPLETE", flush=True)

regression.unpersist()
events.unpersist()

spark.stop()
