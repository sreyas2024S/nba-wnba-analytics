from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("RegressionValidation")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

events = spark.read.parquet("processed/events")

# A. Check period lengths

print("\nPERIOD LENGTHS", flush=True)

events.groupBy("league", "YEAR", "period").agg(
    F.count("*").alias("records"),
    F.max("secondsRemaining").alias("max_seconds"),
    F.min("secondsRemaining").alias("min_seconds")
).orderBy(
    "league", "YEAR", "period"
).show(500, truncate=False)

# B. Check maximum period per game

print("\nMAXIMUM PERIOD PER GAME", flush=True)

games = events.groupBy(
    "league", "gameId", "YEAR"
).agg(
    F.max("period").alias("max_period")
)

games.groupBy(
    "league", "YEAR", "max_period"
).count().orderBy(
    "league", "YEAR", "max_period"
).show(500, truncate=False)

# C. Check score availability

print("\nSCORE AVAILABILITY", flush=True)

events.groupBy("league").agg(
    F.count("*").alias("rows"),
    F.count("scoreHome").alias("home_available"),
    F.count("scoreAway").alias("away_available")
).show()

# D. Forward-fill scores

w = Window.partitionBy(
    "league", "gameId"
).orderBy(
    "actionId"
).rowsBetween(
    Window.unboundedPreceding,
    Window.currentRow
)

scored = events.withColumn(
    "homeScore",
    F.last("scoreHome", ignorenulls=True).over(w)
).withColumn(
    "awayScore",
    F.last("scoreAway", ignorenulls=True).over(w)
)

scored = scored.withColumn(
    "totalScore",
    F.col("homeScore") + F.col("awayScore")
)

scored = scored.cache()

# E. Check remaining missing scores

print("\nREMAINING MISSING SCORES", flush=True)

scored.groupBy("league").agg(
    F.count(
        F.when(F.col("homeScore").isNull(), 1)
    ).alias("missing_home"),
    F.count(
        F.when(F.col("awayScore").isNull(), 1)
    ).alias("missing_away")
).show()

# F. Validate score progression

order_window = Window.partitionBy(
    "league", "gameId"
).orderBy("actionId")

checked = scored.withColumn(
    "previousScore",
    F.lag("totalScore").over(order_window)
).withColumn(
    "scoreChange",
    F.col("totalScore") - F.col("previousScore")
)

print("\nSCORE CHANGE DISTRIBUTION", flush=True)

checked.groupBy(
    "league", "scoreChange"
).count().orderBy(
    "league", "scoreChange"
).show(100, truncate=False)

# G. Check event ordering

checked = checked.withColumn(
    "previousPeriod",
    F.lag("period").over(order_window)
).withColumn(
    "previousClock",
    F.lag("secondsRemaining").over(order_window)
)

print("\nPERIOD ORDER VIOLATIONS", flush=True)

checked.filter(
    F.col("period") < F.col("previousPeriod")
).groupBy("league").count().show()

print("\nCLOCK ORDER VIOLATIONS", flush=True)

checked.filter(
    (F.col("period") == F.col("previousPeriod")) &
    (F.col("secondsRemaining") > F.col("previousClock"))
).groupBy("league").count().show()

# H. Check final game scores

print("\nFINAL SCORE STATISTICS", flush=True)

final_scores = scored.groupBy(
    "league", "gameId"
).agg(
    F.max_by(
        "totalScore", "actionId"
    ).alias("finalTotal")
)

final_scores.groupBy("league").agg(
    F.count("*").alias("games"),
    F.min("finalTotal").alias("minimum"),
    F.avg("finalTotal").alias("mean"),
    F.max("finalTotal").alias("maximum")
).show()

# I. Save validated scores

scored.write.mode("overwrite").parquet(
    "processed/scored_events"
)

print("Scored events saved.", flush=True)

print(
    "Runtime seconds:", time.time() - start,
    flush=True
)

print("REGRESSION VALIDATION COMPLETE", flush=True)

scored.unpersist()
spark.stop()
