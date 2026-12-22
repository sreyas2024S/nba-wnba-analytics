from pyspark.sql import SparkSession, functions as F
from pyspark.sql.window import Window
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("ScoreInspection")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

events = spark.read.parquet("processed/scored_events")

# A. Inspect score resets

w = Window.partitionBy(
    "league", "gameId"
).orderBy("actionId")

checked = events.withColumn(
    "previousScore",
    F.lag("totalScore").over(w)
).withColumn(
    "scoreChange",
    F.col("totalScore") - F.col("previousScore")
)

checked = checked.cache()

resets = checked.filter(F.col("scoreChange") < -10)

print("\nLARGE SCORE DECREASES", flush=True)

resets.groupBy("league", "actionType").agg(
    F.count("*").alias("count")
).orderBy(F.desc("count")).show(50, False)

resets.select(
    "league",
    "gameId",
    "actionId",
    "period",
    "secondsRemaining",
    "actionType",
    "scoreHome",
    "scoreAway",
    "previousScore",
    "totalScore",
    "scoreChange"
).show(30, False)

# B. Inspect zero scores

print("\nZERO SCORE RECORDS", flush=True)

events.filter(
    (F.col("scoreHome") == 0) &
    (F.col("scoreAway") == 0)
).groupBy(
    "league", "period", "actionType"
).count().orderBy(
    F.desc("count")
).show(50, False)

# C. Inspect example game

example = resets.select("league", "gameId").first()

if example is not None:
    print("\nEXAMPLE GAME WITH SCORE RESETS", flush=True)

    checked.filter(
        (F.col("league") == example["league"]) &
        (F.col("gameId") == example["gameId"])
    ).select(
        "actionId",
        "period",
        "secondsRemaining",
        "actionType",
        "scoreHome",
        "scoreAway",
        "totalScore",
        "scoreChange"
    ).orderBy("actionId").show(600, False)

# D. Check scoring event availability

print("\nSCORING EVENT AVAILABILITY", flush=True)

events.filter(
    F.col("actionType").isin("Made Shot", "Free Throw")
).groupBy(
    "league", "actionType"
).agg(
    F.count("*").alias("rows"),
    F.count("scoreHome").alias("available_home"),
    F.count("scoreAway").alias("available_away")
).show(20, False)

# E. Inspect period formats by game

periods = events.groupBy(
    "league", "gameId", "period"
).agg(
    F.max("secondsRemaining").alias("periodLength")
)

print("\nOBSERVED PERIOD LENGTHS", flush=True)

periods.groupBy(
    "league", "period", "periodLength"
).count().orderBy(
    "league", "period", F.desc("count")
).show(100, False)

print("\nRuntime:", time.time() - start, flush=True)
print("SCORE INSPECTION COMPLETE", flush=True)

checked.unpersist()
spark.stop()
