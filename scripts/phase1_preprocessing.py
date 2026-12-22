from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StringType, FloatType, DoubleType

spark = SparkSession.builder.appName("BasketballCheckpoint").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

base = "/home/sreyas/cs5644/term_project/nba_wnba/"
sources = [
    ("nbastatsv3.parquet", "NBA"),
    ("nbastatsv3_po.parquet", "NBA"),
    ("wnba_nbastatsv3.parquet", "WNBA"),
    ("wnba_nbastatsv3_po.parquet", "WNBA"),
]

df = None
for filename, league in sources:
    part = spark.read.parquet(base + filename)
    part = part.withColumn("league", F.lit(league))
    df = part if df is None else df.unionByName(
        part, allowMissingColumns=True
    )

def missing_report(data, title):
    expressions = [F.count("*").alias("__rows")]
    for field in data.schema.fields:
        c = F.col(field.name)
        missing = c.isNull()
        if isinstance(field.dataType, StringType):
            missing = missing | (F.trim(c) == "")
        elif isinstance(field.dataType, (FloatType, DoubleType)):
            missing = missing | F.isnan(c)
        expressions.append(
            F.count(F.when(missing, 1)).alias(field.name)
        )

    result = data.agg(*expressions).first().asDict()
    rows = result.pop("__rows")
    print("\n" + title, flush=True)
    print("Rows:", rows, flush=True)
    for name, count in result.items():
        print(f"{name}: {count} missing", flush=True)
    return rows

print("\nCOMBINED DATASET SCHEMA", flush=True)
print("Columns including added league:", len(df.columns), flush=True)
df.printSchema()

total = missing_report(df, "FULL DATASET MISSING VALUES")

print("\nFIELD-GOAL FLAG AND ORIGINAL LABELS", flush=True)
df.groupBy("isFieldGoal", "shotResult").count().orderBy(
    F.desc("count")
).show(100, truncate=False)

field_goals = df.filter(F.col("isFieldGoal") == 1)
field_goals = field_goals.withColumn(
    "target", F.lower(F.trim(F.col("shotResult")))
)

print("\nFIELD-GOAL TARGET COUNTS", flush=True)
counts = field_goals.groupBy("target").count().collect()
fg_total = sum(row["count"] for row in counts)
valid_total = sum(
    row["count"] for row in counts
    if row["target"] in ("made", "missed")
)

print("All field-goal rows:", fg_total, flush=True)
print("Non-field-goal rows excluded:", total - fg_total, flush=True)
print("Invalid/missing target rows:", fg_total - valid_total, flush=True)
print("Valid labeled field goals:", valid_total, flush=True)

for row in counts:
    label, count = row["target"], row["count"]
    if label in ("made", "missed") and valid_total:
        print(
            f"{label}: {count} ({100 * count / valid_total:.2f}%)",
            flush=True
        )
    else:
        print(f"Excluded label {label!r}: {count}", flush=True)

shots = field_goals.filter(F.col("target").isin("made", "missed"))

features = [
    "shotDistance", "period", "clock",
    "actionType", "subType", "teamTricode", "league"
]
missing_report(
    shots.select(*features),
    "MISSING FEATURES AMONG VALID LABELED FIELD GOALS"
)

print("\nCHECKPOINT COMPLETE", flush=True)


print("\nLEAGUE DISTRIBUTION", flush=True)
df.groupBy("league").count().show()

print("\nSEASON DISTRIBUTION", flush=True)
df.groupBy("league").agg(
    F.min("YEAR"),
    F.max("YEAR")
).show()

print("\nCLOCK FORMATS", flush=True)
df.select("clock").distinct().show(30, False)

print("\nACTION TYPES", flush=True)
df.groupBy("actionType").count().orderBy(
    F.desc("count")
).show(30, False)

print("\nDUPLICATE EVENT IDENTIFIERS", flush=True)

for identifier in ["actionNumber", "actionId"]:
    duplicate_keys = (
        df.groupBy("league", "gameId", identifier)
        .count()
        .filter(F.col("count") > 1)
    )

    print("Identifier:", identifier)
    print("Repeated keys:", duplicate_keys.count())
    duplicate_keys.show(10, False)

print("\nEXACT DUPLICATES", flush=True)

unique_count = df.dropDuplicates().count()
print("Original rows:", total)
print("Unique rows:", unique_count)
print("Exact duplicates:", total - unique_count)

print("\nSHOT STATISTICS", flush=True)

shots.select(
    "xLegacy", "yLegacy", "shotDistance"
).summary().show(truncate=False)

print("\nSHOT VALUE AND OUTCOME", flush=True)

shots.groupBy(
    "actionType", "shotValue", "shotResult"
).count().orderBy(F.desc("count")).show(30, False)

print("\nSCORE MISSING VALUES", flush=True)

missing_report(
    df.select("scoreHome", "scoreAway"),
    "SCORE MISSING VALUES"
)

print("\nEXAMPLE GAME", flush=True)

example = df.select("league", "gameId").first()

df.filter(
    (F.col("league") == example["league"]) &
    (F.col("gameId") == example["gameId"])
).select(
    "actionNumber",
    "actionId",
    "period",
    "clock",
    "scoreHome",
    "scoreAway",
    "actionType",
    "shotResult"
).orderBy("actionNumber").show(50, False)

print("\nDIAGNOSTICS COMPLETE", flush=True)

spark.stop()
