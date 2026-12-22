from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorSlicer
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vectors
import numpy as np
import csv
import json
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("FeatureSelection")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Load existing covariance matrix

def load_covariance(name):

    with open(
        "results/" + name + "_covariance.csv"
    ) as f:

        reader = csv.reader(f)

        names = next(reader)[1:]

        matrix = np.array([
            [float(x) for x in row[1:]]
            for row in reader
        ])

    return names, matrix

# B. Calculate correlation and VIF

def diagnostics(covariance):

    stds = np.sqrt(np.diag(covariance))

    correlation = covariance / np.outer(stds, stds)

    eigenvalues = np.linalg.eigvalsh(covariance)

    rank = int(np.sum(
        eigenvalues > eigenvalues[-1] * 1e-12
    ))

    if rank < len(eigenvalues):

        condition = "Infinity"

    else:

        condition = float(np.sqrt(
            eigenvalues[-1] / eigenvalues[0]
        ))

    vif = []

    for i in range(len(correlation)):

        others = [
            j for j in range(len(correlation))
            if j != i
        ]

        submatrix = correlation[np.ix_(others, others)]

        values = correlation[i, others]

        r2 = float(
            values @ np.linalg.pinv(submatrix) @ values
        )

        if r2 >= 1.0 - 1e-10:

            vif.append(float("inf"))

        else:

            vif.append(
                1.0 / (1.0 - max(0.0, r2))
            )

    return rank, condition, vif, correlation

# C. Save matrix

def save_matrix(matrix, names, filename):

    with open(filename, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["feature"] + names)

        for i, name in enumerate(names):

            writer.writerow(
                [name] + matrix[i].tolist()
            )

# D. Select independent features

def select_features(name):

    names, covariance = load_covariance(name)

    removed = {}

    # Remove one observed category per categorical variable

    if name == "classification":

        prefixes = [
            "league_encoded_",
            "teamTricode_encoded_",
            "subType_encoded_"
        ]

    else:

        prefixes = [
            "league_encoded_",
            "actionType_encoded_"
        ]

    for prefix in prefixes:

        candidates = [
            feature for feature in names
            if feature.startswith(prefix)
        ]

        if candidates:

            reference = candidates[0]

            removed[reference] = "Reference category"

    # Remove redundant regression feature

    if name == "regression":

        removed["totalScore"] = (
            "High correlation with period"
        )

    # Remove constant features if present

    for i, feature in enumerate(names):

        if covariance[i, i] <= 1e-12:

            removed[feature] = "Constant feature"

    keep = [
        i for i, feature in enumerate(names)
        if feature not in removed
    ]

    # E. Iteratively check remaining VIF

    while True:

        selected_covariance = covariance[
            np.ix_(keep, keep)
        ]

        rank, condition, vif, correlation = diagnostics(
            selected_covariance
        )

        worst = int(np.argmax(vif))

        if vif[worst] <= 5 and rank == len(keep):

            break

        if len(keep) <= 1:

            raise ValueError(
                "Unable to select independent features"
            )

        feature = names[keep[worst]]

        removed[feature] = "High VIF or rank deficiency"

        keep.pop(worst)

    selected_names = [
        names[i] for i in keep
    ]

    print("\nDATASET:", name, flush=True)

    print("Original features:", len(names), flush=True)

    print("Selected features:", len(keep), flush=True)

    print("Removed features:", removed, flush=True)

    # F. Apply feature selection

    raw_slicer = VectorSlicer(
        inputCol="features",
        outputCol="selectedFeatures",
        indices=keep
    )

    scaled_slicer = VectorSlicer(
        inputCol="scaledFeatures",
        outputCol="selectedScaledFeatures",
        indices=keep
    )

    for split in ["train", "test"]:

        df = spark.read.parquet(
            "processed/" + name + "_" + split
        )

        df = raw_slicer.transform(df)

        df = scaled_slicer.transform(df)

        df.write.mode("overwrite").parquet(
            "processed/" + name + "_" + split + "_selected"
        )

        print("Saved", name, split, flush=True)

    # G. Verify actual selected training matrix

    train = spark.read.parquet(
        "processed/" + name + "_train_selected"
    )

    matrix = RowMatrix(
        train.select("selectedScaledFeatures").rdd.map(
            lambda row: Vectors.fromML(row[0])
        )
    )

    verified_covariance = (
        matrix.computeCovariance().toArray()
    )

    rank, condition, vif, correlation = diagnostics(
        verified_covariance
    )

    vif_values = {
        feature: (
            float(value)
            if np.isfinite(value)
            else "Infinity"
        )
        for feature, value in zip(selected_names, vif)
    }

    print("Final rank:", rank, flush=True)

    print("Final condition number:", condition, flush=True)

    print("Maximum VIF:", max(vif), flush=True)

    if rank != len(keep) or max(vif) > 5.0001:

        raise ValueError(
            "Selected feature matrix failed verification"
        )

    # H. Save final diagnostic matrices

    save_matrix(
        verified_covariance,
        selected_names,
        "results/" + name + "_selected_covariance.csv"
    )

    save_matrix(
        correlation,
        selected_names,
        "results/" + name + "_selected_correlation.csv"
    )

    with open(
        "results/" + name + "_selected_vif.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["feature", "VIF"])

        for feature, value in vif_values.items():

            writer.writerow([feature, value])

    # I. Record results

    results[name] = {
        "original_dimensions": len(names),
        "selected_dimensions": len(keep),
        "selected_indices": keep,
        "selected_features": selected_names,
        "removed_features": removed,
        "numerical_rank": rank,
        "condition_number": condition,
        "maximum_vif": float(max(vif)),
        "vif": vif_values
    }

# J. Run feature selection

select_features("regression")

select_features("classification")

# K. Save results

results["runtime_seconds"] = time.time() - start

with open(
    "results/feature_selection_results.json", "w"
) as f:

    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4), flush=True)

print("\nFEATURE SELECTION COMPLETE", flush=True)

spark.stop()
