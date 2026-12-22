from pyspark.sql import SparkSession
from pyspark.ml.feature import PCA
from pyspark.ml.stat import Correlation
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vectors
from pyspark import StorageLevel
import numpy as np
import json
import csv
import time

start = time.time()

spark = (
    SparkSession.builder
    .appName("DimensionalityAnalysis")
    .config("spark.sql.shuffle.partitions", "64")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

results = {}

# A. Extract feature names

def get_feature_names(df, column):

    metadata = df.schema[column].metadata
    attributes = metadata.get("ml_attr", {}).get("attrs", {})

    ordered = []

    for group in attributes.values():
        for attribute in group:
            ordered.append(
                (attribute["idx"], attribute["name"])
            )

    ordered.sort()

    dimension = len(df.select(column).first()[0])

    names = {
        index: name for index, name in ordered
    }

    return [
        names.get(i, "feature_" + str(i))
        for i in range(dimension)
    ]

# B. Save matrices as CSV

def save_matrix(matrix, names, filename):

    with open(filename, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["feature"] + names)

        for i, name in enumerate(names):

            writer.writerow(
                [name] + matrix[i].tolist()
            )

# C. Calculate VIF

def calculate_vif(correlation, names):

    vif_results = {}

    for i, name in enumerate(names):

        if not np.isfinite(correlation[i, i]):

            vif_results[name] = None
            continue

        others = [
            j for j in range(len(names))
            if j != i
        ]

        submatrix = correlation[
            np.ix_(others, others)
        ]

        correlations = correlation[i, others]

        coefficients = (
            np.linalg.pinv(submatrix) @ correlations
        )

        r_squared = float(
            correlations @ coefficients
        )

        if r_squared >= 1.0 - 1e-10:

            vif_results[name] = "Infinity"

        else:

            vif_results[name] = float(
                1.0 / (1.0 - max(0.0, r_squared))
            )

    return vif_results

# D. Analyze a dataset

def analyze_dataset(name):

    print(
        "\nANALYZING " + name.upper(),
        flush=True
    )

    df = spark.read.parquet(
        "processed/" + name + "_train"
    )

    names = get_feature_names(df, "features")

    features = df.select(
        "scaledFeatures"
    ).persist(StorageLevel.MEMORY_AND_DISK)

    rows = features.count()

    dimension = len(names)

    print("Training rows:", rows, flush=True)
    print("Feature dimensions:", dimension, flush=True)

    # E. Calculate covariance matrix

    matrix = RowMatrix(
        features.rdd.map(
            lambda row: Vectors.fromML(
                row["scaledFeatures"]
            )
        )
    )

    covariance = matrix.computeCovariance().toArray()

    save_matrix(
        covariance,
        names,
        "results/" + name + "_covariance.csv"
    )

    # F. Identify constant features

    variances = np.diag(covariance)

    active = np.where(
        variances > 1e-12
    )[0]

    constant = np.where(
        variances <= 1e-12
    )[0]

    active_names = [
        names[i] for i in active
    ]

    constant_names = [
        names[i] for i in constant
    ]

    print(
        "Constant features:",
        constant_names,
        flush=True
    )

    # G. Calculate Pearson correlation

    active_covariance = covariance[
        np.ix_(active, active)
    ]

    stds = np.sqrt(
        np.diag(active_covariance)
    )

    correlation = active_covariance / np.outer(
        stds, stds
    )

    correlation = np.clip(
        correlation, -1.0, 1.0
    )

    save_matrix(
        correlation,
        active_names,
        "results/" + name + "_correlation.csv"
    )

    # H. Identify strongly correlated features

    high_correlations = []

    for i in range(len(active_names)):

        for j in range(i + 1, len(active_names)):

            value = float(correlation[i, j])

            if abs(value) >= 0.8:

                high_correlations.append({
                    "feature_1": active_names[i],
                    "feature_2": active_names[j],
                    "correlation": value
                })

    high_correlations.sort(
        key=lambda x: abs(x["correlation"]),
        reverse=True
    )

    print("\nHIGH CORRELATIONS", flush=True)

    for pair in high_correlations:
        print(pair, flush=True)

    # I. Calculate VIF

    vif = calculate_vif(
        correlation,
        active_names
    )

    print("\nVIF VALUES", flush=True)

    for feature, value in vif.items():
        print(feature, value, flush=True)

    high_vif = {
        feature: value
        for feature, value in vif.items()
        if value == "Infinity" or (
            isinstance(value, float) and value > 10
        )
    }

    # J. Calculate condition number

    eigenvalues = np.linalg.eigvalsh(
        active_covariance
    )

    largest = float(eigenvalues[-1])
    smallest = float(eigenvalues[0])

    if smallest <= largest * 1e-12:

        condition_number = "Infinity"

    else:

        condition_number = float(
            np.sqrt(largest / smallest)
        )

    rank = int(
        np.sum(eigenvalues > largest * 1e-12)
    )

    print(
        "\nCondition number:",
        condition_number,
        flush=True
    )

    print("Numerical rank:", rank, flush=True)

    # K. Fit PCA

    pca = PCA(
        k=dimension,
        inputCol="scaledFeatures",
        outputCol="pcaFeatures"
    )

    pca_model = pca.fit(features)

    explained = (
        pca_model.explainedVariance
        .toArray()
    )

    cumulative = np.cumsum(explained)

    components_90 = min(
        dimension,
        int(np.searchsorted(cumulative, 0.90) + 1)
    )

    components_95 = min(
        dimension,
        int(np.searchsorted(cumulative, 0.95) + 1)
    )

    components_99 = min(
        dimension,
        int(np.searchsorted(cumulative, 0.99) + 1)
    )

    print("\nPCA RESULTS", flush=True)

    print("90% variance:", components_90, flush=True)
    print("95% variance:", components_95, flush=True)
    print("99% variance:", components_99, flush=True)

    # L. Save PCA results

    with open(
        "results/" + name + "_pca.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "component",
            "explained_variance",
            "cumulative_variance"
        ])

        for i in range(dimension):

            writer.writerow([
                i + 1,
                float(explained[i]),
                float(cumulative[i])
            ])

    # M. Save PCA loadings

    loadings = pca_model.pc.toArray()

    with open(
        "results/" + name + "_pca_loadings.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(
            ["feature"] + [
                "PC" + str(i + 1)
                for i in range(dimension)
            ]
        )

        for i, feature in enumerate(names):

            writer.writerow(
                [feature] + loadings[i].tolist()
            )

    # N. Save VIF results

    with open(
        "results/" + name + "_vif.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow(["feature", "VIF"])

        for feature, value in vif.items():

            writer.writerow([feature, value])

    # O. Record summary

    results[name] = {
        "training_rows": rows,
        "feature_dimensions": dimension,
        "constant_features": constant_names,
        "active_features": len(active_names),
        "numerical_rank": rank,
        "condition_number": condition_number,
        "high_correlations": high_correlations,
        "vif": vif,
        "high_vif": high_vif,
        "pca_components_90": components_90,
        "pca_components_95": components_95,
        "pca_components_99": components_99,
        "explained_variance": explained.tolist(),
        "cumulative_variance": cumulative.tolist()
    }

    features.unpersist()

# P. Analyze classification

analyze_dataset("classification")

# Q. Analyze regression

analyze_dataset("regression")

# R. Save summary

results["runtime_seconds"] = time.time() - start

with open(
    "results/dimensionality_results.json",
    "w"
) as f:

    json.dump(results, f, indent=4)

print(
    json.dumps(results, indent=4),
    flush=True
)

print(
    "\nDIMENSIONALITY ANALYSIS COMPLETE",
    flush=True
)

spark.stop()
