import csv

from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
from pyspark.ml.evaluation import BinaryClassificationEvaluator

# A. Calculate classification metrics

def evaluate(predictions):

    counts = {
        (int(r["label"]), int(r["prediction"])): r["count"]
        for r in predictions.groupBy(
            "label", "prediction"
        ).count().collect()
    }

    tn = counts.get((0, 0), 0)
    fp = counts.get((0, 1), 0)
    fn = counts.get((1, 0), 0)
    tp = counts.get((1, 1), 0)

    def divide(a, b):
        return a / b if b else 0.0

    accuracy = divide(tp + tn, tp + tn + fp + fn)
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    f1 = divide(
        2 * precision * recall,
        precision + recall
    )

    auc = BinaryClassificationEvaluator(
        labelCol="label",
        rawPredictionCol="probability",
        metricName="areaUnderROC"
    ).evaluate(predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "auc": float(auc),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        }
    }

# B. Export ROC curve

def save_roc(predictions, filename):

    scores = predictions.select(
        "label",
        vector_to_array("probability")[1].alias("score")
    )

    bins = scores.withColumn(
        "bin",
        F.floor(F.col("score") * 1000).cast("int")
    )

    rows = bins.groupBy("bin").agg(
        F.sum(
            F.when(F.col("label") == 1, 1).otherwise(0)
        ).alias("positives"),
        F.sum(
            F.when(F.col("label") == 0, 1).otherwise(0)
        ).alias("negatives")
    ).orderBy(F.desc("bin")).collect()

    positives = sum(r["positives"] for r in rows)
    negatives = sum(r["negatives"] for r in rows)

    tp = 0
    fp = 0

    with open(filename, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow(["threshold", "fpr", "tpr"])
        writer.writerow([1.001, 0, 0])

        for row in rows:

            tp += row["positives"]
            fp += row["negatives"]

            writer.writerow([
                row["bin"] / 1000,
                fp / negatives if negatives else 0,
                tp / positives if positives else 0
            ])
