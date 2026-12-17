import pandas as pd

from sklearn.metrics import confusion_matrix

from promptguard.datasets.split_dataset import create_data_splits
from promptguard.training.train_logistic_regression import create_model
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR

THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]


def calculate_probabilities(model, dataframe):
    probabilities = model.predict_proba(
        dataframe["text"]
    )

    classes = list(model.classes_)
    injection_index = classes.index("injection")

    return probabilities[:, injection_index]


def evaluate_threshold(y_true, probabilities, threshold):
    predictions = [
        "injection" if probability > threshold else "benign"
        for probability in probabilities
    ]

    metrics = evaluate_model(y_true, predictions)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    false_positive_rate = (
        fp / (fp + tn) if fp + tn > 0 else 0
    )

    false_negative_rate = (
        fn / (fn + tp) if fn + tp > 0 else 0
    )

    return {
        "threshold": threshold,
        **metrics,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "false_positive_rate": false_positive_rate,
        "false_negative_rate": false_negative_rate,
    }


def analyze_thresholds(dataframe):
    results = []

    for threshold in THRESHOLDS:
        metrics = evaluate_threshold(
            dataframe["label"],
            dataframe["injection_probability"],
            threshold,
        )

        results.append(metrics)

    return pd.DataFrame(results)


def print_summary(title, results):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

    columns = [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positives",
        "false_negatives",
    ]

    print()
    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )


def print_best_thresholds(results):
    print("\n" + "=" * 65)
    print("BEST VALIDATION THRESHOLDS")
    print("=" * 65)

    for metric in ["accuracy", "f1_score", "recall"]:
        best = results.sort_values(
            by=[metric, "false_positives", "threshold"],
            ascending=[False, True, False],
        ).iloc[0]

        print(f"\nBest {metric}:")
        print(f"  Threshold: {best['threshold']:.2f}")
        print(f"  Score: {best[metric]:.4f}")
        print(
            f"  False positives: "
            f"{int(best['false_positives'])}"
        )
        print(
            f"  False negatives: "
            f"{int(best['false_negatives'])}"
        )


def main():
    train_df, validation_df = create_data_splits()

    model = create_model()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    validation_df = validation_df.copy()

    validation_df["injection_probability"] = (
        calculate_probabilities(
            model,
            validation_df,
        )
    )

    print("=" * 65)
    print("DECISION THRESHOLD ANALYSIS")
    print("=" * 65)

    print(f"Validation samples: {len(validation_df):,}")

    overall = analyze_thresholds(validation_df)

    print_summary(
        "OVERALL VALIDATION RESULTS",
        overall,
    )

    print_best_thresholds(overall)

    overall["source"] = "overall"

    all_results = [overall]

    for source, group in validation_df.groupby("source"):
        results = analyze_thresholds(group)

        print_summary(
            f"SOURCE: {source.upper()}",
            results,
        )

        results["source"] = source

        all_results.append(results)

    combined = pd.concat(
        all_results,
        ignore_index=True,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "threshold_analysis.csv"

    combined.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
