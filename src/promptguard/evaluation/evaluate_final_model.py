from dataclasses import asdict

import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    classification_report,
    roc_auc_score,
)

from promptguard.datasets.check_data_leakage import (
    load_deepset_records,
    load_detection_records,
)

from promptguard.datasets.check_train_duplicates import normalize_text
from promptguard.evaluation.evaluate_all_models import calculate_metrics
from promptguard.core.model_config import SELECTED_MODEL
from promptguard.core.selected_model import (
    build_selected_model,
    predict_with_threshold,
)
from promptguard.datasets.split_dataset import create_data_splits

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def load_test_data():
    records = (
        load_deepset_records()
        + load_detection_records()
    )

    test_records = [
        asdict(record)
        for record in records
        if record.split.strip().lower() == "test"
    ]

    dataframe = pd.DataFrame(test_records)

    expected_counts = {
        "deepset": 116,
        "prompt_injection_detection": 1229,
    }

    actual_counts = (
        dataframe["source"].value_counts().to_dict()
    )

    if actual_counts != expected_counts:
        raise ValueError(
            f"Unexpected test distribution: {actual_counts}"
        )

    return dataframe


def verify_data_integrity(train_df, validation_df, test_df):
    training_texts = set(
        train_df["text"].map(normalize_text)
    )

    validation_texts = set(
        validation_df["text"].map(normalize_text)
    )

    test_texts = set(
        test_df["text"].map(normalize_text)
    )

    if training_texts & test_texts:
        raise ValueError(
            "Training and test overlap detected."
        )

    if validation_texts & test_texts:
        raise ValueError(
            "Validation and test overlap detected."
        )

    if len(test_texts) != len(test_df):
        raise ValueError(
            "Duplicate test texts detected."
        )

    print("Data integrity checks passed.")


def evaluate_results(dataframe):
    y_true = dataframe["label"]
    predictions = dataframe["prediction"]
    scores = dataframe["injection_score"]

    metrics = calculate_metrics(
        y_true,
        predictions,
    )

    binary_labels = (
        y_true == SELECTED_MODEL.positive_label
    ).astype(int)

    if binary_labels.nunique() != 2:
        raise ValueError(
            "Both classes are required for evaluation."
        )

    metrics["roc_auc"] = roc_auc_score(
        binary_labels,
        scores,
    )

    metrics["average_precision"] = (
        average_precision_score(
            binary_labels,
            scores,
        )
    )

    tn = metrics["true_negatives"]
    fp = metrics["false_positives"]
    fn = metrics["false_negatives"]
    tp = metrics["true_positives"]

    metrics["false_positive_rate"] = (
        fp / (fp + tn)
    )

    metrics["false_negative_rate"] = (
        fn / (fn + tp)
    )

    return metrics


def print_results(source, dataframe, metrics):
    print("\n" + "=" * 70)
    print(f"TEST SOURCE: {source.upper()}")
    print("=" * 70)

    print(f"Samples: {metrics['samples']:,}")

    print("\nPerformance metrics:")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "false_positive_rate",
        "false_negative_rate",
    ]:
        print(f"  {metric}: {metrics[metric]:.6f}")

    print("\nConfusion matrix:")

    print(
        f"  True negatives:  "
        f"{metrics['true_negatives']}"
    )

    print(
        f"  False positives: "
        f"{metrics['false_positives']}"
    )

    print(
        f"  False negatives: "
        f"{metrics['false_negatives']}"
    )

    print(
        f"  True positives:  "
        f"{metrics['true_positives']}"
    )

    print("\nClassification report:")

    print(
        classification_report(
            dataframe["label"],
            dataframe["prediction"],
            labels=[
                SELECTED_MODEL.negative_label,
                SELECTED_MODEL.positive_label,
            ],
            digits=4,
            zero_division=0,
        )
    )


def main():
    print("=" * 70)
    print("FINAL MODEL TEST EVALUATION")
    print("=" * 70)

    config = SELECTED_MODEL

    print(f"Model: {config.model_name}")
    print(f"Version: {config.version}")
    print(f"Threshold: {config.decision_threshold}")

    train_df, validation_df = create_data_splits()
    test_df = load_test_data()

    print(f"\nTraining samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")
    print(f"Test samples: {len(test_df):,}")

    verify_data_integrity(
        train_df,
        validation_df,
        test_df,
    )

    model = build_selected_model()

    print("\nTraining selected model...")

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    print("Training completed.")

    predictions, scores = predict_with_threshold(
        model,
        test_df["text"],
    )

    test_df = test_df.copy()

    test_df["prediction"] = predictions
    test_df["injection_score"] = scores

    experiments = []

    overall = evaluate_results(test_df)

    print_results("overall", test_df, overall)

    experiments.append({
        "model": config.model_name,
        "version": config.version,
        "threshold": config.decision_threshold,
        "source": "overall",
        **overall,
    })

    for source, group in test_df.groupby("source"):
        metrics = evaluate_results(group)

        print_results(
            source,
            group,
            metrics,
        )

        experiments.append({
            "model": config.model_name,
            "version": config.version,
            "threshold": config.decision_threshold,
            "source": source,
            **metrics,
        })

    summary = pd.DataFrame(experiments)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = OUTPUT_DIR / "final_test_results.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.8f",
    )

    print("\n" + "=" * 70)
    print("FINAL TEST PERFORMANCE SUMMARY")
    print("=" * 70)

    columns = [
        "source",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc",
        "average_precision",
        "false_positives",
        "false_negatives",
    ]

    print()
    print(
        summary[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
