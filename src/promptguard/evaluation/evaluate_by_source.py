import pandas as pd

from sklearn.metrics import confusion_matrix

from promptguard.datasets.split_dataset import create_data_splits
from promptguard.training.train_logistic_regression import create_model
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS


def evaluate_source(dataframe):
    y_true = dataframe["label"]
    predictions = dataframe["prediction"]

    metrics = evaluate_model(y_true, predictions)

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "samples": len(dataframe),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def print_source_results(source, results):
    print("\n" + "=" * 60)
    print(f"SOURCE: {source.upper()}")
    print("=" * 60)

    print(f"Samples: {results['samples']:,}")

    print("\nPerformance metrics:")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]:
        print(f"  {metric}: {results[metric]:.4f}")

    print("\nPrediction breakdown:")

    for metric in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]:
        print(f"  {metric}: {results[metric]}")


def main():
    train_df, validation_df = create_data_splits()

    model = create_model()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    validation_df = validation_df.copy()

    validation_df["prediction"] = model.predict(
        validation_df["text"]
    )

    print("=" * 60)
    print("SOURCE-BASED VALIDATION ANALYSIS")
    print("=" * 60)

    results = {}

    for source, group in validation_df.groupby("source"):
        source_results = evaluate_source(group)

        results[source] = source_results

        print_source_results(source, source_results)

    summary = pd.DataFrame.from_dict(
        results,
        orient="index",
    )

    print("\n" + "=" * 60)
    print("SOURCE PERFORMANCE COMPARISON")
    print("=" * 60)

    columns = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]

    print()
    print(summary[columns].round(4).to_string())

    errors = validation_df[
        validation_df["label"]
        != validation_df["prediction"]
    ]

    print("\n" + "=" * 60)
    print("ERROR DISTRIBUTION")
    print("=" * 60)

    print(f"Total errors: {len(errors)}")

    if not errors.empty:
        counts = errors["source"].value_counts()

        for source, count in counts.items():
            percentage = count / len(errors) * 100

            print(
                f"  {source}: "
                f"{count} ({percentage:.2f}%)"
            )


if __name__ == "__main__":
    main()
