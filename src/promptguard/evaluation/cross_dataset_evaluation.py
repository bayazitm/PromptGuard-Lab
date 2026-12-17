import pandas as pd
from sklearn.metrics import confusion_matrix

from promptguard.datasets.split_dataset import create_data_splits
from promptguard.training.train_logistic_regression import create_model
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def run_experiment(train_df, validation_df):
    model = create_model()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    predictions = model.predict(
        validation_df["text"]
    )

    metrics = evaluate_model(
        validation_df["label"],
        predictions,
    )

    matrix = confusion_matrix(
        validation_df["label"],
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    vectorizer = model.named_steps["tfidf"]

    features = vectorizer.transform(
        validation_df["text"]
    )

    empty_vectors = (features.getnnz(axis=1) == 0).sum()

    return {
        "training_samples": len(train_df),
        "validation_samples": len(validation_df),
        "vocabulary_size": len(vectorizer.vocabulary_),
        "empty_vectors": empty_vectors,
        **metrics,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def print_experiment(train_source, validation_source, results):
    print("\n" + "=" * 65)
    print(f"Training source:   {train_source}")
    print(f"Validation source: {validation_source}")
    print("=" * 65)

    print(f"Training samples:   {results['training_samples']:,}")
    print(f"Validation samples: {results['validation_samples']:,}")
    print(f"Vocabulary size:    {results['vocabulary_size']:,}")
    print(f"Empty vectors:      {results['empty_vectors']:,}")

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

    sources = sorted(train_df["source"].unique())

    experiments = []

    print("=" * 65)
    print("CROSS-DATASET EVALUATION")
    print("=" * 65)

    for train_source in sources:
        source_train = train_df[
            train_df["source"] == train_source
        ]

        for validation_source in sources:
            source_validation = validation_df[
                validation_df["source"] == validation_source
            ]

            results = run_experiment(
                source_train,
                source_validation,
            )

            print_experiment(
                train_source,
                validation_source,
                results,
            )

            experiments.append({
                "train_source": train_source,
                "validation_source": validation_source,
                **results,
            })

    summary = pd.DataFrame(experiments)

    print("\n" + "=" * 65)
    print("CROSS-DATASET PERFORMANCE SUMMARY")
    print("=" * 65)

    columns = [
        "train_source",
        "validation_source",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]

    print()
    print(summary[columns].round(4).to_string(index=False))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "cross_dataset_results.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
