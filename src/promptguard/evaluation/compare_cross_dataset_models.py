from time import perf_counter

import pandas as pd

from promptguard.datasets.split_dataset import create_data_splits
from promptguard.training.train_logistic_regression import create_model
from promptguard.training.train_character_model import (
    create_character_model,
    evaluate_dataset,
)

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


MODEL_FACTORIES = {
    "word_tfidf": create_model,
    "character_tfidf": create_character_model,
}


def train_model(factory, dataframe):
    model = factory()

    start_time = perf_counter()

    model.fit(
        dataframe["text"],
        dataframe["label"],
    )

    training_time = perf_counter() - start_time

    return model, training_time


def print_experiment(
    model_name,
    train_source,
    validation_source,
    results,
):
    print("\n" + "=" * 70)
    print(f"Model: {model_name}")
    print(f"Training source: {train_source}")
    print(f"Validation source: {validation_source}")
    print("=" * 70)

    print(f"Samples: {results['samples']:,}")

    print(f"Accuracy:  {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall:    {results['recall']:.4f}")
    print(f"F1-score:  {results['f1_score']:.4f}")

    print(
        f"False positives: "
        f"{results['false_positives']}"
    )

    print(
        f"False negatives: "
        f"{results['false_negatives']}"
    )

    print(
        f"Empty vectors: "
        f"{results['empty_vectors']}"
    )

    print(
        f"Mean active features: "
        f"{results['mean_active_features']:.2f}"
    )


def print_comparison(results):
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "empty_vectors",
    ]

    for metric in metrics:
        print("\n" + "=" * 70)
        print(f"MODEL COMPARISON: {metric.upper()}")
        print("=" * 70)

        comparison = results.pivot(
            index=[
                "train_source",
                "validation_source",
            ],
            columns="model",
            values=metric,
        )

        if metric == "empty_vectors":
            comparison["difference"] = (
                comparison["word_tfidf"]
                - comparison["character_tfidf"]
            )
        else:
            comparison["difference"] = (
                comparison["character_tfidf"]
                - comparison["word_tfidf"]
            )

        print()
        print(comparison.round(4).to_string())


def main():
    train_df, validation_df = create_data_splits()

    sources = sorted(train_df["source"].unique())

    experiments = []

    print("=" * 70)
    print("CROSS-DATASET MODEL COMPARISON")
    print("=" * 70)

    for train_source in sources:
        train_subset = train_df[
            train_df["source"] == train_source
        ]

        for model_name, factory in MODEL_FACTORIES.items():
            model, training_time = train_model(
                factory,
                train_subset,
            )

            vectorizer = model.named_steps["tfidf"]

            vocabulary_size = len(
                vectorizer.vocabulary_
            )

            for validation_source in sources:
                validation_subset = validation_df[
                    validation_df["source"]
                    == validation_source
                ]

                results = evaluate_dataset(
                    model,
                    validation_subset,
                )

                print_experiment(
                    model_name,
                    train_source,
                    validation_source,
                    results,
                )

                experiments.append({
                    "model": model_name,
                    "train_source": train_source,
                    "validation_source": validation_source,
                    "training_samples": len(train_subset),
                    "vocabulary_size": vocabulary_size,
                    "training_time_seconds": training_time,
                    **results,
                })

    summary = pd.DataFrame(experiments)

    print_comparison(summary)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        OUTPUT_DIR
        / "cross_dataset_model_comparison.csv"
    )

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
