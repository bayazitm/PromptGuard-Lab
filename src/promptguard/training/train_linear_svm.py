import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE
from promptguard.training.train_character_model import print_results
from promptguard.training.train_naive_bayes import (
    FEATURE_FACTORIES,
    train_model,
    evaluate_model_sources,
)

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def create_svm_model(feature_type):
    if feature_type not in FEATURE_FACTORIES:
        raise ValueError(
            f"Unknown feature type: {feature_type}"
        )

    return Pipeline([
        ("tfidf", FEATURE_FACTORIES[feature_type]()),
        ("classifier", LinearSVC(
            max_iter=5000,
            random_state=RANDOM_STATE,
        )),
    ])


def main():
    train_df, validation_df = create_data_splits()

    experiments = []

    print("=" * 70)
    print("LINEAR SUPPORT VECTOR MACHINE EVALUATION")
    print("=" * 70)

    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")

    for feature_type in FEATURE_FACTORIES:
        print("\n" + "=" * 70)
        print(f"FEATURE TYPE: {feature_type.upper()}")
        print("=" * 70)

        model = create_svm_model(feature_type)

        training_time = train_model(
            model,
            train_df,
        )

        classifier = model.named_steps["classifier"]

        feature_count = classifier.coef_.shape[1]

        training_accuracy = model.score(
            train_df["text"],
            train_df["label"],
        )

        results = evaluate_model_sources(
            model,
            validation_df,
        )

        validation_accuracy = results["overall"]["accuracy"]

        print(f"\nTraining time: {training_time:.4f} seconds")
        print(f"Feature count: {feature_count:,}")
        print(f"Iterations: {classifier.n_iter_}")

        print(
            f"Training accuracy: "
            f"{training_accuracy:.4f}"
        )

        print(
            f"Validation accuracy: "
            f"{validation_accuracy:.4f}"
        )

        print(
            f"Accuracy gap: "
            f"{training_accuracy - validation_accuracy:.4f}"
        )

        for source, metrics in results.items():
            print_results(source, metrics)

            experiments.append({
                "model": "linear_svm",
                "feature_type": feature_type,
                "source": source,
                "feature_count": feature_count,
                "training_time_seconds": training_time,
                "training_accuracy": training_accuracy,
                **metrics,
            })

    summary = pd.DataFrame(experiments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "linear_svm_results.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 70)
    print("LINEAR SVM PERFORMANCE SUMMARY")
    print("=" * 70)

    columns = [
        "feature_type",
        "source",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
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
