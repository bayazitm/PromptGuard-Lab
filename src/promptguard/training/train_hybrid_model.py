from time import perf_counter

import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE
from promptguard.features.tfidf_features import create_vectorizer
from promptguard.training.train_character_model import (
    create_character_vectorizer,
    evaluate_dataset,
    print_results,
)

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def create_hybrid_features():
    return Pipeline([
        ("union", FeatureUnion(
            transformer_list=[
                ("word", create_vectorizer()),
                ("character", create_character_vectorizer()),
            ],
            transformer_weights={
                "word": 1.0,
                "character": 1.0,
            },
        )),
        ("normalizer", Normalizer(norm="l2")),
    ])


def create_hybrid_model():
    return Pipeline([
        ("tfidf", create_hybrid_features()),
        ("classifier", LogisticRegression(
            alpha=1.0,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])


def print_feature_statistics(model):
    feature_pipeline = model.named_steps["tfidf"]
    union = feature_pipeline.named_steps["union"]

    transformers = dict(union.transformer_list)

    word_features = len(
        transformers["word"].vocabulary_
    )

    character_features = len(
        transformers["character"].vocabulary_
    )

    total_features = word_features + character_features

    print("\n" + "=" * 65)
    print("HYBRID FEATURE STATISTICS")
    print("=" * 65)

    print(f"Word features:      {word_features:,}")
    print(f"Character features: {character_features:,}")
    print(f"Total features:     {total_features:,}")

    return total_features


def main():
    train_df, validation_df = create_data_splits()

    model = create_hybrid_model()

    print("=" * 65)
    print("HYBRID TF-IDF + LOGISTIC REGRESSION")
    print("=" * 65)

    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")

    print("\nFeature configuration:")
    print("  Word n-grams: 1-2")
    print("  Character n-grams: 3-5")
    print("  Word weight: 1.0")
    print("  Character weight: 1.0")
    print("  Normalization: L2")

    start_time = perf_counter()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    training_time = perf_counter() - start_time

    total_features = print_feature_statistics(model)

    classifier = model.named_steps["classifier"]

    train_accuracy = model.score(
        train_df["text"],
        train_df["label"],
    )

    validation_accuracy = model.score(
        validation_df["text"],
        validation_df["label"],
    )

    print("\n" + "=" * 65)
    print("TRAINING STATISTICS")
    print("=" * 65)

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Iterations: {classifier.n_iter_[0]}")
    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Validation accuracy: {validation_accuracy:.4f}")

    print(
        f"Accuracy gap: "
        f"{train_accuracy - validation_accuracy:.4f}"
    )

    experiments = []

    overall = evaluate_dataset(
        model,
        validation_df,
    )

    print_results("overall", overall)

    experiments.append({
        "model": "hybrid_tfidf",
        "source": "overall",
        "total_features": total_features,
        **overall,
    })

    for source, group in validation_df.groupby("source"):
        results = evaluate_dataset(model, group)

        print_results(source, results)

        experiments.append({
            "model": "hybrid_tfidf",
            "source": source,
            "total_features": total_features,
            **results,
        })

    summary = pd.DataFrame(experiments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "hybrid_model_results.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 65)
    print("HYBRID MODEL PERFORMANCE SUMMARY")
    print("=" * 65)

    columns = [
        "source",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]

    print()
    print(summary[columns].round(4).to_string(index=False))

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
