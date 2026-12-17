from time import perf_counter

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def create_character_vectorizer():
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        lowercase=True,
        min_df=2,
        max_df=0.95,
        max_features=50000,
        sublinear_tf=True,
        norm="l2",
    )


def create_character_model():
    return Pipeline([
        ("tfidf", create_character_vectorizer()),
        ("classifier", LogisticRegression(
            alpha=1.0,
            max_iter=2000,
            random_state=RANDOM_STATE,
        )),
    ])


def evaluate_dataset(model, dataframe):
    predictions = model.predict(
        dataframe["text"]
    )

    metrics = evaluate_model(
        dataframe["label"],
        predictions,
    )

    matrix = confusion_matrix(
        dataframe["label"],
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    vectorizer = model.named_steps["tfidf"]

    features = vectorizer.transform(
        dataframe["text"]
    )

    active_features = features.getnnz(axis=1)

    return {
        "samples": len(dataframe),
        **metrics,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "empty_vectors": int(
            (active_features == 0).sum()
        ),
        "mean_active_features": active_features.mean(),
    }


def print_results(source, results):
    print("\n" + "=" * 65)
    print(f"VALIDATION SOURCE: {source.upper()}")
    print("=" * 65)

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

    print("\nFeature statistics:")

    print(
        f"  Empty vectors: "
        f"{results['empty_vectors']}"
    )

    print(
        f"  Mean active features: "
        f"{results['mean_active_features']:.2f}"
    )


def main():
    train_df, validation_df = create_data_splits()

    model = create_character_model()

    print("=" * 65)
    print("CHARACTER-LEVEL TF-IDF + LOGISTIC REGRESSION")
    print("=" * 65)

    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")
    print("Character n-gram range: 3-5")
    print("Maximum features: 50,000")

    start_time = perf_counter()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    training_time = perf_counter() - start_time

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    train_accuracy = model.score(
        train_df["text"],
        train_df["label"],
    )

    validation_accuracy = model.score(
        validation_df["text"],
        validation_df["label"],
    )

    print("\nTraining completed.")

    print(f"Training time: {training_time:.2f} seconds")

    print(
        f"Vocabulary size: "
        f"{len(vectorizer.vocabulary_):,}"
    )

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
        "source": "overall",
        **overall,
    })

    for source, group in validation_df.groupby("source"):
        results = evaluate_dataset(model, group)

        print_results(source, results)

        experiments.append({
            "source": source,
            **results,
        })

    summary = pd.DataFrame(experiments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "character_model_results.csv"

    summary.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 65)
    print("PERFORMANCE SUMMARY")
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
