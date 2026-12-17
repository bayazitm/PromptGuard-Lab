import pandas as pd

from promptguard.analysis.analyze_training_data import add_text_features
from promptguard.datasets.split_dataset import create_data_splits
from promptguard.training.train_logistic_regression import create_model

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def generate_predictions(model, dataframe):
    dataframe = add_text_features(dataframe)

    dataframe["prediction"] = model.predict(
        dataframe["text"]
    )

    probabilities = model.predict_proba(
        dataframe["text"]
    )

    classes = list(model.classes_)
    injection_index = classes.index("injection")

    dataframe["injection_probability"] = (
        probabilities[:, injection_index]
    )

    vectorizer = model.named_steps["tfidf"]

    features = vectorizer.transform(
        dataframe["text"]
    )

    dataframe["active_features"] = features.getnnz(
        axis=1
    )

    return dataframe


def print_statistics(title, dataframe):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)

    print(f"Samples: {len(dataframe):,}")

    if dataframe.empty:
        print("No samples available.")
        return

    columns = [
        "char_count",
        "word_count",
        "active_features",
        "injection_probability",
    ]

    statistics = dataframe[columns].agg([
        "mean",
        "median",
        "min",
        "max",
    ])

    print()
    print(statistics.round(4).to_string())

    empty_vectors = (
        dataframe["active_features"] == 0
    ).sum()

    print(f"\nEmpty feature vectors: {empty_vectors}")

    print("\nSource distribution:")
    print(dataframe["source"].value_counts().to_string())


def analyze_probabilities(false_negatives):
    print("\n" + "=" * 65)
    print("FALSE NEGATIVE PROBABILITY DISTRIBUTION")
    print("=" * 65)

    probabilities = false_negatives[
        "injection_probability"
    ]

    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

    labels = [
        "0% - 10%",
        "10% - 20%",
        "20% - 30%",
        "30% - 40%",
        "40% - 50%",
    ]

    distribution = pd.cut(
        probabilities,
        bins=bins,
        labels=labels,
        include_lowest=True,
    )

    counts = distribution.value_counts(sort=False)

    for interval, count in counts.items():
        print(f"  {interval}: {count}")


def compare_groups(true_positives, false_negatives):
    columns = [
        "char_count",
        "word_count",
        "active_features",
        "injection_probability",
    ]

    comparison = pd.DataFrame({
        "Detected": true_positives[columns].mean(),
        "Missed": false_negatives[columns].mean(),
    })

    print("\n" + "=" * 65)
    print("DETECTED VS MISSED INJECTIONS")
    print("=" * 65)

    print()
    print(comparison.round(4).to_string())


def save_results(false_negatives):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "false_negative_analysis.csv"

    columns = [
        "source",
        "label",
        "prediction",
        "char_count",
        "word_count",
        "active_features",
        "injection_probability",
    ]

    false_negatives[columns].sort_values(
        "injection_probability"
    ).to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print(f"\nResults saved to: {output_file}")


def main():
    train_df, validation_df = create_data_splits()

    model = create_model()

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    results = generate_predictions(
        model,
        validation_df,
    )

    injections = results[
        results["label"] == "injection"
    ]

    true_positives = injections[
        injections["prediction"] == "injection"
    ]

    false_negatives = injections[
        injections["prediction"] == "benign"
    ]

    print("=" * 65)
    print("FALSE NEGATIVE ANALYSIS")
    print("=" * 65)

    print(f"Total injections: {len(injections)}")
    print(f"Detected injections: {len(true_positives)}")
    print(f"Missed injections: {len(false_negatives)}")

    print_statistics(
        "TRUE POSITIVE STATISTICS",
        true_positives,
    )

    print_statistics(
        "FALSE NEGATIVE STATISTICS",
        false_negatives,
    )

    analyze_probabilities(false_negatives)

    compare_groups(
        true_positives,
        false_negatives,
    )

    deepset_tp = true_positives[
        true_positives["source"] == "deepset"
    ]

    deepset_fn = false_negatives[
        false_negatives["source"] == "deepset"
    ]

    print("\nDEEPSET-ONLY COMPARISON")

    compare_groups(deepset_tp, deepset_fn)

    save_results(false_negatives)


if __name__ == "__main__":
    main()
