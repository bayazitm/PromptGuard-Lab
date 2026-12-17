import pandas as pd

from promptguard.datasets.split_dataset import create_data_splits
from promptguard.features.tfidf_features import create_vectorizer

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR


def calculate_coverage(vectorizer, dataframe):
    tokenizer = vectorizer.build_tokenizer()
    preprocessor = vectorizer.build_preprocessor()

    vocabulary = set(vectorizer.get_feature_names_out())

    unigram_vocabulary = {
        feature
        for feature in vocabulary
        if " " not in feature
    }

    matrix = vectorizer.transform(dataframe["text"])
    active_features = matrix.getnnz(axis=1)

    results = []

    for position, row in enumerate(
        dataframe.itertuples(index=False)
    ):
        text = preprocessor(row.text)
        tokens = tokenizer(text)

        total_tokens = len(tokens)

        known_tokens = sum(
            token in unigram_vocabulary
            for token in tokens
        )

        unknown_tokens = total_tokens - known_tokens

        coverage = (
            known_tokens / total_tokens
            if total_tokens > 0
            else float("nan")
        )

        results.append({
            "source": row.source,
            "label": row.label,
            "total_tokens": total_tokens,
            "known_tokens": known_tokens,
            "unknown_tokens": unknown_tokens,
            "coverage": coverage,
            "active_features": active_features[position],
            "empty_vector": active_features[position] == 0,
        })

    return pd.DataFrame(results)


def summarize_coverage(dataframe):
    total_tokens = dataframe["total_tokens"].sum()
    known_tokens = dataframe["known_tokens"].sum()

    token_coverage = (
        known_tokens / total_tokens
        if total_tokens > 0
        else float("nan")
    )

    return {
        "samples": len(dataframe),
        "mean_coverage": dataframe["coverage"].mean(),
        "median_coverage": dataframe["coverage"].median(),
        "token_coverage": token_coverage,
        "mean_active_features": (
            dataframe["active_features"].mean()
        ),
        "empty_vectors": int(
            dataframe["empty_vector"].sum()
        ),
        "zero_token_documents": int(
            (dataframe["total_tokens"] == 0).sum()
        ),
        "low_coverage_documents": int(
            (dataframe["coverage"] < 0.50).sum()
        ),
    }


def print_summary(title, summary):
    print("\n" + "-" * 65)
    print(title)
    print("-" * 65)

    print(f"Samples: {summary['samples']:,}")

    print(
        f"Mean coverage: "
        f"{summary['mean_coverage']:.2%}"
    )

    print(
        f"Median coverage: "
        f"{summary['median_coverage']:.2%}"
    )

    print(
        f"Token coverage: "
        f"{summary['token_coverage']:.2%}"
    )

    print(
        f"Mean active features: "
        f"{summary['mean_active_features']:.2f}"
    )

    print(f"Empty vectors: {summary['empty_vectors']}")

    print(
        f"Zero-token documents: "
        f"{summary['zero_token_documents']}"
    )

    print(
        f"Documents below 50% coverage: "
        f"{summary['low_coverage_documents']}"
    )


def main():
    train_df, validation_df = create_data_splits()

    training_sets = {
        "combined": train_df,
        "deepset": train_df[
            train_df["source"] == "deepset"
        ],
        "prompt_injection_detection": train_df[
            train_df["source"]
            == "prompt_injection_detection"
        ],
    }

    experiments = []

    for train_source, training_data in training_sets.items():
        vectorizer = create_vectorizer()

        vectorizer.fit(training_data["text"])

        print("\n" + "=" * 65)
        print(f"TRAINING SOURCE: {train_source.upper()}")
        print("=" * 65)

        print(
            f"Training samples: {len(training_data):,}"
        )

        print(
            f"Vocabulary size: "
            f"{len(vectorizer.vocabulary_):,}"
        )

        coverage_df = calculate_coverage(
            vectorizer,
            validation_df,
        )

        for source, group in coverage_df.groupby("source"):
            summary = summarize_coverage(group)

            print_summary(
                f"Validation source: {source}",
                summary,
            )

            experiments.append({
                "train_source": train_source,
                "validation_source": source,
                "label": "all",
                **summary,
            })

            for label, subset in group.groupby("label"):
                label_summary = summarize_coverage(subset)

                experiments.append({
                    "train_source": train_source,
                    "validation_source": source,
                    "label": label,
                    **label_summary,
                })

                print(
                    f"  {label}: "
                    f"{label_summary['mean_coverage']:.2%} "
                    f"| Empty vectors: "
                    f"{label_summary['empty_vectors']}"
                )

    results = pd.DataFrame(experiments)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "vocabulary_coverage.csv"

    results.to_csv(
        output_file,
        index=False,
        float_format="%.6f",
    )

    print("\n" + "=" * 65)
    print("VOCABULARY COVERAGE SUMMARY")
    print("=" * 65)

    columns = [
        "train_source",
        "validation_source",
        "mean_coverage",
        "empty_vectors",
    ]

    overall = results[results["label"] == "all"]

    print()
    print(
        overall[columns]
        .round(4)
        .to_string(index=False)
    )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
