from dataclasses import asdict

import pandas as pd

from promptguard.datasets.load_training_data import (
    load_deepset_train,
    load_detection_train,
)


def load_dataframe():
    records = load_deepset_train() + load_detection_train()

    return pd.DataFrame(
        [asdict(record) for record in records]
    )


def add_text_features(df):
    df = df.copy()

    df["char_count"] = df["text"].str.len()
    df["word_count"] = df["text"].str.split().str.len()

    return df


def print_overview(df):
    print("=" * 60)
    print("TRAINING DATASET OVERVIEW")
    print("=" * 60)

    print(f"\nTotal records: {len(df):,}")
    print(f"Total sources: {df['source'].nunique()}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print("\nClass distribution:")

    counts = df["label"].value_counts()

    for label, count in counts.items():
        percentage = count / len(df) * 100

        print(f"  {label}: {count:,} ({percentage:.2f}%)")


def print_length_statistics(df):
    print("\n" + "=" * 60)
    print("TEXT LENGTH STATISTICS")
    print("=" * 60)

    columns = ["char_count", "word_count"]

    print("\nOverall statistics:")
    print(df[columns].describe().round(2).to_string())

    print("\nStatistics by label:")

    summary = df.groupby("label")[columns].agg(
        ["mean", "median", "min", "max"]
    )

    print(summary.round(2).to_string())


def print_source_statistics(df):
    print("\n" + "=" * 60)
    print("DATA SOURCE STATISTICS")
    print("=" * 60)

    distribution = pd.crosstab(
        df["source"],
        df["label"],
        margins=True,
        margins_name="Total",
    )

    print()
    print(distribution.to_string())


def print_length_by_source(df):
    print("\n" + "=" * 60)
    print("TEXT LENGTH BY SOURCE")
    print("=" * 60)

    summary = df.groupby("source")[
        ["char_count", "word_count"]
    ].agg(["mean", "median", "max"])

    print()
    print(summary.round(2).to_string())


if __name__ == "__main__":
    dataframe = load_dataframe()
    dataframe = add_text_features(dataframe)

    print_overview(dataframe)
    print_length_statistics(dataframe)
    print_source_statistics(dataframe)
    print_length_by_source(dataframe)
