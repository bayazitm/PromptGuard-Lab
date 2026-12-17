from sklearn.model_selection import train_test_split

from promptguard.analysis.analyze_training_data import load_dataframe
from promptguard.datasets.check_train_duplicates import normalize_text


RANDOM_STATE = 42
VALIDATION_SIZE = 0.20


def create_data_splits():
    dataframe = load_dataframe()

    if not dataframe["split"].eq("train").all():
        raise ValueError("Expected training records only.")

    stratification = (
        dataframe["source"] + "_" + dataframe["label"]
    )

    train_df, validation_df = train_test_split(
        dataframe,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratification,
    )

    train_df = train_df.copy().reset_index(drop=True)
    validation_df = validation_df.copy().reset_index(drop=True)

    validation_df["split"] = "validation"

    validate_splits(train_df, validation_df, len(dataframe))

    return train_df, validation_df


def validate_splits(train_df, validation_df, expected_total):
    if len(train_df) + len(validation_df) != expected_total:
        raise ValueError("Record count mismatch after splitting.")

    train_texts = set(train_df["text"].map(normalize_text))
    validation_texts = set(
        validation_df["text"].map(normalize_text)
    )

    overlap = train_texts & validation_texts

    if overlap:
        raise ValueError(
            f"Detected {len(overlap)} overlapping texts."
        )

    train_groups = set(zip(train_df["source"], train_df["label"]))
    validation_groups = set(
        zip(validation_df["source"], validation_df["label"])
    )

    if train_groups != validation_groups:
        raise ValueError(
            "Source-label groups differ between splits."
        )


def print_split_summary(name, dataframe):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Total records: {len(dataframe):,}")

    print("\nClass distribution:")

    for label, count in dataframe["label"].value_counts().items():
        percentage = count / len(dataframe) * 100

        print(f"  {label}: {count:,} ({percentage:.2f}%)")

    print("\nSource distribution:")

    for source, count in dataframe["source"].value_counts().items():
        percentage = count / len(dataframe) * 100

        print(f"  {source}: {count:,} ({percentage:.2f}%)")

    print("\nClass distribution by source:")

    distribution = (
        dataframe.groupby(["source", "label"])
        .size()
        .unstack(fill_value=0)
    )

    print(distribution.to_string())


if __name__ == "__main__":
    train_df, validation_df = create_data_splits()

    print_split_summary("TRAINING SET", train_df)
    print_split_summary("VALIDATION SET", validation_df)

    print("\n" + "=" * 60)
    print("SPLIT VALIDATION")
    print("=" * 60)

    print(f"Random state: {RANDOM_STATE}")
    print(f"Validation ratio: {VALIDATION_SIZE:.0%}")
    print(f"Combined records: {len(train_df) + len(validation_df):,}")
    print("Normalized text overlap: 0")
    print("Source-label groups preserved: Yes")
    print("Status: All checks passed.")
