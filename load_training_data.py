import csv
from collections import Counter
from pathlib import Path

import pyarrow.parquet as parquet

from records import from_deepset, from_detection_dataset


DATA_DIR = Path(__file__).resolve().parent / "data"


def load_deepset_train():
    folder = DATA_DIR / "deepset"
    train_files = list(folder.glob("train-*.parquet"))

    if len(train_files) != 1:
        raise ValueError(
            f"Expected one deepset training file, found {len(train_files)}."
        )

    table = parquet.read_table(train_files[0])

    return [
        from_deepset(row, split="train")
        for row in table.to_pylist()
    ]


def load_detection_train():
    file = (
        DATA_DIR
        / "prompt_injection_detection"
        / "prompt_injection_dataset.csv"
    )

    records = []

    with file.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            if row["split"] == "train":
                records.append(from_detection_dataset(row))

    return records


def print_summary(name, records):
    labels = Counter(record.label for record in records)

    print(f"\nDataset: {name}")
    print(f"Total records: {len(records)}")

    for label, count in sorted(labels.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    deepset_records = load_deepset_train()
    detection_records = load_detection_train()

    print_summary("deepset", deepset_records)
    print_summary("prompt_injection_detection", detection_records)