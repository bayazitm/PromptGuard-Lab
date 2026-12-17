import csv
from collections import Counter, defaultdict
from itertools import combinations

import pyarrow.parquet as parquet

from promptguard.datasets.check_train_duplicates import normalize_text
from promptguard.datasets.load_training_data import DATA_DIR
from promptguard.datasets.records import from_deepset, from_detection_dataset


def load_deepset_records():
    folder = DATA_DIR / "deepset"
    records = []

    for split in ("train", "test"):
        files = list(folder.glob(f"{split}-*.parquet"))

        if len(files) != 1:
            raise ValueError(
                f"Expected one deepset {split} file, "
                f"found {len(files)}."
            )

        table = parquet.read_table(
            files[0],
            columns=["text", "label"],
        )

        for row in table.to_pylist():
            records.append(from_deepset(row, split))

    return records


def load_detection_records():
    file = (
        DATA_DIR
        / "prompt_injection_detection"
        / "prompt_injection_dataset.csv"
    )

    records = []

    with file.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)

        for row in reader:
            records.append(from_detection_dataset(row))

    return records


def group_by_split(records):
    splits = defaultdict(lambda: defaultdict(list))

    for record in records:
        split = record.split.strip().lower()

        if split in {"val", "valid", "dev"}:
            split = "validation"

        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unexpected split: {record.split!r}")

        text = normalize_text(record.text)

        if not text:
            raise ValueError(
                f"Empty normalized text in {record.source}."
            )

        splits[split][text].append(record)

    return splits


def check_leakage(records):
    splits = group_by_split(records)

    print("=" * 55)
    print("DATA LEAKAGE ANALYSIS")
    print("=" * 55)

    print(f"\nTotal records: {len(records)}")

    print("\nDataset distribution:")

    distribution = Counter(
        (record.source, record.split)
        for record in records
    )

    for (source, split), count in sorted(distribution.items()):
        print(f"  {source} ({split}): {count}")

    print("\nUnique normalized texts per split:")

    for split, groups in sorted(splits.items()):
        print(f"  {split}: {len(groups)}")

    leaked_texts = set()

    for first, second in combinations(sorted(splits), 2):
        first_groups = splits[first]
        second_groups = splits[second]

        overlap = first_groups.keys() & second_groups.keys()

        leaked_texts.update(overlap)

        cross_source = 0
        conflicting_labels = 0
        affected_records = 0

        for text in overlap:
            group = first_groups[text] + second_groups[text]

            sources = {record.source for record in group}
            labels = {record.label for record in group}

            affected_records += len(group)

            if len(sources) > 1:
                cross_source += 1

            if len(labels) > 1:
                conflicting_labels += 1

        print(f"\n{first.upper()} vs {second.upper()}")
        print("-" * 55)
        print(f"Shared normalized texts: {len(overlap)}")
        print(f"Affected records: {affected_records}")
        print(f"Cross-source overlaps: {cross_source}")
        print(f"Conflicting label groups: {conflicting_labels}")

    print("\n" + "=" * 55)
    print("SUMMARY")
    print("=" * 55)

    print(f"Unique overlapping texts: {len(leaked_texts)}")

    if leaked_texts:
        print("Status: Potential data leakage detected.")
    else:
        print("Status: No exact normalized overlap detected.")


if __name__ == "__main__":
    deepset_records = load_deepset_records()
    detection_records = load_detection_records()

    records = deepset_records + detection_records

    check_leakage(records)
