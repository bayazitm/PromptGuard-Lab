from collections import defaultdict
import unicodedata

from promptguard.datasets.load_training_data import load_deepset_train, load_detection_train


def normalize_text(text):
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.casefold().split())


def check_duplicates(records):
    groups = defaultdict(list)

    for record in records:
        normalized = normalize_text(record.text)
        groups[normalized].append(record)

    duplicates = [
        group
        for group in groups.values()
        if len(group) > 1
    ]

    cross_source = [
        group
        for group in duplicates
        if len({record.source for record in group}) > 1
    ]

    conflicting_labels = [
        group
        for group in groups.values()
        if len({record.label for record in group}) > 1
    ]

    print(f"Total records: {len(records)}")
    print(f"Unique normalized texts: {len(groups)}")
    print(f"Duplicate text groups: {len(duplicates)}")
    print(f"Groups shared across sources: {len(cross_source)}")
    print(f"Groups with conflicting labels: {len(conflicting_labels)}")


if __name__ == "__main__":
    records = load_deepset_train() + load_detection_train()
    check_duplicates(records)
