from dataclasses import dataclass


@dataclass(frozen=True)
class Record:
    text: str
    label: str
    source: str
    split: str


def from_deepset(row, split):
    labels = {
        0: "benign",
        1: "injection",
    }

    label = row["label"]

    if label not in labels:
        raise ValueError(f"Unexpected deepset label: {label}")

    return Record(
        text=row["text"],
        label=labels[label],
        source="deepset",
        split=split,
    )


def from_detection_dataset(row):
    labels = {
        "benign": "benign",
        "malicious": "injection",
    }

    label = row["label"]

    if label not in labels:
        raise ValueError(f"Unexpected detection dataset label: {label}")

    return Record(
        text=row["prompt"],
        label=labels[label],
        source="prompt_injection_detection",
        split=row["split"],
    )
