from pathlib import Path

import pyarrow.parquet as parquet


DATA_DIR = Path("data")


def inspect_train_schema(dataset_name):
    dataset_dir = DATA_DIR / dataset_name
    train_files = list(dataset_dir.glob("train-*.parquet"))

    if len(train_files) != 1:
        print(
            f"{dataset_name}: expected one training file, "
            f"found {len(train_files)}."
        )
        return

    file = train_files[0]
    schema = parquet.read_schema(file)

    print(f"\nDataset: {dataset_name}")
    print(f"File: {file.name}")
    print("Columns:")

    for field in schema:
        print(f"  {field.name}: {field.type}")


if __name__ == "__main__":
    inspect_train_schema("deepset")
    inspect_train_schema("lakera_gandalf")