from pathlib import Path
import csv

import pyarrow.parquet as parquet


DATA_DIR = Path("data")


def inspect_parquet_folder(folder_name):
    folder = DATA_DIR / folder_name
    files = sorted(folder.glob("*.parquet"))

    print(f"\n{folder_name}")

    if not files:
        print("  No Parquet files found.")
        return

    for file in files:
        metadata = parquet.read_metadata(file)
        print(f"  {file.name}: {metadata.num_rows} rows")


def inspect_csv():
    file = (
        DATA_DIR
        / "prompt_injection_detection"
        / "prompt_injection_dataset.csv"
    )

    print("\nprompt_injection_detection")

    if not file.exists():
        print("  CSV file not found.")
        return

    with file.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = reader.fieldnames
        count = sum(1 for _ in reader)

    print(f"  Rows: {count}")
    print(f"  Columns: {columns}")


if __name__ == "__main__":
    inspect_parquet_folder("deepset")
    inspect_csv()
    inspect_parquet_folder("lakera_gandalf")