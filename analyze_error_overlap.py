from itertools import combinations
from pathlib import Path

import pandas as pd


REPORTS_DIR = Path(__file__).resolve().parent / "reports"

PREDICTIONS_FILE = (
    REPORTS_DIR / "validation_predictions.csv"
)


def load_predictions():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            "Run evaluate_all_models.py first."
        )

    dataframe = pd.read_csv(PREDICTIONS_FILE)

    if not dataframe["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs detected.")

    return dataframe


def get_text_models(dataframe):
    prefixes = (
        "word_",
        "character_",
        "hybrid_",
    )

    return [
        column
        for column in dataframe.columns
        if column.startswith(prefixes)
    ]


def get_error_sets(dataframe, model):
    incorrect = dataframe[
        dataframe[model] != dataframe["label"]
    ]

    false_positives = incorrect[
        incorrect["label"] == "benign"
    ]

    false_negatives = incorrect[
        incorrect["label"] == "injection"
    ]

    return {
        "errors": set(incorrect["sample_id"]),
        "false_positives": set(
            false_positives["sample_id"]
        ),
        "false_negatives": set(
            false_negatives["sample_id"]
        ),
    }


def calculate_jaccard(first, second):
    union = first | second

    if not union:
        return float("nan")

    return len(first & second) / len(union)


def compare_models(first_name, second_name, error_sets):
    first = error_sets[first_name]
    second = error_sets[second_name]

    first_errors = first["errors"]
    second_errors = second["errors"]

    return {
        "model_a": first_name,
        "model_b": second_name,
        "errors_a": len(first_errors),
        "errors_b": len(second_errors),
        "shared_errors": len(
            first_errors & second_errors
        ),
        "unique_errors_a": len(
            first_errors - second_errors
        ),
        "unique_errors_b": len(
            second_errors - first_errors
        ),
        "shared_false_positives": len(
            first["false_positives"]
            & second["false_positives"]
        ),
        "shared_false_negatives": len(
            first["false_negatives"]
            & second["false_negatives"]
        ),
        "jaccard_similarity": calculate_jaccard(
            first_errors,
            second_errors,
        ),
    }


def print_model_errors(error_sets):
    print("\n" + "=" * 75)
    print("INDIVIDUAL MODEL ERRORS")
    print("=" * 75)

    for model, errors in error_sets.items():
        print(f"\nModel: {model}")

        print(
            f"  Total errors: "
            f"{len(errors['errors'])}"
        )

        print(
            f"  False positives: "
            f"{len(errors['false_positives'])}"
        )

        print(
            f"  False negatives: "
            f"{len(errors['false_negatives'])}"
        )


def print_svm_comparison(results):
    svm_results = results[
        results["model_a"].str.endswith("linear_svm")
        & results["model_b"].str.endswith("linear_svm")
    ]

    print("\n" + "=" * 75)
    print("LINEAR SVM ERROR OVERLAP")
    print("=" * 75)

    for row in svm_results.itertuples():
        print(f"\n{row.model_a} vs {row.model_b}")

        print(f"  Shared errors: {row.shared_errors}")

        print(
            f"  Shared false positives: "
            f"{row.shared_false_positives}"
        )

        print(
            f"  Shared false negatives: "
            f"{row.shared_false_negatives}"
        )

        print(f"  Unique errors A: {row.unique_errors_a}")
        print(f"  Unique errors B: {row.unique_errors_b}")

        print(
            f"  Jaccard similarity: "
            f"{row.jaccard_similarity:.4f}"
        )


def analyze_shared_errors(dataframe, models):
    error_matrix = dataframe[models].ne(
        dataframe["label"],
        axis=0,
    )

    error_counts = error_matrix.sum(axis=1)

    results = dataframe[
        ["sample_id", "source", "label"]
    ].copy()

    results["models_incorrect"] = error_counts

    results = results[
        results["models_incorrect"] > 0
    ]

    results = results.sort_values(
        "models_incorrect",
        ascending=False,
    )

    print("\n" + "=" * 75)
    print("SHARED ERROR ANALYSIS")
    print("=" * 75)

    print(f"Text models evaluated: {len(models)}")

    print(
        f"Samples misclassified by at least one model: "
        f"{len(results)}"
    )

    print(
        f"Samples misclassified by all models: "
        f"{(error_counts == len(models)).sum()}"
    )

    print("\nMost difficult validation samples:")
    print(results.head(15).to_string(index=False))

    return results


def main():
    dataframe = load_predictions()

    models = get_text_models(dataframe)

    error_sets = {
        model: get_error_sets(dataframe, model)
        for model in models
    }

    print_model_errors(error_sets)

    comparisons = []

    for first, second in combinations(models, 2):
        comparisons.append(
            compare_models(
                first,
                second,
                error_sets,
            )
        )

    comparison_df = pd.DataFrame(comparisons)

    print_svm_comparison(comparison_df)

    difficult_samples = analyze_shared_errors(
        dataframe,
        models,
    )

    comparison_file = REPORTS_DIR / "error_overlap.csv"

    difficult_file = (
        REPORTS_DIR / "difficult_samples.csv"
    )

    comparison_df.to_csv(
        comparison_file,
        index=False,
        float_format="%.6f",
    )

    difficult_samples.to_csv(
        difficult_file,
        index=False,
    )

    print(f"\nSaved: {comparison_file}")
    print(f"Saved: {difficult_file}")


if __name__ == "__main__":
    main()