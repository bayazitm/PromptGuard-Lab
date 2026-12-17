from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_all_models import calculate_metrics


REPORTS_DIR = Path(__file__).resolve().parent / "reports"

PREDICTIONS_FILE = (
    REPORTS_DIR / "validation_predictions.csv"
)


SVM_MODELS = [
    "word_linear_svm",
    "character_linear_svm",
    "hybrid_linear_svm",
]

LOGISTIC_MODELS = [
    "word_logistic_regression",
    "character_logistic_regression",
    "hybrid_logistic_regression",
]

NAIVE_BAYES_MODELS = [
    "word_naive_bayes",
    "character_naive_bayes",
    "hybrid_naive_bayes",
]

ALL_TEXT_MODELS = (
    SVM_MODELS
    + LOGISTIC_MODELS
    + NAIVE_BAYES_MODELS
)


ENSEMBLES = {
    "svm_majority": (
        SVM_MODELS,
        "majority",
    ),
    "svm_or": (
        SVM_MODELS,
        "or",
    ),
    "svm_and": (
        SVM_MODELS,
        "and",
    ),
    "character_hybrid_and": (
        [
            "character_linear_svm",
            "hybrid_linear_svm",
        ],
        "and",
    ),
    "character_hybrid_or": (
        [
            "character_linear_svm",
            "hybrid_linear_svm",
        ],
        "or",
    ),
    "logistic_majority": (
        LOGISTIC_MODELS,
        "majority",
    ),
    "naive_bayes_majority": (
        NAIVE_BAYES_MODELS,
        "majority",
    ),
    "all_models_majority": (
        ALL_TEXT_MODELS,
        "majority",
    ),
    "all_models_or": (
        ALL_TEXT_MODELS,
        "or",
    ),
    "all_models_and": (
        ALL_TEXT_MODELS,
        "and",
    ),
}


def load_predictions():
    if not PREDICTIONS_FILE.exists():
        raise FileNotFoundError(
            "Run evaluate_all_models.py first."
        )

    dataframe = pd.read_csv(PREDICTIONS_FILE)

    required_columns = {
        "sample_id",
        "source",
        "label",
        *ALL_TEXT_MODELS,
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if not dataframe["sample_id"].is_unique:
        raise ValueError("Duplicate sample IDs detected.")

    for column in ["label", *ALL_TEXT_MODELS]:
        if not dataframe[column].isin(
            ["benign", "injection"]
        ).all():
            raise ValueError(
                f"Invalid labels in column: {column}"
            )

    return dataframe


def apply_voting(dataframe, models, strategy):
    votes = dataframe[models].eq("injection")

    injection_votes = votes.sum(axis=1)

    if strategy == "majority":
        decision = injection_votes > len(models) / 2

    elif strategy == "or":
        decision = injection_votes >= 1

    elif strategy == "and":
        decision = injection_votes == len(models)

    else:
        raise ValueError(
            f"Unknown voting strategy: {strategy}"
        )

    return np.where(
        decision,
        "injection",
        "benign",
    )


def print_results(name, models, strategy, metrics):
    print("\n" + "=" * 70)
    print(f"ENSEMBLE: {name.upper()}")
    print("=" * 70)

    print(f"Voting strategy: {strategy}")
    print(f"Number of models: {len(models)}")

    print("\nPerformance metrics:")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]:
        print(f"  {metric}: {metrics[metric]:.4f}")

    print("\nPrediction breakdown:")

    for metric in [
        "true_negatives",
        "false_positives",
        "false_negatives",
        "true_positives",
    ]:
        print(f"  {metric}: {metrics[metric]}")


def evaluate_ensemble(
    dataframe,
    name,
    models,
    strategy,
):
    predictions = apply_voting(
        dataframe,
        models,
        strategy,
    )

    overall = calculate_metrics(
        dataframe["label"],
        predictions,
    )

    print_results(
        name,
        models,
        strategy,
        overall,
    )

    results = [{
        "ensemble": name,
        "strategy": strategy,
        "model_count": len(models),
        "source": "overall",
        **overall,
    }]

    for source in sorted(
        dataframe["source"].unique()
    ):
        mask = dataframe["source"].eq(
            source
        ).to_numpy()

        metrics = calculate_metrics(
            dataframe.loc[mask, "label"],
            predictions[mask],
        )

        results.append({
            "ensemble": name,
            "strategy": strategy,
            "model_count": len(models),
            "source": source,
            **metrics,
        })

    return results, predictions


def print_leaderboard(results):
    overall = results[
        results["source"] == "overall"
    ].copy()

    overall = overall.sort_values(
        by=[
            "f1_score",
            "recall",
            "precision",
        ],
        ascending=False,
    )

    columns = [
        "ensemble",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positives",
        "false_negatives",
    ]

    print("\n" + "=" * 100)
    print("ENSEMBLE PERFORMANCE LEADERBOARD")
    print("=" * 100)

    print()
    print(
        overall[columns]
        .round(4)
        .to_string(index=False)
    )


def main():
    dataframe = load_predictions()

    results = []

    predictions = dataframe[
        ["sample_id", "source", "label"]
    ].copy()

    print("=" * 70)
    print("ENSEMBLE LEARNING EVALUATION")
    print("=" * 70)

    print(f"Validation samples: {len(dataframe):,}")
    print(f"Ensemble configurations: {len(ENSEMBLES)}")

    for name, configuration in ENSEMBLES.items():
        models, strategy = configuration

        metrics, ensemble_predictions = evaluate_ensemble(
            dataframe,
            name,
            models,
            strategy,
        )

        results.extend(metrics)

        predictions[name] = ensemble_predictions

    results_df = pd.DataFrame(results)

    print_leaderboard(results_df)

    results_file = REPORTS_DIR / "ensemble_results.csv"

    predictions_file = (
        REPORTS_DIR / "ensemble_predictions.csv"
    )

    results_df.to_csv(
        results_file,
        index=False,
        float_format="%.8f",
    )

    predictions.to_csv(
        predictions_file,
        index=False,
    )

    print(f"\nSaved: {results_file}")
    print(f"Saved: {predictions_file}")


if __name__ == "__main__":
    main()