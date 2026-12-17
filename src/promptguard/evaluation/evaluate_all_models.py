from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.metrics import confusion_matrix

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE

from promptguard.training.train_dummy_baseline import evaluate_model, LABELS

from promptguard.training.train_length_baseline import (
    create_models as create_length_models,
    prepare_features,
)

from promptguard.training.train_logistic_regression import create_model
from promptguard.training.train_character_model import create_character_model
from promptguard.training.train_hybrid_model import create_hybrid_model

from promptguard.training.train_naive_bayes import (
    create_naive_bayes_model,
    FEATURE_FACTORIES,
)

from promptguard.training.train_linear_svm import create_svm_model

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR

PREDICTION_REPEATS = 5


def build_models():
    models = {
        "dummy_most_frequent": (
            DummyClassifier(
                strategy="most_frequent",
                random_state=RANDOM_STATE,
            ),
            "text",
        ),
        "dummy_stratified": (
            DummyClassifier(
                strategy="stratified",
                random_state=RANDOM_STATE,
            ),
            "text",
        ),
    }

    for name, model in create_length_models().items():
        key = name.lower().replace(" ", "_")

        models[f"length_{key}"] = (
            model,
            "length",
        )

    models["word_logistic_regression"] = (
        create_model(),
        "text",
    )

    models["character_logistic_regression"] = (
        create_character_model(),
        "text",
    )

    models["hybrid_logistic_regression"] = (
        create_hybrid_model(),
        "text",
    )

    for feature_type in FEATURE_FACTORIES:
        prefix = feature_type.replace("_tfidf", "")

        models[f"{prefix}_naive_bayes"] = (
            create_naive_bayes_model(feature_type),
            "text",
        )

        models[f"{prefix}_linear_svm"] = (
            create_svm_model(feature_type),
            "text",
        )

    return models


def prepare_input(dataframe, input_type):
    if input_type == "length":
        return prepare_features(dataframe)

    if input_type == "text":
        return dataframe["text"]

    raise ValueError(
        f"Unknown input type: {input_type}"
    )


def measure_prediction_time(model, features):
    durations = []

    model.predict(features)

    for _ in range(PREDICTION_REPEATS):
        start = perf_counter()

        predictions = model.predict(features)

        durations.append(
            perf_counter() - start
        )

    median_time = float(np.median(durations))

    return predictions, median_time


def calculate_metrics(y_true, predictions):
    metrics = evaluate_model(
        y_true,
        predictions,
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "samples": len(y_true),
        **metrics,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
    }


def evaluate_single_model(
    name,
    model,
    input_type,
    train_df,
    validation_df,
):
    x_train = prepare_input(
        train_df,
        input_type,
    )

    x_validation = prepare_input(
        validation_df,
        input_type,
    )

    y_train = train_df["label"]
    y_validation = validation_df["label"]

    start = perf_counter()

    model.fit(x_train, y_train)

    training_time = perf_counter() - start

    training_accuracy = model.score(
        x_train,
        y_train,
    )

    predictions, prediction_time = (
        measure_prediction_time(
            model,
            x_validation,
        )
    )

    overall = calculate_metrics(
        y_validation,
        predictions,
    )

    result = {
        "model": name,
        "training_accuracy": training_accuracy,
        "training_time_seconds": training_time,
        "prediction_time_ms": prediction_time * 1000,
        "mean_time_per_sample_ms": (
            prediction_time * 1000 / len(validation_df)
        ),
        "accuracy_gap": (
            training_accuracy - overall["accuracy"]
        ),
        **overall,
    }

    source_results = []

    for source in sorted(
        validation_df["source"].unique()
    ):
        mask = validation_df["source"].eq(
            source
        ).to_numpy()

        metrics = calculate_metrics(
            y_validation[mask],
            predictions[mask],
        )

        source_results.append({
            "model": name,
            "source": source,
            **metrics,
        })

    return result, source_results, predictions


def print_leaderboard(results):
    print("\n" + "=" * 100)
    print("MODEL PERFORMANCE LEADERBOARD")
    print("=" * 100)

    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "false_positives",
        "false_negatives",
    ]

    print()
    print(
        results[columns]
        .round(4)
        .to_string(index=False)
    )


def print_timing_results(results):
    print("\n" + "=" * 100)
    print("MODEL TIMING COMPARISON")
    print("=" * 100)

    columns = [
        "model",
        "training_time_seconds",
        "prediction_time_ms",
        "mean_time_per_sample_ms",
    ]

    timing = results.sort_values(
        "prediction_time_ms"
    )

    print()
    print(
        timing[columns]
        .round(6)
        .to_string(index=False)
    )


def save_results(results, sources, predictions):
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    files = {
        "model_comparison.csv": results,
        "model_source_comparison.csv": sources,
        "validation_predictions.csv": predictions,
    }

    for filename, dataframe in files.items():
        output_file = OUTPUT_DIR / filename

        dataframe.to_csv(
            output_file,
            index=False,
            float_format="%.8f",
        )

        print(f"Saved: {output_file}")


def main():
    train_df, validation_df = create_data_splits()

    models = build_models()

    results = []
    source_results = []

    predictions = validation_df[
        ["source", "label"]
    ].copy()

    predictions.insert(
        0,
        "sample_id",
        range(len(validation_df)),
    )

    print("=" * 70)
    print("UNIFIED MODEL EVALUATION")
    print("=" * 70)

    print(f"Total models: {len(models)}")
    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")

    for index, (name, configuration) in enumerate(
        models.items(),
        start=1,
    ):
        model, input_type = configuration

        print(
            f"\n[{index}/{len(models)}] "
            f"Evaluating {name}..."
        )

        result, sources, model_predictions = (
            evaluate_single_model(
                name,
                model,
                input_type,
                train_df,
                validation_df,
            )
        )

        results.append(result)
        source_results.extend(sources)

        predictions[name] = model_predictions

        print(f"  Accuracy: {result['accuracy']:.4f}")
        print(f"  F1-score: {result['f1_score']:.4f}")

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=[
            "f1_score",
            "recall",
            "precision",
        ],
        ascending=False,
    ).reset_index(drop=True)

    sources_df = pd.DataFrame(source_results)

    print_leaderboard(results_df)
    print_timing_results(results_df)

    print("\n" + "=" * 70)
    print("SAVING EXPERIMENT RESULTS")
    print("=" * 70)

    save_results(
        results_df,
        sources_df,
        predictions,
    )


if __name__ == "__main__":
    main()
