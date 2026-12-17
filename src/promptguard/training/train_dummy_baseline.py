from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE


STRATEGIES = ["most_frequent", "stratified"]
POSITIVE_LABEL = "injection"
LABELS = ["benign", "injection"]


def evaluate_model(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
        "recall": recall_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_true,
            y_pred,
            pos_label=POSITIVE_LABEL,
            zero_division=0,
        ),
    }


def train_dummy_model(train_df, validation_df, strategy):
    model = DummyClassifier(
        strategy=strategy,
        random_state=RANDOM_STATE,
    )

    x_train = train_df[["text"]]
    y_train = train_df["label"]

    x_validation = validation_df[["text"]]
    y_validation = validation_df["label"]

    model.fit(x_train, y_train)

    predictions = model.predict(x_validation)

    metrics = evaluate_model(y_validation, predictions)

    return metrics, predictions


def print_results(strategy, y_true, predictions, metrics):
    print("\n" + "=" * 60)
    print(f"DUMMY CLASSIFIER - {strategy.upper()}")
    print("=" * 60)

    print("\nPerformance metrics:")

    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=LABELS,
    )

    tn, fp, fn, tp = matrix.ravel()

    print("\nConfusion matrix:")
    print(matrix)

    print("\nPrediction breakdown:")
    print(f"  True negatives:  {tn}")
    print(f"  False positives: {fp}")
    print(f"  False negatives: {fn}")
    print(f"  True positives:  {tp}")

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            predictions,
            labels=LABELS,
            zero_division=0,
            digits=4,
        )
    )


def main():
    train_df, validation_df = create_data_splits()

    print("=" * 60)
    print("BASELINE MODEL EVALUATION")
    print("=" * 60)

    print(f"Training samples: {len(train_df):,}")
    print(f"Validation samples: {len(validation_df):,}")

    for strategy in STRATEGIES:
        metrics, predictions = train_dummy_model(
            train_df,
            validation_df,
            strategy,
        )

        print_results(
            strategy,
            validation_df["label"],
            predictions,
            metrics,
        )


if __name__ == "__main__":
    main()
