import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE
from promptguard.features.tfidf_features import create_vectorizer
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS


def create_model():
    return Pipeline([
        ("tfidf", create_vectorizer()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            alpha=1.0,
            random_state=RANDOM_STATE,
        )),
    ])


def print_results(y_true, predictions):
    metrics = evaluate_model(y_true, predictions)

    print("\n" + "=" * 60)
    print("TF-IDF + LOGISTIC REGRESSION")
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


def print_feature_coefficients(model, limit=20):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    features = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    if classifier.classes_[1] != "injection":
        coefficients = -coefficients

    sorted_indices = np.argsort(coefficients)

    benign_indices = sorted_indices[:limit]
    injection_indices = sorted_indices[-limit:][::-1]

    print("\n" + "=" * 60)
    print("TOP INJECTION-ASSOCIATED FEATURES")
    print("=" * 60)

    for index in injection_indices:
        print(
            f"{features[index]:<30}"
            f"{coefficients[index]:+.4f}"
        )

    print("\n" + "=" * 60)
    print("TOP BENIGN-ASSOCIATED FEATURES")
    print("=" * 60)

    for index in benign_indices:
        print(
            f"{features[index]:<30}"
            f"{coefficients[index]:+.4f}"
        )


def main():
    train_df, validation_df = create_data_splits()

    x_train = train_df["text"]
    y_train = train_df["label"]

    x_validation = validation_df["text"]
    y_validation = validation_df["label"]

    model = create_model()

    print("=" * 60)
    print("TRAINING LOGISTIC REGRESSION")
    print("=" * 60)

    print(f"Training samples: {len(x_train):,}")
    print(f"Validation samples: {len(x_validation):,}")

    model.fit(x_train, y_train)

    print("\nTraining completed.")

    classifier = model.named_steps["classifier"]
    vectorizer = model.named_steps["tfidf"]

    print(f"Features: {len(vectorizer.vocabulary_):,}")
    print(f"Iterations: {classifier.n_iter_[0]}")

    train_accuracy = model.score(x_train, y_train)
    validation_accuracy = model.score(
        x_validation,
        y_validation,
    )

    print(f"Training accuracy: {train_accuracy:.4f}")
    print(f"Validation accuracy: {validation_accuracy:.4f}")
    print(
        f"Accuracy gap: "
        f"{train_accuracy - validation_accuracy:.4f}"
    )

    predictions = model.predict(x_validation)

    print_results(y_validation, predictions)
    print_feature_coefficients(model)


if __name__ == "__main__":
    main()
