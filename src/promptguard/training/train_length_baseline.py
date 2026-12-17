from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

from promptguard.analysis.analyze_training_data import add_text_features
from promptguard.datasets.split_dataset import create_data_splits, RANDOM_STATE
from promptguard.training.train_dummy_baseline import evaluate_model, LABELS


FEATURES = ["char_count", "word_count"]


def create_models():
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            )),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
    }


def prepare_features(dataframe):
    dataframe = add_text_features(dataframe)

    return dataframe[FEATURES]


def print_results(name, y_true, predictions, metrics):
    print("\n" + "=" * 60)
    print(f"LENGTH BASELINE - {name.upper()}")
    print("=" * 60)

    print("\nPerformance metrics:")

    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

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


def print_feature_importance(model):
    print("\nFeature importance:")

    for feature, importance in zip(
        FEATURES,
        model.feature_importances_,
    ):
        print(f"  {feature}: {importance:.4f}")


def main():
    train_df, validation_df = create_data_splits()

    x_train = prepare_features(train_df)
    x_validation = prepare_features(validation_df)

    y_train = train_df["label"]
    y_validation = validation_df["label"]

    models = create_models()

    print("=" * 60)
    print("LENGTH-BASED MODEL EVALUATION")
    print("=" * 60)

    print(f"Training samples: {len(x_train):,}")
    print(f"Validation samples: {len(x_validation):,}")
    print(f"Features: {', '.join(FEATURES)}")

    for name, model in models.items():
        model.fit(x_train, y_train)

        predictions = model.predict(x_validation)

        metrics = evaluate_model(
            y_validation,
            predictions,
        )

        print_results(
            name,
            y_validation,
            predictions,
            metrics,
        )

        if isinstance(model, DecisionTreeClassifier):
            print_feature_importance(model)


if __name__ == "__main__":
    main()
