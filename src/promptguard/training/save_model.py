import hashlib
import json
import platform

from dataclasses import asdict
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn

from promptguard.core.model_config import SELECTED_MODEL
from promptguard.core.selected_model import (
    build_selected_model,
    predict_with_threshold,
)
from promptguard.datasets.split_dataset import create_data_splits

from promptguard.paths import MODEL_DIR


MODEL_FILE = MODEL_DIR / "promptguard_v1.joblib"
METADATA_FILE = MODEL_DIR / "model_metadata.json"


def calculate_checksum(file_path):
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(65536),
            b"",
        ):
            sha256.update(chunk)

    return sha256.hexdigest()


def create_metadata(model, train_df):
    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    return {
        "project": "PromptGuard Lab",
        "configuration": asdict(SELECTED_MODEL),
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "training_samples": len(train_df),
        "feature_count": len(vectorizer.vocabulary_),
        "classes": classifier.classes_.tolist(),
        "training_distribution": {
            label: int(count)
            for label, count in
            train_df["label"].value_counts().items()
        },
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        "artifact": {
            "filename": MODEL_FILE.name,
            "size_bytes": MODEL_FILE.stat().st_size,
            "sha256": calculate_checksum(MODEL_FILE),
        },
    }


def verify_saved_model(original_model, validation_df):
    loaded_model = joblib.load(MODEL_FILE)

    original_predictions, original_scores = (
        predict_with_threshold(
            original_model,
            validation_df["text"],
        )
    )

    loaded_predictions, loaded_scores = (
        predict_with_threshold(
            loaded_model,
            validation_df["text"],
        )
    )

    if not np.array_equal(
        original_predictions,
        loaded_predictions,
    ):
        raise ValueError(
            "Prediction mismatch after serialization."
        )

    np.testing.assert_allclose(
        original_scores,
        loaded_scores,
        rtol=1e-12,
        atol=1e-12,
    )

    print("\nModel verification passed.")
    print(
        f"Verified predictions: "
        f"{len(loaded_predictions):,}"
    )

    print("Prediction consistency: 100%")

    print(
        "Maximum score difference: "
        f"{np.max(np.abs(original_scores - loaded_scores)):.12f}"
    )


def main():
    print("=" * 70)
    print("PROMPTGUARD LAB - MODEL PERSISTENCE")
    print("=" * 70)

    train_df, validation_df = create_data_splits()

    model = build_selected_model()

    print(f"\nModel: {SELECTED_MODEL.model_name}")
    print(f"Version: {SELECTED_MODEL.version}")

    print(
        f"Decision threshold: "
        f"{SELECTED_MODEL.decision_threshold}"
    )

    print(f"Training samples: {len(train_df):,}")

    print("\nTraining selected model...")

    model.fit(
        train_df["text"],
        train_df["label"],
    )

    print("Training completed.")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nSaving model...")

    joblib.dump(
        model,
        MODEL_FILE,
        compress=3,
    )

    metadata = create_metadata(model, train_df)

    METADATA_FILE.write_text(
        json.dumps(
            metadata,
            indent=4,
        ) + "\n",
        encoding="utf-8",
    )

    print(f"Model saved: {MODEL_FILE}")
    print(f"Metadata saved: {METADATA_FILE}")

    print("\nArtifact information:")

    print(
        f"  Features: "
        f"{metadata['feature_count']:,}"
    )

    print(
        f"  File size: "
        f"{MODEL_FILE.stat().st_size / 1024:.2f} KB"
    )

    print(
        f"  SHA-256: "
        f"{metadata['artifact']['sha256']}"
    )

    print("\nVerifying saved model...")

    verify_saved_model(
        model,
        validation_df,
    )

    print("\n" + "=" * 70)
    print("MODEL PERSISTENCE COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
