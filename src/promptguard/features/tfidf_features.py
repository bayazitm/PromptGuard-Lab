import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer

from promptguard.datasets.split_dataset import create_data_splits


def create_vectorizer():
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=20000,
        sublinear_tf=True,
        norm="l2",
    )


def extract_features(train_texts, validation_texts):
    vectorizer = create_vectorizer()

    x_train = vectorizer.fit_transform(train_texts)
    x_validation = vectorizer.transform(validation_texts)

    return vectorizer, x_train, x_validation


def calculate_sparsity(matrix):
    total_elements = matrix.shape[0] * matrix.shape[1]

    return (1 - matrix.nnz / total_elements) * 100


def print_matrix_statistics(name, matrix):
    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print(f"Documents: {matrix.shape[0]:,}")
    print(f"Features: {matrix.shape[1]:,}")
    print(f"Non-zero values: {matrix.nnz:,}")
    print(f"Sparsity: {calculate_sparsity(matrix):.2f}%")

    average_features = matrix.nnz / matrix.shape[0]

    print(f"Average active features: {average_features:.2f}")

    empty_documents = (matrix.getnnz(axis=1) == 0).sum()

    print(f"Empty feature vectors: {empty_documents}")


def print_vocabulary_statistics(vectorizer):
    features = vectorizer.get_feature_names_out()

    unigrams = sum(" " not in feature for feature in features)
    bigrams = sum(" " in feature for feature in features)

    print("\n" + "=" * 60)
    print("VOCABULARY STATISTICS")
    print("=" * 60)

    print(f"Vocabulary size: {len(features):,}")
    print(f"Unigrams: {unigrams:,}")
    print(f"Bigrams: {bigrams:,}")


def print_top_features(vectorizer, matrix, limit=20):
    feature_names = vectorizer.get_feature_names_out()

    mean_scores = np.asarray(
        matrix.mean(axis=0)
    ).ravel()

    top_indices = np.argsort(mean_scores)[::-1][:limit]

    print("\n" + "=" * 60)
    print("TOP FEATURES BY MEAN TF-IDF SCORE")
    print("=" * 60)

    for index in top_indices:
        print(
            f"{feature_names[index]:<30}"
            f"{mean_scores[index]:.6f}"
        )


def main():
    train_df, validation_df = create_data_splits()

    vectorizer, x_train, x_validation = extract_features(
        train_df["text"],
        validation_df["text"],
    )

    print("=" * 60)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 60)

    print_matrix_statistics(
        "TRAINING FEATURE MATRIX",
        x_train,
    )

    print_matrix_statistics(
        "VALIDATION FEATURE MATRIX",
        x_validation,
    )

    print_vocabulary_statistics(vectorizer)

    print_top_features(
        vectorizer,
        x_train,
    )


if __name__ == "__main__":
    main()
