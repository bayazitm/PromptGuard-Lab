from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
OUTPUT_DIR = REPORTS_DIR / "figures"
RESULTS_FILE = REPORTS_DIR / "cross_dataset_results.csv"

SOURCE_NAMES = {
    "deepset": "Deepset",
    "prompt_injection_detection": "PID",
}

METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1-Score",
}


def load_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run cross_dataset_evaluation.py first."
        )

    dataframe = pd.read_csv(RESULTS_FILE)

    required_columns = {
        "train_source",
        "validation_source",
        *METRICS.keys(),
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    for column in ["train_source", "validation_source"]:
        dataframe[column] = dataframe[column].map(SOURCE_NAMES)

        if dataframe[column].isna().any():
            raise ValueError(
                f"Unknown dataset source in {column}."
            )

    return dataframe


def create_metric_matrix(dataframe, metric):
    matrix = dataframe.pivot(
        index="train_source",
        columns="validation_source",
        values=metric,
    )

    order = list(SOURCE_NAMES.values())

    matrix = matrix.reindex(
        index=order,
        columns=order,
    )

    if matrix.isna().any().any():
        raise ValueError(
            f"Incomplete experiment results for {metric}."
        )

    if not matrix.ge(0).all().all() or not matrix.le(1).all().all():
        raise ValueError(
            f"Invalid metric values for {metric}."
        )

    return matrix


def plot_heatmaps(dataframe):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="white")

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 11),
    )

    for ax, (metric, title) in zip(
        axes.flat,
        METRICS.items(),
    ):
        matrix = create_metric_matrix(
            dataframe,
            metric,
        )

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".2%",
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            square=True,
            linewidths=2,
            linecolor="white",
            annot_kws={
                "fontsize": 15,
                "fontweight": "bold",
            },
            cbar_kws={
                "shrink": 0.8,
            },
            ax=ax,
        )

        ax.set_title(
            title,
            fontsize=16,
            fontweight="bold",
            pad=14,
        )

        ax.set_xlabel(
            "Validation Dataset",
            fontsize=11,
        )

        ax.set_ylabel(
            "Training Dataset",
            fontsize=11,
        )

        ax.tick_params(
            axis="x",
            rotation=0,
            labelsize=11,
        )

        ax.tick_params(
            axis="y",
            rotation=0,
            labelsize=11,
        )

    fig.suptitle(
        "Cross-Dataset Model Performance",
        fontsize=21,
        fontweight="bold",
        y=0.99,
    )

    fig.text(
        0.5,
        0.945,
        "TF-IDF + Logistic Regression",
        ha="center",
        fontsize=13,
        color="#64748B",
    )

    fig.text(
        0.5,
        0.015,
        "PID: Prompt Injection Detection Dataset",
        ha="center",
        fontsize=11,
        color="#64748B",
    )

    fig.tight_layout(
        rect=[0, 0.04, 1, 0.92],
        pad=2.5,
    )

    output_file = OUTPUT_DIR / "cross_dataset_heatmap.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


if __name__ == "__main__":
    results = load_results()
    plot_heatmaps(results)