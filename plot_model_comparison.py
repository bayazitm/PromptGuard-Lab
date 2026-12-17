from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
OUTPUT_DIR = REPORTS_DIR / "figures"
RESULTS_FILE = REPORTS_DIR / "model_comparison.csv"


MODEL_NAMES = {
    "dummy_most_frequent": "Dummy - Most Frequent",
    "dummy_stratified": "Dummy - Stratified",
    "length_logistic_regression": "Length - Logistic Regression",
    "length_decision_tree": "Length - Decision Tree",
    "word_logistic_regression": "Word - Logistic Regression",
    "character_logistic_regression": "Character - Logistic Regression",
    "hybrid_logistic_regression": "Hybrid - Logistic Regression",
    "word_naive_bayes": "Word - Naive Bayes",
    "character_naive_bayes": "Character - Naive Bayes",
    "hybrid_naive_bayes": "Hybrid - Naive Bayes",
    "word_linear_svm": "Word - Linear SVM",
    "character_linear_svm": "Character - Linear SVM",
    "hybrid_linear_svm": "Hybrid - Linear SVM",
}


COLORS = {
    "Baseline": "#94A3B8",
    "Logistic Regression": "#2563EB",
    "Naive Bayes": "#7C3AED",
    "Linear SVM": "#059669",
}


def get_algorithm(model):
    if model.startswith(("dummy_", "length_")):
        return "Baseline"

    if model.endswith("logistic_regression"):
        return "Logistic Regression"

    if model.endswith("naive_bayes"):
        return "Naive Bayes"

    if model.endswith("linear_svm"):
        return "Linear SVM"

    raise ValueError(f"Unknown model: {model}")


def load_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run evaluate_all_models.py first."
        )

    dataframe = pd.read_csv(RESULTS_FILE)

    dataframe["display_name"] = (
        dataframe["model"].map(MODEL_NAMES)
    )

    if dataframe["display_name"].isna().any():
        raise ValueError("Unknown model name detected.")

    dataframe["algorithm"] = (
        dataframe["model"].apply(get_algorithm)
    )

    dataframe["color"] = (
        dataframe["algorithm"].map(COLORS)
    )

    return dataframe


def save_figure(fig, filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / filename

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


def plot_performance(dataframe):
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 15),
    )

    ranked = dataframe.sort_values(
        "f1_score",
        ascending=True,
    )

    # Model leaderboard
    ax = axes[0]

    bars = ax.barh(
        ranked["display_name"],
        ranked["f1_score"],
        color=ranked["color"],
        height=0.65,
    )

    ax.bar_label(
        bars,
        labels=[
            f"{score:.2%}"
            for score in ranked["f1_score"]
        ],
        padding=6,
        fontsize=10,
        fontweight="bold",
    )

    ax.set_xlim(0, 1.12)
    ax.set_xlabel("F1-Score")

    ax.set_title(
        "Model Performance Leaderboard",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )

    ax.grid(axis="y", visible=False)

    # Error comparison
    ax = axes[1]

    text_models = dataframe[
        dataframe["algorithm"] != "Baseline"
    ].copy()

    text_models = text_models.sort_values(
        "f1_score",
        ascending=True,
    )

    positions = np.arange(len(text_models))
    width = 0.35

    fp_bars = ax.barh(
        positions - width / 2,
        text_models["false_positives"],
        height=width,
        color="#2563EB",
        label="False Positives",
    )

    fn_bars = ax.barh(
        positions + width / 2,
        text_models["false_negatives"],
        height=width,
        color="#DC2626",
        label="False Negatives",
    )

    ax.bar_label(fp_bars, padding=4, fontsize=10)
    ax.bar_label(fn_bars, padding=4, fontsize=10)

    ax.set_yticks(positions)
    ax.set_yticklabels(text_models["display_name"])

    ax.set_xlabel("Number of Errors")

    ax.set_title(
        "Classification Errors by Text Model",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )

    ax.legend(loc="upper right")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.15)

    fig.suptitle(
        "Prompt Injection Detection - Model Comparison",
        fontsize=21,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.940,
        "13 Model Configurations | 952 Validation Samples",
        ha="center",
        fontsize=13,
        color="#64748B",
    )

    sns.despine()

    fig.tight_layout(
        rect=[0, 0, 1, 0.94],
        pad=3,
    )

    save_figure(fig, "model_performance.png")


def plot_efficiency(dataframe):
    text_models = dataframe[
        dataframe["algorithm"] != "Baseline"
    ].copy()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(15, 18),
    )

    metrics = [
        (
            "training_time_seconds",
            "Model Training Time",
            "Seconds",
        ),
        (
            "prediction_time_ms",
            "Batch Prediction Time",
            "Milliseconds per 952 Samples",
        ),
    ]

    for ax, (metric, title, xlabel) in zip(
        axes[:2],
        metrics,
    ):
        ranked = text_models.sort_values(
            metric,
            ascending=False,
        )

        bars = ax.barh(
            ranked["display_name"],
            ranked[metric],
            color=ranked["color"],
            height=0.65,
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.3f}"
                for value in ranked[metric]
            ],
            padding=5,
            fontsize=10,
        )

        ax.set_title(
            title,
            fontsize=16,
            fontweight="bold",
            pad=15,
        )

        ax.set_xlabel(xlabel)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.15)

    # Performance versus prediction time
    ax = axes[2]

    markers = {
        "word": "o",
        "character": "s",
        "hybrid": "^",
    }

    for algorithm, group in text_models.groupby("algorithm"):
        for row in group.itertuples():
            feature_type = row.model.split("_")[0]

            ax.scatter(
                row.prediction_time_ms,
                row.f1_score,
                color=COLORS[algorithm],
                marker=markers[feature_type],
                s=150,
                edgecolors="white",
                linewidths=1,
                zorder=3,
            )

    from matplotlib.lines import Line2D

    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            color=color,
            markersize=9,
            label=algorithm,
        )
        for algorithm, color in COLORS.items()
        if algorithm != "Baseline"
    ]

    handles.extend([
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            color="#475569",
            markersize=9,
            label=name.capitalize(),
        )
        for name, marker in markers.items()
    ])

    ax.legend(
        handles=handles,
        loc="center",
        ncol=2,
        fontsize=9,
    )

    ax.set_title(
        "Predictive Performance vs. Computational Cost",
        fontsize=16,
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Batch Prediction Time (ms)")
    ax.set_ylabel("F1-Score")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "Computational Efficiency Analysis",
        fontsize=21,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.945,
        "Text Classification Models | Validation Benchmark",
        ha="center",
        fontsize=13,
        color="#64748B",
    )

    sns.despine()

    fig.tight_layout(
        rect=[0, 0, 1, 0.95],
        pad=3,
    )

    save_figure(fig, "model_efficiency.png")


if __name__ == "__main__":
    sns.set_theme(style="whitegrid")

    results = load_results()

    plot_performance(results)
    plot_efficiency(results)