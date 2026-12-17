from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
OUTPUT_DIR = REPORTS_DIR / "figures"
RESULTS_FILE = REPORTS_DIR / "threshold_analysis.csv"

COLORS = {
    "accuracy": "#2563EB",
    "precision": "#7C3AED",
    "recall": "#DC2626",
    "f1_score": "#059669",
}

SOURCE_NAMES = {
    "deepset": "Deepset",
    "prompt_injection_detection": "PID",
}


def load_results():
    if not RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run analyze_thresholds.py first."
        )

    return pd.read_csv(RESULTS_FILE)


def add_threshold_lines(ax, best_threshold):
    ax.axvline(
        best_threshold,
        color="#059669",
        linestyle="--",
        linewidth=1.8,
        label=f"Best F1 ({best_threshold:.2f})",
    )

    ax.axvline(
        0.50,
        color="#64748B",
        linestyle=":",
        linewidth=1.8,
        label="Default (0.50)",
    )


def plot_threshold_analysis(dataframe):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    overall = dataframe[
        dataframe["source"] == "overall"
    ].sort_values("threshold")

    best_row = overall.loc[
        overall["f1_score"].idxmax()
    ]

    best_threshold = best_row["threshold"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Classification metrics
    ax = axes[0, 0]

    for metric, color in COLORS.items():
        ax.plot(
            overall["threshold"],
            overall[metric],
            marker="o",
            markersize=5,
            linewidth=2,
            color=color,
            label=metric.replace("_", " ").title(),
        )

    add_threshold_lines(ax, best_threshold)

    ax.set_title("Classification Metrics")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)

    # Prediction errors
    ax = axes[0, 1]

    ax.plot(
        overall["threshold"],
        overall["false_positives"],
        marker="o",
        linewidth=2.5,
        color="#2563EB",
        label="False Positives",
    )

    ax.plot(
        overall["threshold"],
        overall["false_negatives"],
        marker="s",
        linewidth=2.5,
        color="#DC2626",
        label="False Negatives",
    )

    add_threshold_lines(ax, best_threshold)

    ax.set_title("Prediction Errors")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Number of Errors")
    ax.legend(fontsize=9)

    # Recall by dataset source
    ax = axes[1, 0]

    source_colors = {
        "deepset": "#7C3AED",
        "prompt_injection_detection": "#2563EB",
    }

    for source, name in SOURCE_NAMES.items():
        subset = dataframe[
            dataframe["source"] == source
        ].sort_values("threshold")

        ax.plot(
            subset["threshold"],
            subset["recall"],
            marker="o",
            linewidth=2.5,
            color=source_colors[source],
            label=name,
        )

    add_threshold_lines(ax, best_threshold)

    ax.set_title("Recall by Dataset Source")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9)

    # Precision-recall trade-off
    ax = axes[1, 1]

    scatter = ax.scatter(
        overall["recall"],
        overall["precision"],
        c=overall["threshold"],
        cmap="viridis",
        s=100,
        edgecolors="white",
        linewidths=1,
    )

    ax.scatter(
        best_row["recall"],
        best_row["precision"],
        marker="*",
        s=350,
        color="#DC2626",
        edgecolors="black",
        linewidths=0.8,
        label=f"Best F1 ({best_threshold:.2f})",
        zorder=5,
    )

    fig.colorbar(
        scatter,
        ax=ax,
        label="Decision Threshold",
    )

    ax.set_title("Precision-Recall Trade-off")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=9)

    for ax in axes.flat:
        ax.title.set_fontweight("bold")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Decision Threshold Analysis",
        fontsize=22,
        fontweight="bold",
    )

    fig.text(
        0.5,
        0.945,
        "TF-IDF + Logistic Regression | Validation Results",
        ha="center",
        fontsize=13,
        color="#64748B",
    )

    sns.despine()

    fig.tight_layout(
        rect=[0, 0.02, 1, 0.92],
        pad=3,
    )

    output_file = OUTPUT_DIR / "threshold_analysis.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")
    print(f"Best validation threshold: {best_threshold:.2f}")
    print(f"Best validation F1-score: {best_row['f1_score']:.4f}")


if __name__ == "__main__":
    results = load_results()
    plot_threshold_analysis(results)