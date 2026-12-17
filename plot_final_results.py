from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


REPORTS_DIR = Path(__file__).resolve().parent / "reports"
OUTPUT_DIR = REPORTS_DIR / "figures"

TEST_FILE = REPORTS_DIR / "final_test_results.csv"
VALIDATION_FILE = REPORTS_DIR / "threshold_analysis.csv"


def load_results():
    test_results = pd.read_csv(TEST_FILE)
    validation_results = pd.read_csv(VALIDATION_FILE)

    overall = test_results[
        test_results["source"] == "overall"
    ].iloc[0]

    validation = validation_results[
        (validation_results["source"] == "overall")
        & np.isclose(
            validation_results["threshold"],
            overall["threshold"],
        )
    ]

    if len(validation) != 1:
        raise ValueError(
            "Expected exactly one validation result."
        )

    return test_results, overall, validation.iloc[0]


def plot_confusion_matrix(ax, results):
    matrix = np.array([
        [
            results["true_negatives"],
            results["false_positives"],
        ],
        [
            results["false_negatives"],
            results["true_positives"],
        ],
    ], dtype=int)

    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        linewidths=2,
        linecolor="white",
        cbar=False,
        annot_kws={
            "fontsize": 18,
            "fontweight": "bold",
        },
        xticklabels=["Benign", "Injection"],
        yticklabels=["Benign", "Injection"],
        ax=ax,
    )

    ax.set_title(
        "Final Test Confusion Matrix",
        fontweight="bold",
        pad=15,
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")
    ax.tick_params(axis="y", rotation=0)


def plot_metric_comparison(
    ax,
    first,
    second,
    first_name,
    second_name,
    title,
):
    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
    ]

    names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
    ]

    positions = np.arange(len(metrics))
    width = 0.36

    first_values = [
        first[metric] for metric in metrics
    ]

    second_values = [
        second[metric] for metric in metrics
    ]

    first_bars = ax.bar(
        positions - width / 2,
        first_values,
        width,
        color="#2563EB",
        label=first_name,
    )

    second_bars = ax.bar(
        positions + width / 2,
        second_values,
        width,
        color="#059669",
        label=second_name,
    )

    for bars in [first_bars, second_bars]:
        ax.bar_label(
            bars,
            labels=[
                f"{bar.get_height():.1%}"
                for bar in bars
            ],
            padding=4,
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.20)
    ax.set_ylabel("Score")

    ax.set_title(
        title,
        fontweight="bold",
        pad=15,
    )

    ax.legend(
        loc="upper center",
        ncol=2,
    )

    ax.grid(axis="x", visible=False)


def plot_error_rates(ax, results):
    sources = [
        "overall",
        "deepset",
        "prompt_injection_detection",
    ]

    names = [
        "Overall",
        "Deepset",
        "PID",
    ]

    results = results.set_index("source").loc[sources]

    positions = np.arange(len(sources))
    width = 0.36

    fp_bars = ax.bar(
        positions - width / 2,
        results["false_positive_rate"],
        width,
        label="False Positive Rate",
        color="#EAB308",
    )

    fn_bars = ax.bar(
        positions + width / 2,
        results["false_negative_rate"],
        width,
        label="False Negative Rate",
        color="#DC2626",
    )

    for bars in [fp_bars, fn_bars]:
        ax.bar_label(
            bars,
            labels=[
                f"{bar.get_height():.2%}"
                for bar in bars
            ],
            padding=5,
            fontsize=10,
            fontweight="bold",
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(names)

    maximum = results[
        ["false_positive_rate", "false_negative_rate"]
    ].max().max()

    ax.set_ylim(0, maximum * 1.4)

    ax.set_ylabel("Error Rate")

    ax.set_title(
        "Classification Error Rates",
        fontweight="bold",
        pad=15,
    )

    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)


def main():
    sns.set_theme(style="whitegrid")

    test_results, overall, validation = load_results()

    deepset = test_results[
        test_results["source"] == "deepset"
    ].iloc[0]

    pid = test_results[
        test_results["source"]
        == "prompt_injection_detection"
    ].iloc[0]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 12),
    )

    plot_confusion_matrix(
        axes[0, 0],
        overall,
    )

    plot_metric_comparison(
        axes[0, 1],
        validation,
        overall,
        "Validation",
        "Test",
        "Validation vs. Test Performance",
    )

    plot_metric_comparison(
        axes[1, 0],
        deepset,
        pid,
        "Deepset",
        "PID",
        "Test Performance by Dataset",
    )

    plot_error_rates(
        axes[1, 1],
        test_results,
    )

    fig.suptitle(
        "PromptGuard Lab - Final Model Evaluation",
        fontsize=21,
        fontweight="bold",
        y=0.99,
    )

    fig.text(
        0.5,
        0.935,
        (
            "Word TF-IDF + Logistic Regression"
            f" | Threshold: {overall['threshold']:.2f}"
            f" | Test Samples: {int(overall['samples']):,}"
        ),
        ha="center",
        fontsize=13,
        color="#64748B",
    )

    fig.tight_layout(
        rect=[0, 0.02, 1, 0.91],
        pad=3,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = OUTPUT_DIR / "final_evaluation.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


if __name__ == "__main__":
    main()