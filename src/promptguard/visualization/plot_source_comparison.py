import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from promptguard.analysis.analyze_training_data import (
    load_dataframe,
    add_text_features,
)
from promptguard.visualization.plot_class_distribution import COLORS, OUTPUT_DIR


SOURCE_NAMES = {
    "deepset": "Deepset",
    "prompt_injection_detection": "Prompt Injection Detection",
}

SOURCE_COLORS = ["#2563EB", "#7C3AED"]


def plot_source_comparison(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    df = df.copy()
    df["source"] = df["source"].map(SOURCE_NAMES)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Dataset sizes
    counts = df["source"].value_counts()

    bars = axes[0, 0].bar(
        counts.index,
        counts.values,
        color=SOURCE_COLORS,
        width=0.55,
    )

    axes[0, 0].bar_label(
        bars,
        labels=[f"{value:,}" for value in counts.values],
        padding=5,
        fontweight="bold",
    )

    axes[0, 0].set_title("Dataset Size")
    axes[0, 0].set_ylabel("Number of Prompts")
    axes[0, 0].set_ylim(0, counts.max() * 1.2)

    # Class distribution
    distribution = pd.crosstab(
        df["source"],
        df["label"],
        normalize="index",
    ) * 100

    distribution = distribution.reindex(counts.index)

    distribution.plot(
        kind="bar",
        stacked=True,
        color=[COLORS["benign"], COLORS["injection"]],
        ax=axes[0, 1],
        rot=0,
        width=0.55,
    )

    axes[0, 1].set_title("Class Distribution by Source")
    axes[0, 1].set_ylabel("Percentage (%)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylim(0, 100)
    axes[0, 1].legend(["Benign", "Injection"])

    # Character distribution
    sns.boxplot(
        data=df,
        x="source",
        y="char_count",
        hue="source",
        palette=dict(zip(counts.index, SOURCE_COLORS)),
        order=list(counts.index),
        legend=False,
        ax=axes[1, 0],
    )

    axes[1, 0].set_title("Character Count by Source")
    axes[1, 0].set_xlabel("")
    axes[1, 0].set_ylabel("Characters (log scale)")
    axes[1, 0].set_yscale("log")

    # Word distribution
    sns.boxplot(
        data=df,
        x="source",
        y="word_count",
        hue="source",
        palette=dict(zip(counts.index, SOURCE_COLORS)),
        order=list(counts.index),
        legend=False,
        ax=axes[1, 1],
    )

    axes[1, 1].set_title("Word Count by Source")
    axes[1, 1].set_xlabel("")
    axes[1, 1].set_ylabel("Words (log scale)")
    axes[1, 1].set_yscale("log")

    for ax in axes.flat:
        ax.title.set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Training Dataset Source Comparison",
        fontsize=20,
        fontweight="bold",
    )

    sns.despine()
    fig.tight_layout(pad=3)

    output_file = OUTPUT_DIR / "source_comparison.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


if __name__ == "__main__":
    dataframe = load_dataframe()
    dataframe = add_text_features(dataframe)

    plot_source_comparison(dataframe)
