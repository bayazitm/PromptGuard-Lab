import matplotlib.pyplot as plt
import seaborn as sns

from promptguard.analysis.analyze_training_data import (
    load_dataframe,
    add_text_features,
)
from promptguard.visualization.plot_class_distribution import COLORS, OUTPUT_DIR


def plot_text_lengths(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    features = [
        ("char_count", "Character Count Distribution", "Characters"),
        ("word_count", "Word Count Distribution", "Words"),
    ]

    for ax, (column, title, xlabel) in zip(axes, features):
        for label, color in COLORS.items():
            subset = df[df["label"] == label]

            sns.ecdfplot(
                data=subset,
                x=column,
                color=color,
                linewidth=2.5,
                label=label.capitalize(),
                ax=ax,
            )

        ax.set_xscale("log")
        ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
        ax.set_xlabel(f"{xlabel} (log scale)", fontsize=11)
        ax.set_ylabel("Cumulative Proportion", fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Prompt Length Analysis by Class",
        fontsize=18,
        fontweight="bold",
    )

    sns.despine()
    fig.tight_layout()

    output_file = OUTPUT_DIR / "text_length_distribution.png"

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

    plot_text_lengths(dataframe)
