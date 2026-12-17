import matplotlib.pyplot as plt
import seaborn as sns

from promptguard.analysis.analyze_training_data import load_dataframe

from promptguard.paths import REPORTS_DIR


OUTPUT_DIR = REPORTS_DIR / "figures"

COLORS = {
    "benign": "#2563EB",
    "injection": "#DC2626",
}


def plot_class_distribution(df):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    counts = df["label"].value_counts().reindex(
        ["benign", "injection"], fill_value=0
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        ["Benign", "Injection"],
        counts.values,
        color=list(COLORS.values()),
        width=0.55,
    )

    for bar, count in zip(bars, counts.values):
        percentage = count / len(df) * 100

        ax.annotate(
            f"{count:,} ({percentage:.2f}%)",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
            ),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title(
        "Training Dataset Class Distribution",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )

    ax.set_ylabel("Number of Prompts", fontsize=12)
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="x", visible=False)

    sns.despine()

    fig.tight_layout()

    output_file = OUTPUT_DIR / "class_distribution.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Figure saved to: {output_file}")


if __name__ == "__main__":
    dataframe = load_dataframe()
    plot_class_distribution(dataframe)
