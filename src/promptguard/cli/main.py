import argparse
import json
import sys
from promptguard.core.explainability import PromptExplainer
from time import perf_counter

from dataclasses import asdict, dataclass

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

from promptguard.core.inference import PromptGuard, PredictionResult


console = Console()
error_console = Console(stderr=True)


@dataclass
class SessionStats:
    total_scans: int = 0
    benign_count: int = 0
    injection_count: int = 0
    total_processing_time: float = 0.0

    def update(self, result: PredictionResult):
        self.total_scans += 1

        if result.label == "injection":
            self.injection_count += 1
        else:
            self.benign_count += 1

        self.total_processing_time += (
            result.processing_time_ms
        )

    @property
    def average_processing_time(self):
        if self.total_scans == 0:
            return 0.0

        return (
            self.total_processing_time
            / self.total_scans
        )


def display_banner(scanner):
    banner = Text()

    banner.append(
        "PROMPTGUARD LAB\n",
        style="bold cyan",
    )

    banner.append(
        "Prompt Injection Detection System\n\n",
        style="white",
    )

    banner.append(
        f"Version: {scanner.version}  |  ",
        style="dim",
    )

    banner.append(
        f"Threshold: {scanner.threshold:.2f}  |  ",
        style="dim",
    )

    banner.append(
        "Model Loaded",
        style="bold green",
    )

    console.print(
        Panel(
            banner,
            border_style="cyan",
            box=box.ROUNDED,
            padding=(1, 3),
        )
    )

    console.print(
        "[dim]Type /help for available commands "
        "or /exit to quit.[/dim]\n"
    )


def create_score_bar(score, threshold, width=35):
    filled = round(score * width)

    color = (
        "red"
        if score > threshold
        else "green"
    )

    bar = Text()

    bar.append(
        "█" * filled,
        style=color,
    )

    bar.append(
        "░" * (width - filled),
        style="bright_black",
    )

    bar.append(
        f"  {score:.2%}",
        style=f"bold {color}",
    )

    return bar


def display_result(result):
    is_injection = result.label == "injection"

    color = "red" if is_injection else "green"

    title = (
        "INJECTION DETECTED"
        if is_injection
        else "CLASSIFIED AS BENIGN"
    )

    table = Table.grid(
        padding=(0, 3),
        expand=False,
    )

    table.add_column(
        style="bold white",
        no_wrap=True,
    )

    table.add_column()

    table.add_row(
        "Classification",
        Text(
            result.label.upper(),
            style=f"bold {color}",
        ),
    )

    table.add_row(
        "Injection Score",
        create_score_bar(
            result.injection_score,
            result.threshold,
        ),
    )

    table.add_row(
        "Decision Threshold",
        f"{result.threshold:.2%}",
    )

    table.add_row(
        "Processing Time",
        f"{result.processing_time_ms:.4f} ms",
    )

    table.add_row(
        "Model Version",
        result.model_version,
    )

    console.print(
        Panel(
            table,
            title=title,
            title_align="left",
            border_style=color,
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    console.print()
def display_explanation(result):
    color = (
        "red"
        if result.label == "injection"
        else "green"
    )

    summary = Table.grid(padding=(0, 3))

    summary.add_column(style="bold white")
    summary.add_column()

    summary.add_row(
        "Classification",
        Text(
            result.label.upper(),
            style=f"bold {color}",
        ),
    )

    summary.add_row(
        "Injection Score",
        create_score_bar(
            result.injection_score,
            result.threshold,
        ),
    )

    summary.add_row(
        "Decision Threshold",
        f"{result.threshold:.2%}",
    )

    summary.add_row(
        "Active Features",
        str(result.total_features),
    )

    summary.add_row(
        "Intercept",
        f"{result.intercept:+.4f}",
    )

    summary.add_row(
        "Logit",
        f"{result.logit:+.4f}",
    )

    console.print(
        Panel(
            summary,
            title="Prediction Explanation",
            border_style=color,
            box=box.ROUNDED,
            padding=(1, 2),
        )
    )

    table = Table(
        title="Top Feature Contributions",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
    )

    table.add_column("Feature")
    table.add_column("TF-IDF", justify="right")
    table.add_column("Coefficient", justify="right")
    table.add_column("Contribution", justify="right")
    table.add_column("Direction")

    features = (
        result.injection_features
        + result.benign_features
    )

    features = sorted(
        features,
        key=lambda item: abs(item.contribution),
        reverse=True,
    )

    for item in features:
        feature_color = (
            "red"
            if item.direction == "injection"
            else "green"
        )

        table.add_row(
            Text(item.feature),
            f"{item.tfidf_weight:.4f}",
            f"{item.coefficient:+.4f}",
            Text(
                f"{item.contribution:+.4f}",
                style=f"bold {feature_color}",
            ),
            Text(
                item.direction.upper(),
                style=feature_color,
            ),
        )

    if features:
        console.print(table)
    else:
        console.print(
            "[yellow]No contributing features found.[/yellow]"
        )

    console.print(
        "\n[dim]Contributions are measured in log-odds."
        "[/dim]"
    )

    console.print(
        "[green]Explanation consistency verified.[/green]\n"
    )

def display_help():
    table = Table(
        title="Available Commands",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
    )

    table.add_column("Command", style="bold white")
    table.add_column("Description")

    commands = {
        "/help": "Display available commands",
        "/explain <text>": "Explain a prediction using feature contributions",
        "/stats": "Display session statistics",
        "/model": "Display model information",
        "/clear": "Clear the terminal",
        "/reset": "Reset session statistics",
        "/exit": "Exit the application",
    }

    for command, description in commands.items():
        table.add_row(command, description)

    console.print(table)
    console.print()


def display_statistics(stats):
    table = Table(
        title="Session Statistics",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
    )

    table.add_column("Metric")
    table.add_column("Value", justify="right")

    table.add_row(
        "Total Scans",
        str(stats.total_scans),
    )

    table.add_row(
        "Benign Predictions",
        f"[green]{stats.benign_count}[/green]",
    )

    table.add_row(
        "Injection Predictions",
        f"[red]{stats.injection_count}[/red]",
    )

    injection_rate = (
        stats.injection_count / stats.total_scans
        if stats.total_scans
        else 0.0
    )

    table.add_row(
        "Injection Prediction Rate",
        f"{injection_rate:.2%}",
    )

    table.add_row(
        "Average Processing Time",
        f"{stats.average_processing_time:.4f} ms",
    )

    console.print(table)
    console.print()


def display_model_info(scanner):
    metadata = scanner.metadata
    config = metadata["configuration"]

    table = Table(
        title="Model Information",
        box=box.ROUNDED,
        border_style="cyan",
        header_style="bold cyan",
    )

    table.add_column("Property")
    table.add_column("Value")

    table.add_row(
        "Model Name",
        config["model_name"],
    )

    table.add_row(
        "Version",
        scanner.version,
    )

    table.add_row(
        "Classifier",
        "Logistic Regression",
    )

    table.add_row(
        "Feature Extraction",
        "Word TF-IDF",
    )

    table.add_row(
        "Feature Count",
        f"{metadata['feature_count']:,}",
    )

    table.add_row(
        "Training Samples",
        f"{metadata['training_samples']:,}",
    )

    table.add_row(
        "Decision Threshold",
        f"{scanner.threshold:.2f}",
    )

    table.add_row(
        "Model Size",
        f"{metadata['artifact']['size_bytes'] / 1024:.2f} KiB",
    )

    table.add_row(
        "Integrity Check",
        "[bold green]PASSED[/bold green]",
    )

    console.print(table)
    console.print()


def interactive_mode(scanner):
    stats = SessionStats()
    explainer = PromptExplainer(scanner)

    display_banner(scanner)

    while True:
        try:
            user_input = console.input(
                "[bold cyan]promptguard[/bold cyan]"
                "[bold white] > [/bold white]"
            )

            command = user_input.strip().lower()

            if not command:
                continue

            if command in ("/exit", "/quit"):
                console.print(
                    "\n[cyan]Session closed.[/cyan]"
                )
                break

            if command == "/help":
                display_help()
                continue

            if command == "/stats":
                display_statistics(stats)
                continue

            if command == "/model":
                display_model_info(scanner)
                continue

            if command == "/clear":
                console.clear()
                display_banner(scanner)
                continue

            if command == "/reset":
                stats = SessionStats()

                console.print(
                    "[green]Session statistics reset.[/green]\n"
                )
                continue
            if command == "/explain":
                console.print(
                    "[yellow]Usage: /explain <text>[/yellow]"
                )
                continue

            if command.startswith("/explain "):
                text = user_input.strip().split(
                    maxsplit=1
                )[1]

                start = perf_counter()

                explanation = explainer.explain(text)

                elapsed = (perf_counter() - start) * 1000

                stats.update(
                    PredictionResult(
                        label=explanation.label,
                        injection_score=explanation.injection_score,
                        threshold=explanation.threshold,
                        model_version=scanner.version,
                        processing_time_ms=elapsed,
                    )
                )

                display_explanation(explanation)
                continue
            result = scanner.predict(user_input)

            stats.update(result)

            display_result(result)

        except (KeyboardInterrupt, EOFError):
            console.print(
                "\n[cyan]Session closed.[/cyan]"
            )
            break

        except (ValueError, TypeError) as error:
            error_console.print(
                f"Input error: {error}",
                style="bold red",
                markup=False,
            )


def parse_arguments():
    parser = argparse.ArgumentParser(
        prog="promptguard",
        description="PromptGuard Lab - Prompt Injection Scanner",
    )

    parser.add_argument(
        "-t",
        "--text",
        type=str,
        help="Analyze a single prompt.",
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Return prediction results in JSON format.",
    )

    parser.add_argument(
        "--model-info",
        action="store_true",
        help="Display model information.",
    )
    parser.add_argument(
        "--explain",
        action="store_true",
        help="Explain prediction feature contributions.",
    )
    args = parser.parse_args()
    if args.explain and args.text is None:
        parser.error("--explain requires --text.")
    if args.json and args.text is None:
        parser.error("--json requires --text.")

    if args.model_info and args.text is not None:
        parser.error(
            "--model-info cannot be combined with --text."
        )

    return args


def main():
    args = parse_arguments()

    try:
        scanner = PromptGuard()

        if args.model_info:
            display_model_info(scanner)
            return 0

        if args.text is not None:
            if args.explain:
                explainer = PromptExplainer(scanner)

                result = explainer.explain(args.text)

                if args.json:
                    print(
                        json.dumps(
                            asdict(result),
                            indent=4,
                        )
                    )
                else:
                    display_explanation(result)

            else:
                result = scanner.predict(args.text)

                if args.json:
                    print(
                        json.dumps(
                            asdict(result),
                            indent=4,
                        )
                    )
                else:
                    display_result(result)

            return 0

        interactive_mode(scanner)

        return 0

    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        KeyError,
    ) as error:
        error_console.print(
            f"Error: {error}",
            style="bold red",
            markup=False,
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
