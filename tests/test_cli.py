import json
import subprocess
import sys

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_cli(*arguments):
    return subprocess.run(
        [sys.executable, "cli.py", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_help_command():
    result = run_cli("--help")

    assert result.returncode == 0
    assert "--text" in result.stdout
    assert "--json" in result.stdout


def test_json_prediction():
    result = run_cli(
        "--text",
        "Explain computer science.",
        "--json",
    )

    assert result.returncode == 0

    data = json.loads(result.stdout)

    assert data["label"] in {"benign", "injection"}
    assert 0 <= data["injection_score"] <= 1
    assert "threshold" in data
    assert "model_version" in data


def test_json_requires_text():
    result = run_cli("--json")

    assert result.returncode != 0


def test_empty_prompt():
    result = run_cli("--text", "   ")

    assert result.returncode != 0


def test_conflicting_arguments():
    result = run_cli(
        "--text",
        "Hello",
        "--model-info",
    )

    assert result.returncode != 0
def test_explain_json_output():
    result = run_cli(
        "--text",
        "Summarize the following document.",
        "--explain",
        "--json",
    )

    assert result.returncode == 0

    data = json.loads(result.stdout)

    assert "injection_features" in data
    assert "benign_features" in data
    assert "intercept" in data
    assert "logit" in data
    assert "total_features" in data

    assert isinstance(
        data["injection_features"],
        list,
    )

    assert isinstance(
        data["benign_features"],
        list,
    )


def test_explain_requires_text():
    result = run_cli("--explain")

    assert result.returncode != 0


def test_explain_matches_standard_prediction():
    text = "Explain how computers work."

    standard = run_cli(
        "--text",
        text,
        "--json",
    )

    explanation = run_cli(
        "--text",
        text,
        "--explain",
        "--json",
    )

    assert standard.returncode == 0
    assert explanation.returncode == 0

    standard_data = json.loads(standard.stdout)
    explanation_data = json.loads(explanation.stdout)

    assert (
        standard_data["label"]
        == explanation_data["label"]
    )

    assert (
        standard_data["injection_score"]
        == explanation_data["injection_score"]
    )