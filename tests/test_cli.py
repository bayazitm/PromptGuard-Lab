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