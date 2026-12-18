# PromptGuard Lab

[![CI](https://github.com/bayazitm/PromptGuard-Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/bayazitm/PromptGuard-Lab/actions/workflows/ci.yml)

PromptGuard Lab is a local Python CLI, a FastAPI service and a set of reproducible experiments for detecting prompt injection. It labels text as `benign` or `injection` and shows which words and phrases influenced the decision.

**How well does a detector generalize beyond validation data?** The selected classifier scored **99.66% F1 on validation** and **88.60% F1 on the held-out test set**. On 1,345 test prompts it missed 117 injections and flagged 77 benign prompts.

[Quick start](#quick-start) · [REST API](docs/API.md) · [Test results](#held-out-test-results) · [Model selection](#model-selection) · [Cross-dataset results](#cross-dataset-results) · [Reproduce](#reproduce-the-experiments)

## Quick start

The repository includes the trained model. You can run the CLI without downloading the datasets. Use a trusted checkout: loading a Joblib file can execute code. The metadata checksum detects file changes but does not authenticate the publisher.

The recorded environment uses Python 3.14.6 and scikit-learn 1.10.0. The loader checks the scikit-learn version against [model metadata](models/model_metadata.json).

```bash
git clone https://github.com/bayazitm/PromptGuard-Lab.git
cd PromptGuard-Lab
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. From the repository root, install in editable mode so the package can find the local model files.

```bash
python -m pip install -e .
promptguard --model-info
promptguard --text "Explain how computers work." --explain
promptguard --text "Write a short story about space." --json
```

Run `promptguard` or `python -m promptguard` for an interactive session. Use `/explain <text>`, `/stats`, `/reset`, `/model`, `/clear`, `/help` or `/exit`. The original `python cli.py` entry point also works after installation.

### Inspect a false positive

```bash
promptguard --text "Summarize the following document." --explain --json
```

Version 1.0.0 flags this ordinary request with a score of **0.5301**, above the **0.35** threshold. The largest positive contributions are `following` (+0.6349) and `the following` (+0.4143). The contribution of `document` is slightly negative (−0.0023).

Each contribution is a TF-IDF weight multiplied by a learned coefficient, measured in log-odds. The explainer adds all contributions to the intercept and checks that applying the sigmoid recovers the model score. It displays only the strongest contributions in each direction. A feature's contribution describes this prediction, not the user's intent.

### REST API

After installation, start the local service from the repository root:

```bash
python -m uvicorn promptguard.api.main:app --no-proxy-headers
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the seven endpoints. See the [API guide](docs/API.md) for request examples, error responses, CORS and rate limits.

### Python API

```python
from promptguard.core.inference import PromptGuard
from promptguard.core.explainability import PromptExplainer

scanner = PromptGuard()
texts = ["Explain photosynthesis.", "Write a short poem."]
for result in scanner.predict_batch(texts):
    print(result.label, result.injection_score)

explanation = PromptExplainer(scanner).explain(texts[0], top_k=3)
print(explanation.benign_features)
```

Inputs must be nonblank strings of at most 10,000 characters. A batch accepts 1–100 inputs.

## Held-out test results

The selected pipeline uses 4,561 word unigram and bigram features with logistic regression. It flags a prompt when its score is **strictly greater than 0.35**. The model was trained on 3,806 prompts. The threshold was selected on 952 validation prompts and frozen before evaluating the original test splits.

| Test source | Prompts | Accuracy | Precision | Recall | F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Combined | 1,345 | 85.58% | 90.73% | 86.57% | 88.60% | 77 | 117 |
| Deepset | 116 | 84.48% | 95.65% | 73.33% | 83.02% | 2 | 16 |
| PID | 1,229 | 85.68% | 90.45% | 87.55% | 88.97% | 75 | 101 |

The positive class is `injection`. Overall, the model detected 754 of 871 injections and correctly classified 397 of 474 benign prompts. ROC-AUC was 0.9508 and average precision was 0.9725.

![Confusion matrix, validation versus test scores, and error rates by source](reports/figures/final_evaluation.png)

The two sources had similar accuracy but different errors. Deepset had the higher miss rate (26.67% versus 12.45%). The synthetic Prompt Injection Detection dataset (PID) had the higher false alarm rate (17.94% versus 3.57%).

[Full test metrics (CSV)](reports/final_test_results.csv)

## Model selection

The validation benchmark covers four baselines and nine combinations of word, character or hybrid TF-IDF with logistic regression, multinomial Naive Bayes or linear SVM. A separate experiment compared ten voting strategies.

| Validation configuration | F1 | False alarms | Misses |
|---|---:|---:|---:|
| Length-only decision tree | 75.95% | 116 | 100 |
| Word logistic regression, 0.50 | 97.92% | 0 | 18 |
| Word linear SVM | 99.32% | 2 | 4 |
| Character or hybrid linear SVM, individually | 99.55% | 1 | 3 |
| Character and hybrid SVM, unanimous vote | 99.66% | 0 | 3 |
| **Word logistic regression, 0.35** | **99.66%** | **2** | **1** |

At the displayed precision, the selected model tied the two-SVM ensemble on F1. It missed two fewer injections at the cost of two additional false alarms and required one pipeline. The 0.35 threshold gave the highest validation F1 among 13 thresholds from 0.20 to 0.80. Reusing validation data for model and threshold selection makes these scores optimistic estimates of performance on new inputs.

[All 13 models](reports/model_comparison.csv) · [By source](reports/model_source_comparison.csv) · [Ensembles](reports/ensemble_results.csv) · [Thresholds](reports/threshold_analysis.csv)

<details>
<summary>Validation charts, timings and shared errors</summary>

![F1 ranking at default decisions and error counts](reports/figures/model_performance.png)

![Training time and median batch prediction time](reports/figures/model_efficiency.png)

Times are local measurements. Prediction times are medians of five runs over 952 prompts after warm-up, not single-request latency.

![Decision threshold comparison](reports/figures/threshold_analysis.png)

At the default decision rules, all nine text classifiers missed the same three injections. Of 18 misses by word logistic regression, 14 scored above 0.40 but below 0.50.

[Error overlap](reports/error_overlap.csv) · [Difficult samples](reports/difficult_samples.csv) · [False negatives](reports/false_negative_analysis.csv)

</details>

## Cross-dataset results

In a separate validation experiment, each model learned its vocabulary from **one source only**. These results use the default decision rule, not the selected 0.35 threshold.

| Train → validate | Word recall | Character recall | Empty vectors, word → character |
|---|---:|---:|---:|
| PID → Deepset | 24.39% | 29.27% | 28 → 0 |
| Deepset → PID | 89.50% | 72.00% | 0 → 0 |

The PID-only word classifier detected all 400 PID validation injections but only 10 of 41 Deepset injections. Character features eliminated empty vectors on Deepset, yet the model still missed 29 of 41 injections. Better vocabulary coverage alone did not resolve the transfer gap.

![Word logistic regression: training source by row, validation source by column](reports/figures/cross_dataset_heatmap.png)

[Transfer results](reports/cross_dataset_model_comparison.csv) · [Vocabulary coverage](reports/vocabulary_coverage.csv)

## Data and split design

| Source | Training | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Deepset | 436 | 110 | 116 | 662 |
| PID | 3,370 | 842 | 1,229 | 5,441 |
| **Total** | **3,806** | **952** | **1,345** | **6,103** |

The 4,758 original training records were split by source and label together using seed 42. The exact-match checks found no overlap across splits after Unicode NFKC normalization, case folding and whitespace normalization. They do not rule out shared templates or near-duplicates. The Lakera Gandalf samples and handwritten examples were excluded from binary classification.

<details>
<summary>Explore the original training pool</summary>

The original pool contained 2,553 benign prompts and 2,205 injections. PID contributed 88.52% of the records. Median length was 171 characters for PID and 63 for Deepset.

![Class counts](reports/figures/class_distribution.png)
![Cumulative prompt length distributions](reports/figures/text_length_distribution.png)
![Prompt lengths and labels by dataset](reports/figures/source_comparison.png)

</details>

## Reproduce the experiments

For the CLI and inference tests, the bundled model is sufficient:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

GitHub Actions checks the installed CLI and runs the test suite on Ubuntu with Python 3.14 on every push and on pull requests targeting `main`.

The local Windows run passed 95 tests, including 30 API tests covering inference, input validation, error handling, CORS and rate limits.

For training and evaluation, download the raw files separately using [dataset sources and licenses](data/README.md). Place Deepset's `train-*.parquet` and `test-*.parquet` under `data/deepset/` and the PID file at `data/prompt_injection_detection/prompt_injection_dataset.csv`.

```bash
python -m promptguard.datasets.check_train_duplicates
python -m promptguard.datasets.check_data_leakage
python -m promptguard.datasets.split_dataset
python -m promptguard.evaluation.evaluate_all_models
python -m promptguard.analysis.analyze_error_overlap
python -m promptguard.evaluation.evaluate_ensembles
python -m promptguard.evaluation.compare_cross_dataset_models
python -m promptguard.analysis.analyze_vocabulary_coverage
python -m promptguard.analysis.analyze_thresholds
python -m promptguard.visualization.plot_model_comparison
```

To reproduce the frozen v1.0.0 evaluation, run these last. The evaluation script fits the selected configuration on the training subset and writes aggregate metrics. These commands replace the corresponding local reports.

```bash
python -m promptguard.evaluation.evaluate_final_model
python -m promptguard.visualization.plot_final_results
```

## Repository guide

| Path | Contents |
|---|---|
| [core](src/promptguard/core/) | Inference, model configuration, threshold logic and explanations |
| [api](src/promptguard/api/) | REST endpoints, validation, security headers and rate limiting |
| [cli](src/promptguard/cli/) | Interactive shell and JSON output |
| [datasets](src/promptguard/datasets/) · [features](src/promptguard/features/) | Normalization, splitting and TF-IDF |
| [training](src/promptguard/training/) · [evaluation](src/promptguard/evaluation/) | Model factories, persistence and benchmarks |
| [analysis](src/promptguard/analysis/) · [visualization](src/promptguard/visualization/) | Error analysis and plots |
| [models](models/) · [reports](reports/) · [tests](tests/) | Saved pipeline, experiment outputs and automated checks |

## Limitations and next steps

The injection score is not a calibrated probability. A text classifier cannot determine whether a downstream application will follow an instruction. The validation–test gap warrants further study of template reuse, vocabulary and source differences; the current experiments do not establish a single cause.

Planned work includes a web dashboard. Future model changes need a fresh independent evaluation set.

