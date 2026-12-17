# PromptGuard Lab

How well does a prompt injection detector work when the prompts come from a different source?

A word-based TF-IDF classifier trained on the Prompt Injection Detection dataset (PID) detected **400 of 400 injections on PID** but only **10 of 41 on Deepset** at the same decision threshold. This project studies why aggregate scores can hide those differences.

**Status:** Model comparison and error analysis. All model scores below come from validation data. The original 1,345 test records remain reserved for final evaluation.

[Results](#validation-results) · [Cross-dataset experiments](#cross-dataset-experiments) · [Thresholds](#decision-thresholds) · [Installation](#installation) · [Usage](#usage)

## Experimental design

The task is to classify a prompt as `benign` or `injection`. The positive class for precision, recall and F1 is `injection`. The classifier sees text only; source labels are used for splitting and reporting.

The original training pool was split 80:20 with seed 42, stratified by source and class together. No normalized text was shared between the resulting subsets.

| Source | Model training | Validation | Reserved test |
|---|---:|---:|---:|
| Deepset | 436 | 110 | 116 |
| PID | 3,370 | 842 | 1,229 |
| **Total** | **3,806** | **952** | **1,345** |

The TF-IDF pipeline learns its vocabulary and IDF weights from each experiment's training rows only. It uses lowercase word unigrams and bigrams, sublinear term frequency, L2 normalization and document frequency limits of 2 documents and 95%. On the combined training subset, it retained **1,487 unigrams and 3,074 bigrams**. Three training prompts and no validation prompts produced empty vectors.

## Validation results

All models in this table use the same 952 validation examples: 511 benign prompts and 441 injections. The text classifier uses its default decision threshold of 0.50.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Most frequent class | 53.68% | 0.00% | 0.00% | 0.00% |
| Stratified random predictions | 51.16% | 47.25% | 46.71% | 46.98% |
| Lengths + logistic regression | 57.67% | 53.63% | 63.72% | 58.24% |
| Lengths + decision tree | 77.31% | 74.62% | 77.32% | 75.95% |
| **Word TF-IDF + logistic regression** | **98.11%** | **100.00%** | **95.92%** | **97.92%** |

The most frequent classifier never predicted an injection, so its undefined precision is reported as zero. The decision tree used only character and word counts. Its performance shows that length alone carries information about the labels in this sample.

### Where the combined model failed

The text model detected 423 of 441 injections with no false alarms. **All 18 misses came from Deepset.** Recall was 23/41 (56.10%) on Deepset and 400/400 (100%) on PID.

None of the missed prompts had an empty feature vector. Fourteen of the 18 received scores above 0.40 but below 0.50, motivating a threshold comparison.

[False negative analysis (CSV)](reports/false_negative_analysis.csv)

## Cross-dataset experiments

Here each model was trained on **one source only** and evaluated on both validation subsets at 0.50. Each row pair uses a vocabulary learned from that training source.

| Train → validate | Accuracy | Precision | Recall | F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|---:|
| Deepset → Deepset | 89.09% | 100.00% | 70.73% | 82.86% | 0 | 12 |
| Deepset → PID | 70.90% | 63.81% | 89.50% | 74.51% | 203 | 42 |
| PID → Deepset | 71.82% | 100.00% | 24.39% | 39.22% | 0 | 31 |
| PID → PID | 100.00% | 100.00% | 100.00% | 100.00% | 0 | 0 |

![Validation metrics by training source (rows) and validation source (columns)](reports/figures/cross_dataset_heatmap.png)

The direction of transfer matters. The Deepset model flagged 203 of 442 benign PID prompts. In the reverse direction, the PID model missed 31 of 41 injections. Its vocabulary produced empty vectors for 28 of 110 Deepset prompts; the aggregate counts do not establish how many of those were missed injections.

[Cross-dataset results (CSV)](reports/cross_dataset_results.csv)

## Decision thresholds

For the **combined model**, a prompt is flagged when its injection score exceeds the threshold. Of 13 thresholds evaluated from 0.20 to 0.80, **0.35 gave the highest validation F1**.

| Threshold | Precision | Recall | F1 | False alarms | Misses |
|---|---:|---:|---:|---:|---:|
| 0.25 | 94.84% | 100.00% | 97.35% | 24 | 0 |
| **0.35** | **99.55%** | **99.77%** | **99.66%** | **2** | **1** |
| 0.40 | 99.77% | 99.09% | 99.43% | 1 | 4 |
| 0.50 | 100.00% | 95.92% | 97.92% | 0 | 18 |

Lowering the threshold from 0.50 to 0.35 detected 17 additional injections at the cost of two false alarms. Deepset recall rose from 23/41 to 40/41. This comparison uses the same data that guided threshold selection, so it is not an independent performance estimate.

![Validation scores, error counts, recall by source and precision versus recall across thresholds](reports/figures/threshold_analysis.png)

[All thresholds by source (CSV)](reports/threshold_analysis.csv)

## Datasets

The project currently investigates three publicly available datasets.

| Dataset | Training | Testing | Total |
|---|---:|---:|---:|
| Deepset Prompt Injections | 546 | 116 | 662 |
| Prompt Injection Detection | 4,212 | 1,229 | 5,441 |
| **Total** | **4,758** | **1,345** | **6,103** |

The Lakera Gandalf Summarization dataset is maintained separately
for future experiments because it does not directly provide binary
classification labels.

Dataset sources, licensing information, and additional documentation
are available in [data/README.md](data/README.md).

Raw dataset files are excluded from version control.

## Data Quality

Before model development, the datasets were inspected for missing
values, duplicate records, conflicting labels, and potential data
leakage between training and testing splits.

| Quality Check | Result |
|---|---:|
| Missing values in training records | 0 |
| Unique normalized training texts | 4,758 |
| Duplicate training text groups | 0 |
| Conflicting training label groups | 0 |
| Exact train-test text overlaps | 0 |
| Cross-source train-test overlaps | 0 |

Text comparison uses Unicode NFKC normalization, case folding,
and whitespace normalization.

These checks identify exact normalized matches. Semantic similarity,
near-duplicates, and shared generation templates have not yet been
evaluated.

## Exploratory Data Analysis

The three plots below describe the original 4,758 training records before the validation split.

### Class Distribution

The training dataset contains 4,758 labeled prompts across two classes.

| Class | Records | Percentage |
|---|---:|---:|
| Benign | 2,553 | 53.66% |
| Injection | 2,205 | 46.34% |

![Training Dataset Class Distribution](reports/figures/class_distribution.png)

The combined training dataset is relatively balanced, with a
7.32 percentage point difference between the two classes.

### Prompt Length Analysis

Prompt lengths were analyzed using character counts and
whitespace-separated word counts.

| Metric | Benign | Injection |
|---|---:|---:|
| Mean character count | 116.75 | 159.48 |
| Median character count | 157 | 179 |
| Maximum character count | 308 | 4,545 |
| Mean word count | 20.56 | 27.37 |
| Median word count | 27 | 30 |
| Maximum word count | 47 | 783 |

![Prompt Length Analysis](reports/figures/text_length_distribution.png)

Empirical cumulative distribution functions (ECDFs) are used
to compare prompt length distributions across both classes.

Injection prompts contain approximately 36.6% more characters
on average than benign prompts.

This difference introduces a potential risk of shortcut learning,
where a classifier may rely on input length rather than meaningful
linguistic patterns.

### Dataset Source Comparison

![Dataset Source Comparison](reports/figures/source_comparison.png)

| Metric | Deepset | Prompt Injection Detection |
|---|---:|---:|
| Training records | 546 | 4,212 |
| Training dataset share | 11.48% | 88.52% |
| Median character count | 63 | 171 |
| Median word count | 10 | 29 |
| Maximum character count | 4,545 | 223 |

The two sources exhibit substantial differences in prompt length,
class distribution, and sample size.

The Prompt Injection Detection dataset accounts for approximately
88.52% of all training records, introducing a potential source bias
that should be considered during model evaluation.

## Project structure

Python modules live under `src/promptguard/`. Use an editable install from the repository root so the CLI can access the local model and reports. The original `python cli.py` entry point remains available after installation.

| Path | Purpose |
|---|---|
| `data/` | Dataset documentation and example prompts |
| `records.py`, `load_training_data.py` | Shared record schema and training loaders |
| `inspect_*.py`, `check_*.py` | Schema, duplicate and split checks |
| `split_dataset.py`, `tfidf_features.py` | Reproducible split and word features |
| `train_*.py` | Baselines and logistic regression |
| `evaluate_by_source.py`, `cross_dataset_evaluation.py` | Source-specific and transfer experiments |
| `analyze_*.py`, `plot_*.py` | Dataset statistics, error analysis and visualizations |
| `reports/` | CSV results and figures |

## Installation

The project uses Python, NumPy, pandas, PyArrow, scikit-learn, Matplotlib and seaborn.

Clone the repository:

```bash
git clone https://github.com/bayazitm/PromptGuard-Lab.git
cd PromptGuard-Lab
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -e .
python -m promptguard --help
```

Download the external datasets and place them in the appropriate
directories as described in [data/README.md](data/README.md).

## Usage

### Inspect datasets

```bash
python -m promptguard.datasets.inspect_datasets
python -m promptguard.datasets.inspect_train_schema
```

### Load training data

```bash
python -m promptguard.datasets.load_training_data
```

### Perform data quality checks

```bash
python -m promptguard.datasets.check_train_duplicates
python -m promptguard.datasets.check_data_leakage
```

### Run exploratory data analysis

```bash
python -m promptguard.analysis.analyze_training_data
```

### Generate visualizations

```bash
python -m promptguard.visualization.plot_class_distribution
python -m promptguard.visualization.plot_text_lengths
python -m promptguard.visualization.plot_source_comparison
```

Generated figures are saved in `reports/figures/`.

### Train and compare models

Run from the repository root with the virtual environment active. Training scripts recreate the split in memory.

```bash
python -m promptguard.datasets.split_dataset
python -m promptguard.training.train_dummy_baseline
python -m promptguard.training.train_length_baseline
python -m promptguard.features.tfidf_features
python -m promptguard.training.train_logistic_regression
python -m promptguard.evaluation.evaluate_by_source
```

### Reproduce the research reports

Run the analysis scripts before the plots that read their CSV files.

```bash
python -m promptguard.evaluation.cross_dataset_evaluation
python -m promptguard.visualization.plot_cross_dataset_heatmap
python -m promptguard.analysis.analyze_false_negatives
python -m promptguard.analysis.analyze_thresholds
python -m promptguard.visualization.plot_threshold_analysis
```

## Limitations

Deepset contributes only 41 validation injections, so each individual miss changes its recall by about 2.44 percentage points. The sources also differ in size and writing style. These experiments do not isolate the cause of the transfer gap.

The scores have not been calibrated as real-world probabilities. A text label cannot establish whether an LLM will follow a particular instruction.

## Roadmap

- [x] Inspect datasets, check exact overlap and create stratified splits.
- [x] Compare dummy, length and word-based classifiers.
- [x] Measure cross-source performance and analyze missed injections.
- [x] Compare decision thresholds on validation data.
- [ ] Measure vocabulary coverage by source and class.
- [ ] Compare character and hybrid TF-IDF features, Naive Bayes and linear SVM.
- [ ] Freeze the model and threshold before evaluating the original test splits.
- [ ] Add automated tests, model persistence, an API and a dashboard.
