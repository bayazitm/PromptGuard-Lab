# PromptGuard Lab

A Python-based research project focused on prompt injection detection,
dataset analysis, and the evaluation of machine learning approaches
for identifying malicious instructions in natural language inputs.

## Overview

Large Language Model (LLM) applications frequently process untrusted
content from sources such as emails, documents, web pages, and user
inputs. These inputs may contain malicious instructions designed to
manipulate the behavior of an AI system.

PromptGuard Lab investigates how such instructions can be identified
through statistical analysis, natural language processing, and
machine learning techniques.

The project emphasizes reproducible experiments, dataset quality,
and transparent evaluation.

## Project Status

**Current phase: Exploratory Data Analysis (EDA)**

- [x] Dataset collection
- [x] Dataset schema inspection
- [x] Data normalization
- [x] Duplicate detection
- [x] Cross-split data leakage analysis
- [x] Exploratory data analysis
- [x] Data visualization
- [ ] Validation split preparation
- [ ] Text preprocessing
- [ ] Feature extraction
- [ ] Baseline model development
- [ ] Machine learning model training
- [ ] Model evaluation and comparison
- [ ] Explainable rule-based detection
- [ ] API development
- [ ] Web interface
- [ ] Automated testing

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

All exploratory analysis and visualizations are based exclusively
on the training split.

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

## Research Findings

Initial exploratory analysis highlights several considerations
for future model development:

- **Class balance:** The combined training dataset does not exhibit
  severe class imbalance.
- **Length bias:** Injection prompts tend to be longer than benign
  prompts in the current training data.
- **Source bias:** A single dataset contributes most training records.
- **Outliers:** Deepset contains unusually long prompts that may
  influence statistical analysis and model behavior.
- **Generalization:** Performance should be evaluated separately
  for each dataset source.

These observations will guide feature selection, baseline experiments,
and evaluation strategies.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Pandas | Data manipulation and statistical analysis |
| PyArrow | Parquet data processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## Project Structure

```text
PromptGuard-Lab/
├── data/
│   ├── README.md
│   └── examples.json
├── reports/
│   └── figures/
│       ├── class_distribution.png
│       ├── source_comparison.png
│       └── text_length_distribution.png
├── analyze_training_data.py
├── check_data_leakage.py
├── check_train_duplicates.py
├── inspect_datasets.py
├── inspect_train_schema.py
├── load_training_data.py
├── plot_class_distribution.py
├── plot_source_comparison.py
├── plot_text_lengths.py
├── records.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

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
python -m pip install -r requirements.txt
```

Download the external datasets and place them in the appropriate
directories as described in [data/README.md](data/README.md).

## Usage

### Inspect datasets

```bash
python inspect_datasets.py
python inspect_train_schema.py
```

### Load training data

```bash
python load_training_data.py
```

### Perform data quality checks

```bash
python check_train_duplicates.py
python check_data_leakage.py
```

### Run exploratory data analysis

```bash
python analyze_training_data.py
```

### Generate visualizations

```bash
python plot_class_distribution.py
python plot_text_lengths.py
python plot_source_comparison.py
```

Generated figures are saved in `reports/figures/`.

## Planned Experiments

Future experiments will investigate the effectiveness of different
approaches to prompt injection detection.

- Length-based baseline classification
- TF-IDF feature extraction
- Logistic Regression
- Support Vector Machines
- Rule-based detection
- Cross-dataset generalization
- False positive and false negative analysis

Model performance will be evaluated using precision, recall,
F1-score, accuracy, and confusion matrices.

The original test splits will be reserved for final evaluation.

## Limitations

This project is currently in the data analysis phase.
No detection model has been trained or evaluated yet.

Text classification alone cannot determine whether an LLM will
follow a malicious instruction. Detection results should therefore
be interpreted as risk indicators rather than security guarantees.

## Purpose

PromptGuard Lab is developed as an educational and experimental
project exploring the intersection of cybersecurity, artificial
intelligence, and natural language processing.