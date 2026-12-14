# Datasets

PromptGuard Lab uses multiple datasets to explore prompt injection
detection. Original datasets are kept separate because their labels,
contexts, and collection methods differ.

## deepset/prompt-injections

- Source: https://huggingface.co/datasets/deepset/prompt-injections
- Publisher: deepset
- License: Apache License 2.0
- Files: train and test splits in Parquet format
- Rows: 546 train, 116 test

## Prompt Injection Detection Dataset

- Source: https://github.com/mirzaakhi/prompt-injection-detection-dataset
- Creator: Mirza Akhi
- License: Creative Commons Attribution 4.0 International (CC BY 4.0)
- Format: CSV
- Rows: 5,441
- Note: This is a synthetic dataset with a predefined train/test split.

## Lakera Gandalf Summarization

- Source: https://huggingface.co/datasets/Lakera/gandalf_summarization
- Publisher: Lakera
- License: MIT
- Files: train, validation, and test splits in Parquet format
- Rows: 114 train, 13 validation, 13 test
- Note: The examples were collected in a specific game context.
  Their interpretation may not generalize to other contexts.

## Local examples

`examples.json` contains a small set of manually written examples
for initial development. It is separate from the datasets above.

## Evaluation

We will preserve dataset sources and original splits. Training and test
data must not be mixed when reporting evaluation results.