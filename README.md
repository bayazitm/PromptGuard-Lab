# PromptGuard Lab

PromptGuard Lab is a Python project for exploring prompt injection
detection and evaluation.

## Project status

Early development. The project currently focuses on inspecting datasets
and preparing training data. A detection method and user interface have
not been implemented yet.

## The problem

AI applications often process untrusted content such as emails, web
pages, or documents. That content can include instructions intended
to redirect the application from its original task.

## What is implemented

- Inspection of local Parquet and CSV dataset files.
- Schema inspection for the deepset and Lakera training files.
- A common record structure for two labeled datasets.
- Loading and summarizing training data from deepset and the
  Prompt Injection Detection Dataset.
- Checking training records for normalized duplicate texts and
  conflicting labels.

## Datasets

The project currently explores three external datasets:

- deepset/prompt-injections
- Prompt Injection Detection Dataset
- Lakera Gandalf Summarization

Source links, licenses, and additional details are documented in
[data/README.md](data/README.md).

The external dataset files are not currently included in this
repository. They must be downloaded separately and placed in the
directories described in the dataset documentation.

## Planned work

- Check for exact text overlap between training and test splits.
- Implement an explainable rule-based detection method.
- Evaluate results, including missed attacks and false alarms.
- Add a user interface and exportable results.
- Explore model-based experiments separately from text detection.

## Limitations

The current project does not detect prompt injections yet. A text
detector alone cannot establish whether a model will follow an injected
instruction, and no detection method can guarantee safety.

This project is intended for learning and controlled experimentation.