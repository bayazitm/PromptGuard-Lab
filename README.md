# PromptGuard Lab

A research project for exploring prompt injection detection and evaluation.

## Status

Early planning stage. No detection or model-testing functionality has been implemented yet.

## The problem

AI applications often process untrusted content such as emails, web pages, or documents. That content can contain instructions that attempt to redirect the application from its intended task. PromptGuard Lab will explore ways to identify and evaluate such attempts.

## Planned direction

- Create a labeled collection of benign and potentially malicious text examples.
- Implement an initial, explainable rule-based detector.
- Evaluate detections, missed attacks, and false alarms.
- Add an interface and exportable evaluation results.
- Explore model-based experiments separately from text detection.

## Limitations

A text detector alone cannot establish whether a model will follow an injected instruction, and no detection method can guarantee safety. This project is intended for learning and controlled experimentation.
