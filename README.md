# DrugLink

**Drug–Drug Interaction Extraction from DrugBank and MedLine: Encoders vs. LLMs**

DrugLink reads a sentence that mentions two drugs and decides whether they interact and, if so, how.
Each drug pair in the DDI 2013 corpus (SemEval-2013 Task 9.2) gets one of five labels: `mechanism`,
`effect`, `advise`, `int`, or `none`. We compare a fine-tuned PubMedBERT with entity markers
(3 seeds) against an open LLM prompted zero-shot and few-shot, on the same test set. We report
micro-F1 over the four interaction types, per-class F1, McNemar's test, runtime and compute cost,
and a manual error analysis focused on rare classes such as `int`.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Teammates can install their extras with `pip install -e ".[bert]"` or `pip install -e ".[llm]"`.

## Team

| Member | Owns | Folder |
|---|---|---|
| Aqeel | Data pipeline, shared formats, evaluation, significance tests, cost tables, error analysis tooling | `src/druglink/`, `scripts/`, `tests/`, `data/`, `results/` |
| Sania | PubMedBERT fine-tuning | `bert/` |
| Ishwarya | LLM prompting | `llm/` |
