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

## Using the data

The full format is in [`docs/data_contract.md`](docs/data_contract.md). After `pip install -e .`:

```python
from druglink.data.loaders import load_split, load_label_maps
from druglink.data.marking import mark_entities

train = load_split("train")              # also "dev", "test", or "sample" (30 rows, 6 per label)
label2id, id2label = load_label_maps()   # fixed order: mechanism, effect, advise, int, none
r = train.iloc[0]
text = mark_entities(r.sentence, r.e1_span, r.e2_span, "tags")   # "<e1>A</e1> ... <e2>B</e2>"
```

Use style `"blind"` to replace the drugs with `@DRUG1$` and `@DRUG2$` instead. Spans are `[start, end)` character offsets, so both methods mark exactly the same text. Use `train` and `dev` for training, tuning, and choosing prompts or few-shot examples. **Never use `test` for any of these.**

## Team

| Member | Owns | Folder |
|---|---|---|
| Aqeel | Data pipeline, shared formats, evaluation, significance tests, cost tables, error analysis tooling | `src/druglink/`, `scripts/`, `tests/`, `data/`, `results/` |
| Sania | PubMedBERT fine-tuning | `bert/` |
| Ishwarya | LLM prompting | `llm/` |
