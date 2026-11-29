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

## Evaluation

Each method commits test predictions to `preds/{method}_{setting}_seed{N}.csv` and run metadata to `runs/` with the same name. Optional dev predictions go in `preds/dev/`. See the contract for the exact rules.

```bash
python scripts/validate_preds.py preds/<file>.csv     # check a file before committing (--split dev for dev)
python scripts/evaluate.py preds/<file>.csv           # scores, per-class table, confusion matrix
python scripts/make_baselines.py                      # rebuild the sanity baselines
python scripts/compare.py                             # write all results tables (--split dev for dev)
```

`compare.py` scores every prediction file and writes markdown and CSV tables to `results/`:

| Table | Contents |
|---|---|
| `main_table` | Micro P/R/F1 and macro F1 over the four interaction labels (mean ± std over seeds), GPU hours, cost |
| `per_class` | F1 for each interaction label, with gold support in the header |
| `significance` | McNemar's test for every pair of runs (per seed), with Holm-corrected p-values |
| `significance_summary` | How many seed comparisons are significant for each pair of methods |
| `cost` | Train and inference time, GPU hours, cost, and seconds per 1,000 pairs |

A std shown as `-` means the method has a single seed. Dev tables get a `_dev` suffix. GPU prices per hardware name are set under `cost.gpu_hourly_usd` in `configs/default.yaml`.

## Team

| Member | Owns | Folder |
|---|---|---|
| Aqeel | Data pipeline, shared formats, evaluation, significance tests, cost tables, error analysis tooling | `src/druglink/`, `scripts/`, `tests/`, `data/`, `results/` |
| Sania | PubMedBERT fine-tuning | `bert/` |
| Ishwarya | LLM prompting | `llm/` |
