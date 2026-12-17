# DrugLink

**Drug–Drug Interaction Extraction from DrugBank and MedLine: Encoders vs. LLMs**

DrugLink reads a sentence that mentions two drugs and decides whether they interact and, if so, how.
Each drug pair in the DDI 2013 corpus (SemEval-2013 Task 9.2) gets one of five labels: `mechanism`,
`effect`, `advise`, `int`, or `none`. We compare a fine-tuned PubMedBERT with entity markers
(3 seeds) against an open LLM prompted zero-shot and few-shot, on the same test set. We report
micro-F1 over the four interaction types (with bootstrap confidence intervals), detection and typing
scores, per-class and per-source F1, MCC, McNemar's test and a paired bootstrap test on micro-F1,
runtime and compute cost, and a manual error analysis focused on rare classes such as `int`.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

Teammates can install their extras with `pip install -e ".[bert]"` or `pip install -e ".[llm]"`.

## Data

The processed pair files are committed, so **you do not need the raw corpus** to use the data or rebuild the results.

| File | Pairs | Use |
|---|---|---|
| `data/processed/train.jsonl` | 25,045 | Training, and the pool for few-shot examples |
| `data/processed/dev.jsonl` | 2,746 | Tuning, early stopping, prompt design (10% of train, split by document) |
| `data/processed/test.jsonl` | 5,716 | Final predictions only (the official SemEval DDI Extraction test set) |
| `data/processed/train_full.jsonl` | 27,791 | train + dev, for retraining on everything after tuning |
| `data/sample/sample_pairs.jsonl` | 30 | Quick smoke tests (6 per label, drawn from train) |

To rebuild them from the raw corpus:

```bash
bash scripts/get_corpus.sh            # clones the corpus into data/raw/ (git-ignored) and unzips the 2013 release
python scripts/inspect_corpus.py      # optional: counts documents, entities, and pairs
python scripts/prepare_data.py        # writes data/processed/ and data/sample/
```

The full format is in [`docs/data_contract.md`](docs/data_contract.md). After `pip install -e .`:

```python
from druglink.data.loaders import load_split, load_label_maps
from druglink.data.marking import mark_entities

train = load_split("train")              # also "dev", "test", or "sample"
label2id, id2label = load_label_maps()   # fixed order: mechanism, effect, advise, int, none
r = train.iloc[0]
text = mark_entities(r.sentence, r.e1_span, r.e2_span, "tags")   # "<e1>A</e1> ... <e2>B</e2>"
```

Use style `"blind"` to replace the drugs with `@DRUG1$` and `@DRUG2$` instead. Spans are `[start, end)` character offsets, so both methods mark exactly the same text. Use `train` and `dev` for training, tuning, and choosing prompts or few-shot examples. **Never use `test` for any of these.**

## Adding results (teammates)

For every run, commit two files with the same name stem. [`docs/handoff.md`](docs/handoff.md) has the details.

1. **Test predictions:** `preds/{method}_{setting}_seed{N}.csv` with columns `pair_id,pred`, one row for every test pair. Use lowercase letters, digits, and hyphens in `method` and `setting`, never underscores.
2. **Run metadata:** `runs/{same stem}.json`, written with `druglink.schemas.RunMeta` (times, hardware, GPU count).
3. **Dev predictions (optional):** `preds/dev/{same stem}.csv`, so dev scores appear in the `_dev` tables and the confusion figures can pick the best seed.

Check every file before committing:

```bash
python scripts/validate_preds.py preds/<file>.csv                 # test file (also checks its run JSON)
python scripts/validate_preds.py preds/dev/<file>.csv --split dev
python scripts/evaluate.py preds/<file>.csv                        # optional: scores and confusion matrix
```

Use the same `hardware` string in every run. The cost table looks up the GPU price for that name under `cost.gpu_hourly_usd` in `configs/default.yaml`.

## Rebuilding everything

```bash
python scripts/run_all.py            # add --force to rebuild data/processed from the raw corpus too
```

`run_all.py` runs, in order:
1. `prepare_data`, skipped if the processed files exist (unless `--force`)
2. `data_stats`
3. `validate_preds` on every file in `preds/` and `preds/dev/`
4. `compare` for test and dev
5. `analyze_rare_class` for test and dev
6. `make_figures`

Invalid prediction files are reported and skipped, but they do not stop the rebuild. The whole run takes about 20 seconds.

The bootstrap settings (`n_resamples`, `ci_level`) are under `bootstrap` in `configs/default.yaml` and use the shared seed.

The error analysis compares two specific files, so `run_all.py` prints the command to run at the end:

```bash
python scripts/analyze_errors.py --a preds/pubmedbert_finetune_seed1.csv --b preds/<llm_file>.csv
```

This also writes `results/annotation_sheet.csv` for hand labeling. Use the categories in [`docs/error_categories.md`](docs/error_categories.md). The sheet's rows are shuffled, so it can be split into three equal parts.

Each step can also be run on its own: `compare.py`, `analyze_rare_class.py` (both take `--split dev`), and `make_figures.py`.

## Demo

`demo.py` is a web demo of the fine-tuned PubMedBERT model. Enter two drug names, and it searches PubMed for sentences that mention both drugs, marks them with the same entity tags used in training, and labels each sentence with the model.

```bash
pip install -e ".[bert]" gradio requests
python demo.py
```

Open the link it prints (usually http://127.0.0.1:7860). The first run downloads the model from Hugging Face ([`saniaanwar/druglink-pubmedbert`](https://huggingface.co/saniaanwar/druglink-pubmedbert), about 440 MB), so it takes a minute; later searches are fast.

The demo labels what each sentence says. It is a research demo, not medical advice.

## Output files

All tables are written as markdown, and the main ones also as CSV. A std shown as `-` means the method has a single seed. Dev versions get a `_dev` suffix.

| File | Contents | Written by |
|---|---|---|
| `results/corpus_inspection.md` | Documents, entities, and pairs in the raw corpus | `inspect_corpus.py` |
| `results/data_stats.md` | Labels per split and source, pairs per sentence, sentence lengths | `data_stats.py` |
| `results/main_table.{md,csv}` | Micro P/R/F1 and macro F1 over the four interaction labels, 5-way MCC (mean ± std over seeds), GPU hours, cost | `compare.py` |
| `results/detection.{md,csv}` | SemEval-style two levels: detection P/R/F1 (interaction vs `none`), and type accuracy on pairs both gold and prediction call positive | `compare.py` |
| `results/per_class.{md,csv}` | F1 for each interaction label, with gold support in the header | `compare.py` |
| `results/per_source.{md,csv}` | Micro-F1, detection F1, and type accuracy for all pairs, DrugBank, and MedLine, with the number of gold positives | `compare.py` |
| `results/f1_ci.{md,csv}` | Micro-F1 with a 95% bootstrap confidence interval, per file | `compare.py` |
| `results/significance.{md,csv}` | McNemar's test (5-way correctness) for every pair of runs (per seed), with Holm-corrected p-values | `compare.py` |
| `results/significance_summary.{md,csv}` | How many seed comparisons are significant for each pair of methods | `compare.py` |
| `results/significance_f1.{md,csv}` | Paired bootstrap test on the micro-F1 difference for every pair of runs, with the difference's 95% interval and Holm-corrected p-values | `compare.py` |
| `results/significance_f1_summary.{md,csv}` | The same summary as above, for the paired bootstrap test | `compare.py` |
| `results/cost.{md,csv}` | Train and inference time, GPU hours, cost, seconds per 1,000 pairs | `compare.py` |
| `results/rare_class.md` | `int` summary; per-class recall and F1 next to train frequency; where gold `int` pairs go and where `int` predictions come from; all of it per source | `analyze_rare_class.py` |
| `results/error_groups.md` | Pairs that both, only A, only B, or neither method got right, by gold label | `analyze_errors.py` |
| `results/errors_<A>_vs_<B>.csv` | Every test pair with drugs marked, gold label, both predictions, and group | `analyze_errors.py` |
| `results/annotation_sheet.csv` | Sample of wrong cases (all `int` errors included) with empty `error_category` and `notes` columns | `analyze_errors.py` |
| `reports/figures/label_distribution.png` | Label counts by split | `data_stats.py` |
| `reports/figures/confusion_<method>_<setting>.png` | Confusion matrix as raw counts and row-normalized, side by side (best dev seed, or seed 1) | `make_figures.py` |
| `reports/figures/per_class_f1.png` | F1 per class for each method, with std over seeds | `make_figures.py` |
| `reports/figures/f1_vs_frequency.png` | Per-class F1 against train count (log scale) | `make_figures.py` |
| `reports/figures/f1_vs_cost.png` | Micro-F1 against GPU hours | `make_figures.py` |

Baseline predictions for comparison (all-`none`, always-`effect`, random) come from `python scripts/make_baselines.py`.

## Team

| Member | Owns | Folder |
|---|---|---|
| Aqeel | Data pipeline, shared formats, evaluation, significance tests, cost tables, error analysis tooling | `src/druglink/`, `scripts/`, `tests/`, `data/`, `results/` |
| Sania | PubMedBERT fine-tuning, demo | `bert/`, `demo.py` |
| Ishwarya | LLM prompting | `llm/` |
