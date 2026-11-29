# DrugLink Handoff: Start Here

**For:** Sania (PubMedBERT fine-tuning, `bert/`) and Ishwarya (LLM prompting, `llm/`)
**From:** Aqeel (data pipeline and evaluation)

This note covers what is ready, how to use it, and what you need to hand back so both methods can be scored the same way. The exact formats are in [`data_contract.md`](data_contract.md). If this note and the contract ever disagree, the contract is right.

## 1. The task in one paragraph

Each example is one pair of drugs in one sentence from the DDI 2013 corpus (SemEval-2013 Task 9.2). Predict one of five labels: `mechanism`, `effect`, `advise`, `int`, or `none`. Both methods are scored on the **same test set of 5716 pairs**. The main metric is **micro-F1 over the four interaction labels** (`none` is left out, as in SemEval). We also report per-class F1, McNemar's test between methods, and runtime and cost. Aqeel's code computes all of these from your prediction files, so you do not need to write any evaluation code.

## 2. What is ready

| File | Pairs | What it is for |
|---|---|---|
| `data/processed/train.jsonl` | 25,045 | Training, and the pool for few-shot examples |
| `data/processed/dev.jsonl` | 2,746 | Tuning, early stopping, prompt design |
| `data/processed/test.jsonl` | 5,716 | **Final predictions only** |
| `data/sample/sample_pairs.jsonl` | 30 | Quick smoke tests (6 per label, drawn from train) |
| `data/processed/train_full.jsonl` | 27,791 | train + dev together. Use it only if you retrain on everything after tuning. |

**Label counts**

| label | train | dev | test |
|:--|--:|--:|--:|
| mechanism | 1,187 | 132 | 302 |
| effect | 1,518 | 169 | 360 |
| advise | 743 | 83 | 221 |
| int | 171 | 17 | 96 |
| none | 21,426 | 2,345 | 4,737 |

More statistics are in `results/data_stats.md` and `reports/figures/label_distribution.png`.

**The splits are frozen.** Test is the official SemEval DDI Extraction test set. Dev is 10% of the training pairs, split **by document**, so no document is in both train and dev, and every label appears in dev.

## 3. Setup

```bash
git pull origin main
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[bert]"    # Sania
pip install -e ".[llm]"     # Ishwarya
```

You do not need the raw corpus. The processed files are committed.

## 4. Using the data

```python
from druglink.data.loaders import load_split, load_label_maps
from druglink.data.marking import mark_entities

train = load_split("train")              # also "dev", "test", or "sample"
label2id, id2label = load_label_maps()   # mechanism=0, effect=1, advise=2, int=3, none=4
r = train.iloc[0]
mark_entities(r.sentence, r.e1_span, r.e2_span, "tags")   # "... <e1>A</e1> ... <e2>B</e2> ..."
mark_entities(r.sentence, r.e1_span, r.e2_span, "blind")  # "... @DRUG1$ ... @DRUG2$ ..."
```

- **Use `load_label_maps()`** rather than building your own mapping, so label ids are the same everywhere.
- **`mark_entities` is optional.** It is there so both methods mark exactly the same character spans. If you use your own marking, build it from `e1_span` / `e2_span`, not by searching for the drug name, because the same name can appear twice in a sentence.
- Each row has `pair_id`, `doc_id`, `sent_id`, `source` (DrugBank / MedLine), `sentence`, `e1`, `e2`, their types and spans, and `label`. The full field list is in the contract.

## 5. What to hand back

For every run, commit two files with the same name stem:

**1. Predictions:** `preds/{method}_{setting}_seed{N}.csv`

```csv
pair_id,pred
DDI-DrugBank.d610.s0.p0,none
DDI-DrugBank.d610.s0.p1,mechanism
```

- One row for **every** test `pair_id` (5716 rows), with no duplicates and no extra IDs.
- `pred` must be exactly one of the five lowercase labels.
- In `method` and `setting`, use lowercase letters, digits, and hyphens only. **Do not use underscores.**

**2. Run metadata:** `runs/{same stem}.json`, written with the `RunMeta` model so mistakes fail early:

```python
from pathlib import Path
from druglink.schemas import RunMeta

run = RunMeta(method="pubmedbert", setting="finetune", seed=1, split="test",
              n_examples=5716, train_time_sec=1800.0, infer_time_sec=60.0,
              hardware="1x T4 16GB", gpu_count=1, notes="")
Path("runs/pubmedbert_finetune_seed1.json").write_text(run.model_dump_json())
```

Times are wall-clock seconds. Record them honestly, because they feed the cost table.

**Expected files:**

| Who | Files |
|---|---|
| Sania | `pubmedbert_finetune_seed1`, `seed2`, `seed3` (3 seeds) |
| Ishwarya | `{model}_zeroshot_seed0`, `{model}_fewshot{k}_seed0` (for example `llama3-8b_fewshot5_seed0`) |

**3. Dev predictions (optional):** if you want your dev results in the comparison tables, put them in `preds/dev/` with the **same file name** as the test file, for example `preds/dev/llama3-8b_zeroshot_seed0.csv`. Dev files need no run file. (Ishwarya: `llm/outputs/llama3-8b_zeroshot_dev.csv` can go there as `preds/dev/llama3-8b_zeroshot_seed0.csv` once its format checks out.)

**Before you commit, run the validator** on every prediction file:

```bash
python scripts/validate_preds.py preds/pubmedbert_finetune_seed1.csv
python scripts/validate_preds.py preds/dev/llama3-8b_zeroshot_seed0.csv --split dev
```

It prints `OK` or lists every problem (missing or extra `pair_id`s, duplicates, bad labels, bad run file) and exits with an error. It also warns if a test file has no run file yet.

**Use the same `hardware` string in every run** (for example always `"1x T4 16GB"`). The cost table looks up the GPU price by that exact name. Tell Aqeel your hardware and its hourly price so it can be added to `configs/default.yaml`.

**Check your scores yourself** (optional):

```bash
python scripts/evaluate.py preds/pubmedbert_finetune_seed1.csv           # test
python scripts/evaluate.py preds/dev/llama3-8b_zeroshot_seed0.csv --split dev
```

This prints micro P/R/F1, macro F1, accuracy, per-class scores, and the confusion matrix, using the same code as the final tables.

## 6. Rules

1. **Never use the test set for tuning, prompt design, or picking few-shot examples.** Use train and dev only. Look at test only to produce final predictions.
2. **Do not edit anything outside your own folder** (`bert/` or `llm/`). If you need a change in `druglink`, a data file, or the contract, ask Aqeel. Format changes need the whole team to agree.
3. **Commit your prediction and run files** to `preds/` and `runs/`, so the evaluation can be rebuilt with one command (`python scripts/compare.py`).

## 7. Things in the data that may surprise you

- **Heavy class imbalance.** About 85% of pairs are `none`, and `int` is under 1% of train (171 pairs). Consider class weights or sampling. Dev has only **17 `int` pairs**, so dev F1 for `int` will swing a lot between runs. Do not tune for it too closely.
- **Very long list sentences.** Some sentences list dozens of drugs and produce hundreds of pairs. One training sentence (`DDI-DrugBank.d64.s87`) alone has 1,485 pairs, mostly `none`. If you sample or batch by sentence, it will be over-represented.
- **Discontinuous entities.** 47 entities (38 in train, 9 in test) have split offsets such as `"42-60;75-85"`. For these, the span covers **only the first piece**. For example, the span text is "loop" for the entity "loop diuretics". The full text is still in `e1` / `e2`, and the raw offsets are in `e1_offset_raw` / `e2_offset_raw`.
- **Two pairs have nested spans,** one in train and one in test, where one entity sits inside the other. `mark_entities` handles them. Tags nest (`<e1><e2>synthetic steroidal</e2> estrogen</e1>`), and blind mode prints `@DRUG1$ @DRUG2$` together.
- **Sentences are kept exactly as in the corpus.** A few end in `\r\n`. Do not strip them before using spans, or the offsets will shift.
- **MedLine is small.** It has only 451 test pairs and a different label mix from DrugBank, so per-source results will be noisy.
- **One training pair was removed.** `DDI-DrugBank.d236.s29.p0` is marked as an interaction but has no type, so it matches none of the five labels.

## 8. Notes for each method

**Sania (PubMedBERT)**
- Train on `train`, use `dev` for early stopping and choosing hyperparameters, then predict `test`. Use the same settings for all 3 seeds.
- `"tags"` marking with special tokens added to the tokenizer is the usual setup. Sentences have a median of 21 and a maximum of 94 whitespace tokens, so 128 subword tokens covers almost everything. Check this with the tokenizer.
- Put the checkpoint name and anything else worth knowing in `notes`.

**Ishwarya (LLM)**
- Pick few-shot examples from `train` only (or `dev`), and fix them with a seed so the run can be repeated.
- If the model's answer cannot be mapped to one of the five labels, predict `none` and put the count in `notes` (for example `"unparsable=12"`).
- Use `seed0` for greedy decoding, and set `train_time_sec` to `0.0`.
- Record the model name and the prompt version in `notes`.

## 9. Status and who to ask

- **Done:** corpus parsing, the data contract, the train/dev/test files, data statistics, the loading and marking helpers, the prediction validator, metrics, baselines, and the full scoring pipeline (seed averages, McNemar's test with Holm correction, cost, and results tables).
- **Baselines for reference** (test micro-F1): all-`none` 0.0000, always-`effect` 0.1075, random by train label mix 0.0375. Any real model should beat these easily.
- **Next (Aqeel):** error analysis, the `int` rare-class analysis, and figures (Week 4). These run on your committed prediction files, so the sooner they are on `main`, the better.
- **Questions about data, formats, or evaluation:** ask Aqeel. Please flag anything in the data that looks wrong rather than working around it.
