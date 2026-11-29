# DrugLink Data Contract

This file defines the formats that the data pipeline (Aqeel), PubMedBERT fine-tuning (Sania), and LLM prompting (Ishwarya) share. These formats are **frozen**: any change needs agreement from the whole team. `src/druglink/labels.py` and `src/druglink/schemas.py` put these rules into code.

## 1. Labels

Each drug pair gets exactly one of five labels. They are lowercase, exact strings:

| Label | Meaning |
|---|---|
| `mechanism` | A pharmacokinetic interaction, such as one drug changing the absorption or metabolism of the other |
| `effect` | The interaction changes a drug's effect, or the sentence describes the effect of the interaction |
| `advise` | The sentence gives advice or a warning about taking the two drugs together |
| `int` | The sentence says the drugs interact, but gives no more detail |
| `none` | No interaction between the two drugs |

The **positive labels** are `mechanism`, `effect`, `advise`, and `int`. We compute micro-F1 over these four only and leave out `none`, as SemEval-2013 did.

Corpus mapping: a pair with `ddi="false"` becomes `none`. Otherwise the label is the pair's `type` attribute in lowercase.

## 2. Pair data

**Files:** `data/processed/train.jsonl`, `dev.jsonl`, `test.jsonl`. Each line holds one JSON object for one drug pair. `data/sample/sample_pairs.jsonl` has the same format and a small number of rows for quick tests.

**Example line:**

```json
{"pair_id": "DDI-DrugBank.d1.s0.p0", "doc_id": "DDI-DrugBank.d1", "sent_id": "DDI-DrugBank.d1.s0",
 "source": "DrugBank", "split": "train", "sentence": "Aspirin increases the effect of warfarin.",
 "e1_id": "DDI-DrugBank.d1.s0.e0", "e1": "Aspirin", "e1_type": "drug", "e1_span": [0, 7],
 "e2_id": "DDI-DrugBank.d1.s0.e1", "e2": "warfarin", "e2_type": "drug", "e2_span": [32, 40],
 "e1_offset_raw": "0-6", "e2_offset_raw": "32-39", "label": "effect"}
```

**Fields:**

| Field | Type | Notes |
|---|---|---|
| `pair_id` | string | Unique ID of the pair, taken from the corpus. This is the key that joins data and predictions. |
| `doc_id` | string | Corpus document ID. The dev split is made by document, so no document appears in both train and dev. |
| `sent_id` | string | Corpus sentence ID. |
| `source` | string | `DrugBank` or `MedLine`. |
| `split` | string | `train`, `dev`, or `test`. |
| `sentence` | string | The sentence text exactly as it appears in the corpus. Spans index into this string, so it is never cleaned or trimmed. A few sentences end in `\r\n`. |
| `e1_id`, `e2_id` | string | Corpus entity IDs. |
| `e1`, `e2` | string | Entity text from the corpus `text` attribute. |
| `e1_type`, `e2_type` | string | `drug`, `brand`, `group`, or `drug_n` (a substance that is not approved for human use). |
| `e1_span`, `e2_span` | `[start, end]` | Character positions in `sentence`. See the span rules below. |
| `e1_offset_raw`, `e2_offset_raw` | string | The original corpus `charOffset`, for example `"0-6"` or `"42-60;75-85"`. |
| `label` | string | One of the five labels. |

**Span rules:**

- Spans are `[start, end)`, so the end is exclusive, as in Python slicing. `sentence[start:end]` gives the entity text.
- The corpus `charOffset` has an *inclusive* end, so `"32-39"` becomes `[32, 40]`.
- Some entities are **discontinuous**, with offsets like `"42-60;75-85"`. Examples are "synthetic steroidal progestogen" and "mu-selective opioids". For these, the span covers **only the first piece**, so `sentence[start:end]` does not equal the full `e1`/`e2` text. The full offset is kept in `*_offset_raw`. There are 38 such entities in train and 9 in test.
- For every continuous entity, `sentence[start:end] == e1` (or `e2`).

**Pairs come from the corpus:** we use the pairs listed in the XML and never generate new ones. One exception: the training data has one pair marked `ddi="true"` with no type (`DDI-DrugBank.d236.s29.p0`). It matches none of the five labels, so it is **dropped** and logged. The test set has no such pairs.

## 3. Predictions

**File name:** `preds/{method}_{setting}_seed{N}.csv`

- `method` and `setting` use lowercase letters, digits, and hyphens only. **Do not use underscores**, because the underscore separates the parts of the name.
- `N` is the seed of the run. Use `seed0` for a run without randomness, such as greedy LLM decoding.
- Examples: `pubmedbert_finetune_seed1.csv`, `llama3-8b_zeroshot_seed0.csv`, `llama3-8b_fewshot5_seed0.csv`.

**Columns:** `pair_id,pred`

```csv
pair_id,pred
DDI-DrugBank.d1.s0.p0,effect
DDI-DrugBank.d1.s0.p1,none
```

**Rules:**

- The file has exactly one row for every `pair_id` in `test.jsonl`, with no missing rows, no duplicates, and no extra IDs.
- `pred` must be one of the five labels, exactly as written in section 1. If an LLM gives an answer that cannot be parsed, map it to `none` and count how often that happened in the run's `notes`.

**Dev predictions** (optional, for comparing settings before the final test run) go in `preds/dev/` with the **same file name** as the test file, for example `preds/dev/llama3-8b_zeroshot_seed0.csv`. They follow the same rules, but cover every `pair_id` in `dev.jsonl` instead. The folder is set by `paths.dev_preds_dir` in `configs/default.yaml`.

**Check before committing:** `python scripts/validate_preds.py preds/<file>.csv` (add `--split dev` for a dev file). It lists every problem and exits with an error if the file breaks these rules. It also checks the matching run file, if there is one.

## 4. Run metadata

**File name:** `runs/{same stem as the prediction file}.json`. For example, `preds/pubmedbert_finetune_seed1.csv` goes with `runs/pubmedbert_finetune_seed1.json`.

Run files are needed for **test** runs, because they feed the cost table. Dev and test predictions share a file name, so `runs/` holds the test run only.

**Example:**

```json
{"method": "pubmedbert", "setting": "finetune", "seed": 1, "split": "test",
 "n_examples": 5716, "train_time_sec": 1800.0, "infer_time_sec": 60.0,
 "hardware": "1x T4 16GB", "gpu_count": 1, "notes": ""}
```

| Field | Type | Notes |
|---|---|---|
| `method` | string | Same as in the file name. |
| `setting` | string | Same as in the file name. |
| `seed` | integer, 0 or more | Same as in the file name. |
| `split` | string | `test` (or `dev`). |
| `n_examples` | integer, more than 0 | Number of pairs predicted, for example 5716 for test. |
| `train_time_sec` | number, 0 or more | Wall-clock training time. Use `0.0` when there is no training (LLM prompting). |
| `infer_time_sec` | number, 0 or more | Wall-clock time to predict the whole split. |
| `hardware` | string | For example `"1x T4 16GB"` or `"1x A100 40GB"`. Use the same spelling in every run, because the cost table looks up the GPU price by this name in `configs/default.yaml`. |
| `gpu_count` | integer, 0 or more | Number of GPUs used. |
| `notes` | string | Anything else, such as the model checkpoint or the number of unparsable LLM outputs. |

No other fields are allowed. Put anything extra in `notes`.

## 5. How to use

Install the package once from the repo root:

```bash
pip install -e ".[bert]"   # Sania
pip install -e ".[llm]"    # Ishwarya
```

**Load a split:**

```python
import pandas as pd
from druglink.config import load_config

paths = load_config()["paths"]
train = pd.read_json(f"{paths['processed_dir']}/train.jsonl", lines=True)
sentence, (start, end) = train.loc[0, "sentence"], train.loc[0, "e1_span"]
assert sentence[start:end] == train.loc[0, "e1"]  # true for continuous entities
```

**Write a prediction file:**

```python
import pandas as pd

test = pd.read_json(f"{paths['processed_dir']}/test.jsonl", lines=True)
preds = pd.DataFrame({"pair_id": test["pair_id"], "pred": my_predictions})
preds.to_csv(f"{paths['preds_dir']}/pubmedbert_finetune_seed1.csv", index=False)
```

**Write a run file:**

```python
from pathlib import Path
from druglink.schemas import RunMeta

run = RunMeta(method="pubmedbert", setting="finetune", seed=1, split="test",
              n_examples=len(test), train_time_sec=1800.0, infer_time_sec=60.0,
              hardware="1x T4 16GB", gpu_count=1)
Path(paths["runs_dir"], "pubmedbert_finetune_seed1.json").write_text(run.model_dump_json())
```

`RunMeta` raises an error if a field is missing, has the wrong type, or is a negative time, so mistakes show up before you commit.

**Check both files:**

```bash
python scripts/validate_preds.py preds/pubmedbert_finetune_seed1.csv
```

**Do not** use `test.jsonl` for tuning, prompt design, or picking few-shot examples. Use `train.jsonl` and `dev.jsonl` for those.
