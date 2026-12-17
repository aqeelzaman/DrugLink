# Fine-tune PubMedBERT to classify drug pairs into 5 DDI labels (DDI 2013 corpus)

import argparse, time
import numpy as np, torch
import pandas as pd
from druglink.config import load_config
from druglink.schemas import RunMeta
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup, set_seed)
from sklearn.metrics import f1_score, classification_report
from druglink.data.loaders import load_split, load_label_maps
from druglink.data.marking import mark_entities
from pathlib import Path

MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
POSITIVE = ["mechanism", "effect", "advise", "int"] # micro-F1 is computed over these ("none" left out)

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--class_weights", action="store_true")
p.add_argument("--limit", type=int, default=None)      # subsample train - test
p.add_argument("--dev_limit", type=int, default=None)  # subsample dev - test
p.add_argument("--patience", type=int, default=2)
p.add_argument("--predict_test", action="store_true")
p.add_argument("--hardware", default=None)  # exact same string in every run
args = p.parse_args()

if args.predict_test and not args.hardware:
    p.error("--predict_test needs --hardware")

set_seed(args.seed) # makes runs repeatable
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
label2id, id2label = load_label_maps()
pos_ids = [label2id[l] for l in POSITIVE]

# Adds the entity markers as special tokens so they're never split into sub-words

tok = AutoTokenizer.from_pretrained(MODEL)
tok.add_special_tokens({"additional_special_tokens": ["<e1>", "</e1>", "<e2>", "</e2>"]})
model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(label2id))
model.resize_token_embeddings(len(tok))
model.to(device)

# For each item - a sentence with both drugs tagged (<e1>, <e2>), tokenized, plus its label id

class PairDS(Dataset):
    def __init__(self, df):
        texts = [mark_entities(r.sentence, r.e1_span, r.e2_span, "tags") for r in df.itertuples()]
        enc = tok(texts, truncation=True, max_length=512) # fits every sentence
        self.items = [{"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i],
                       "labels": label2id[l]} for i, l in enumerate(df["label"])]
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def subsample(df, n):
    return df if n is None or n >= len(df) else df.sample(n, random_state=args.seed)

train_df = subsample(load_split("train"), args.limit)
dev_df = subsample(load_split("dev"), args.dev_limit)
collate = DataCollatorWithPadding(tok)
train_dl = DataLoader(PairDS(train_df), batch_size=args.bs, shuffle=True, collate_fn=collate)
dev_dl = DataLoader(PairDS(dev_df), batch_size=64, collate_fn=collate)

# Class weights to make rare labels get a higher weight

weights = None
if args.class_weights: 
    counts = np.bincount([label2id[l] for l in train_df["label"]], minlength=len(label2id))
    w = 1.0 / np.sqrt(np.maximum(counts, 1)); w = w / w.mean()
    weights = torch.tensor(w, dtype=torch.float, device=device)
loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = len(train_dl) * args.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
use_amp = device == "cuda"
ckpt = Path("bert/checkpoints") / f"best_seed{args.seed}{'_cw' if args.class_weights else ''}.pt"
ckpt.parent.mkdir(parents=True, exist_ok=True)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# Returns gold (correct) and predicted label ids for every pair in the loader

def evaluate(dl=dev_dl):
    model.eval(); preds, golds = [], []
    with torch.no_grad():
        for b in dl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            preds += logits.argmax(-1).tolist(); golds += b["labels"].tolist()
    return golds, preds

# Training loop - after each epoch, score on dev and keep the best checkpoint

best, bad, t0 = -1.0, 0, time.time()
for epoch in range(args.epochs):
    model.train(); total_loss, n_batches = 0.0, 0
    for b in train_dl:
        b = {k: v.to(device) for k, v in b.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
        loss = loss_fn(logits.float(), b["labels"])
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        sched.step(); opt.zero_grad()
        total_loss += loss.item(); n_batches += 1
    golds, preds = evaluate()
    f1 = f1_score(golds, preds, labels=pos_ids, average="micro")
    print(f"epoch {epoch+1}: loss {total_loss / n_batches:.3f} | dev micro-F1 (4 positive labels) {f1:.4f}")
    if f1 > best:
        best, bad = f1, 0
        torch.save(model.state_dict(), ckpt)
    else:
        bad += 1
        if bad >= args.patience: break

train_time = time.time() - t0
print(f"train time: {train_time:.0f}s | best dev micro-F1: {best:.4f}")
model.load_state_dict(torch.load(ckpt, map_location=device))
golds, preds = evaluate()
names = [id2label[i] for i in range(len(label2id))]
print(classification_report(golds, preds, labels=list(range(len(label2id))), target_names=names, zero_division=0))

# Final run - write test/dev predictions and run metadata

if args.predict_test:
    paths = load_config()["paths"]
    stem = f"pubmedbert_finetune_seed{args.seed}"
    for d in (paths["preds_dir"], paths["dev_preds_dir"], paths["runs_dir"]):
        Path(d).mkdir(parents=True, exist_ok=True)

    # dev predictions from the best checkpoint
    if args.dev_limit is None:
        pd.DataFrame({"pair_id": dev_df["pair_id"], "pred": [id2label[i] for i in preds]}) \
            .to_csv(Path(paths["dev_preds_dir"]) / f"{stem}.csv", index=False)

    # test predictions, timed for the cost table
    test_df = load_split("test")
    test_dl = DataLoader(PairDS(test_df), batch_size=64, collate_fn=collate)
    t1 = time.time()
    _, test_preds = evaluate(test_dl)
    infer_time = time.time() - t1
    pd.DataFrame({"pair_id": test_df["pair_id"], "pred": [id2label[i] for i in test_preds]}) \
        .to_csv(Path(paths["preds_dir"]) / f"{stem}.csv", index=False)
    run = RunMeta(method="pubmedbert", setting="finetune", seed=args.seed, split="test",
                  n_examples=len(test_df), train_time_sec=train_time, infer_time_sec=infer_time,
                  hardware=args.hardware, gpu_count=1 if device == "cuda" else 0,
                  notes=f"{MODEL}; marking=tags; lr={args.lr}; bs={args.bs}; max_epochs={args.epochs}; "
                        f"class_weights={args.class_weights}; best_dev_f1={best:.4f}")
    Path(paths["runs_dir"], f"{stem}.json").write_text(run.model_dump_json())