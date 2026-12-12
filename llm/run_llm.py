"""Run Llama 3.1 8B (via Ollama) on a split and save one row per pair.

usage: python -m llm.run_llm --split dev --setting zeroshot-v2 --prompt v2 [--limit 100]
Re-running the same command resumes from the saved file.
"""

import argparse
import importlib
import os
import time

import ollama
import pandas as pd

from druglink.data.loaders import load_split
from llm.parse import parse_label

MODEL = "llama3.1:8b"   # Ollama tag (Q4 quantized Llama 3.1 8B Instruct)
METHOD = "llama3-8b"    # name used in output files, per the data contract
COLUMNS = ["pair_id", "gold", "reply", "pred", "parsed_ok",
           "latency_sec", "prompt_tokens", "completion_tokens"]
SAVE_EVERY = 100


def call_model(prompt):
    start = time.perf_counter()
    r = ollama.generate(model=MODEL, prompt=prompt,
                        options={"temperature": 0, "num_predict": 20})
    latency = time.perf_counter() - start
    return r["response"], latency, r.get("prompt_eval_count", 0), r.get("eval_count", 0)


def save(rows, path):
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--setting", default="zeroshot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2", "fewshot5"])
    args = ap.parse_args()

    modules = {"v1": "llm.prompt", "v2": "llm.prompt_v2", "fewshot5": "llm.prompt_fewshot"}
    pm = importlib.import_module(modules[args.prompt])

    data = load_split(args.split)
    if args.limit:
        data = data.head(args.limit)

    os.makedirs("llm/outputs", exist_ok=True)
    name = f"{METHOD}_{args.setting}_{args.split}"
    if args.limit:
        name += f"_first{args.limit}"
    out_path = f"llm/outputs/{name}.csv"

    # Resume: keep rows already saved, skip those pairs.
    rows = []
    if os.path.exists(out_path):
        rows = pd.read_csv(out_path, keep_default_na=False).to_dict("records")
    done = {r["pair_id"] for r in rows}
    print(f"{out_path}: {len(done)} already done, {len(data) - len(done)} to go")

    t0 = time.time()
    for r in data.itertuples():
        if r.pair_id in done:
            continue
        reply, latency, p_tok, c_tok = call_model(
            pm.build_prompt(r.sentence, r.e1_span, r.e2_span))
        pred, ok = parse_label(reply)
        rows.append({"pair_id": r.pair_id, "gold": r.label, "reply": reply.strip(),
                     "pred": pred, "parsed_ok": ok, "latency_sec": round(latency, 3),
                     "prompt_tokens": p_tok, "completion_tokens": c_tok})
        if len(rows) % SAVE_EVERY == 0:
            save(rows, out_path)
            print(f"  {len(rows)}/{len(data)} saved")
    save(rows, out_path)

    df = pd.read_csv(out_path, keep_default_na=False)
    acc = (df.pred == df.gold).mean()
    unparsable = (df.parsed_ok.astype(str) != "True").sum()
    print(f"\nmodel={MODEL} prompt={pm.PROMPT_VERSION} split={args.split} setting={args.setting}")
    print(f"n={len(df)}  accuracy={acc:.3f}  unparsable={unparsable}")
    print(f"this run: {time.time() - t0:.0f}s  "
          f"mean latency={df.latency_sec.mean():.3f}s  "
          f"tokens in/out={df.prompt_tokens.sum()}/{df.completion_tokens.sum()}")
    try:
        from sklearn.metrics import f1_score
        pos = ["mechanism", "effect", "advise", "int"]
        print(f"micro-F1 (4 interaction labels) = "
              f"{f1_score(df.gold, df.pred, labels=pos, average='micro'):.3f}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()