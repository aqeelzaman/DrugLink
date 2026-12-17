# Checks how the tokenizer handles the entity tags and how long the tagged sentences are
import numpy as np
from transformers import AutoTokenizer
from druglink.data.loaders import load_split
from druglink.data.marking import mark_entities

MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"  # PubMedBERT on Hugging Face
tok = AutoTokenizer.from_pretrained(MODEL)
tok.add_special_tokens({"additional_special_tokens": ["<e1>", "</e1>", "<e2>", "</e2>"]})

# Marks both drugs in every training sentence
df = load_split("train")
texts = [mark_entities(r.sentence, r.e1_span, r.e2_span, "tags") for r in df.itertuples()]

# Confirms the tags stay as single tokens
print(texts[0])
print(tok.convert_ids_to_tokens(tok(texts[0])["input_ids"]))

# Token lengths - how many pairs would be cut off at 128 tokens
lengths = np.array([len(tok(t)["input_ids"]) for t in texts])
print("max:", lengths.max(), "| 99th pct:", np.percentile(lengths, 99), "| >128:", (lengths > 128).sum())

# Checks how many unique sentences are long and what labels their pairs have
df["len"] = lengths
print(df["len"].describe(percentiles=[.5, .9, .95, .99]))
long = df[df["len"] > 128]
print("unique sentences >128:", long["sent_id"].nunique(), "of", df["sent_id"].nunique())
print(long["label"].value_counts())