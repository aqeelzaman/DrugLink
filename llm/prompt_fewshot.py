"""Few-shot prompt builder (k=5, one example per label) on top of prompt v2.

Examples come from the train split only, chosen with a fixed seed so the run is repeatable.
"""

import random

from druglink.data.loaders import load_split
from druglink.data.marking import mark_entities
from llm.prompt_v2 import LABEL_DEFINITIONS, TASK_DESCRIPTION

PROMPT_VERSION = "v2-fewshot5"
K_LABELS = ["none", "mechanism", "effect", "advise", "int"]
SEED = 0
MAX_CHARS = 200


def pick_examples(seed=SEED):
    """One short train example per label, fixed by the seed."""
    train = load_split("train")
    short = train[train.sentence.str.len() < MAX_CHARS]
    examples = []
    for label in K_LABELS:
        row = short[short.label == label].sample(n=1, random_state=seed).iloc[0]
        examples.append(row)
    random.Random(seed).shuffle(examples)
    return examples


EXAMPLES = pick_examples()

EXAMPLE_BLOCK = "\n".join(
    "Sentence: " + mark_entities(ex.sentence, ex.e1_span, ex.e2_span, "tags")
    + "\nAnswer: " + ex.label + "\n"
    for ex in EXAMPLES
)


def build_prompt(sentence, e1_span, e2_span):
    """Return the few-shot prompt for one drug pair."""
    marked = mark_entities(sentence, e1_span, e2_span, "tags")
    prompt = (
        TASK_DESCRIPTION + "\n\n"
        + "Labels:" + LABEL_DEFINITIONS + "\n"
        + "Examples:\n\n" + EXAMPLE_BLOCK + "\n"
        + "Now classify this sentence.\n"
        + "Sentence: " + marked + "\n\n"
        + "Answer with exactly one label: none, mechanism, effect, advise, or int.\n"
        + "Answer:"
    )
    return prompt