"""Zero-shot prompt builder for DDI relation classification (DDI 2013, Task 9.2)."""

from druglink.data.marking import mark_entities

PROMPT_VERSION = "v1"

LABELS = ["mechanism", "effect", "advise", "int", "none"]


LABEL_DEFINITIONS = """
mechanism: the sentence describes a pharmacokinetic interaction, i.e. one drug changes how the other is absorbed, distributed, metabolized, or excreted (for example, changed plasma levels or blocked enzyme metabolism).
effect: the sentence describes the effect or clinical outcome of the interaction (for example, increased risk of bleeding, enhanced sedation, or toxicity), without a pharmacokinetic explanation.
advise: the sentence gives a recommendation or warning about using the two drugs together (for example, "should not be combined", "use with caution", "monitor closely", "adjust the dose").
int: the sentence says the two drugs interact but gives no detail about how or what happens.
none: the sentence does not state an interaction between the two marked drugs, even if both are mentioned.
"""

TASK_DESCRIPTION = (
    "You are classifying drug-drug interactions. Below is a sentence from a drug label "
    "or a biomedical abstract. Two drugs in it are marked: the first with <e1></e1> and "
    "the second with <e2></e2>. Decide which one label best describes the relationship "
    "between these two marked drugs only, ignoring any other drugs in the sentence."
)


def build_prompt(sentence, e1_span, e2_span):
    """Return the zero-shot prompt for one drug pair."""
    marked = mark_entities(sentence, e1_span, e2_span, "tags")

    prompt = (
        TASK_DESCRIPTION + "\n\n"
        + "Labels:" + LABEL_DEFINITIONS + "\n"
        + "Sentence: " + marked + "\n\n"
        + "Answer with exactly one label: mechanism, effect, advise, int, or none.\n"
        + "Answer:"
    )
    return prompt