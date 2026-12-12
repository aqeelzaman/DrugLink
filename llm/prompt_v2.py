"""Zero-shot prompt builder v2 for DDI relation classification (DDI 2013, Task 9.2).

Changes from v1 (see llm/notes.md): v1 almost never predicted none on dev
(1476 of 2345 none pairs were called mechanism). v2 tells the model that none is
the usual answer, lists none first, says that being in the same list is not an
interaction, and narrows mechanism to explicit pharmacokinetic changes.
"""

from druglink.data.marking import mark_entities

PROMPT_VERSION = "v2"

LABELS = ["mechanism", "effect", "advise", "int", "none"]


LABEL_DEFINITIONS = """
none: the sentence does not state an interaction between the two marked drugs. This is the most common label. Use it when both drugs are only mentioned, listed together, or when the interaction described involves other drugs.
mechanism: the sentence says one marked drug changes how the other is absorbed, distributed, metabolized, or excreted (for example, changed plasma levels, AUC, clearance, or blocked enzyme metabolism). Only use this if such a pharmacokinetic change is stated for these two drugs.
effect: the sentence describes the effect or clinical outcome of combining the two drugs (for example, increased risk of bleeding, enhanced sedation, or toxicity), without a pharmacokinetic explanation.
advise: the sentence gives a recommendation or warning about using the two drugs together (for example, "should not be combined", "use with caution", "monitor closely", "adjust the dose").
int: the sentence says the two drugs interact but gives no detail about how or what happens.
"""

TASK_DESCRIPTION = (
    "You are classifying drug-drug interactions. Below is a sentence from a drug label "
    "or a biomedical abstract. Two drugs in it are marked: the first with <e1></e1> and "
    "the second with <e2></e2>. Decide which one label best describes the relationship "
    "between these two marked drugs only, ignoring any other drugs in the sentence. "
    "Most drug pairs in these sentences do not interact, so none is the most common answer. "
    "Choose an interaction label only if the sentence clearly states that these two marked "
    "drugs interact with each other. Two drugs that only appear in the same list or series "
    "(for example, \"such as A, B, and C\") do not interact for that reason alone."
)


def build_prompt(sentence, e1_span, e2_span):
    """Return the zero-shot v2 prompt for one drug pair."""
    marked = mark_entities(sentence, e1_span, e2_span, "tags")

    prompt = (
        TASK_DESCRIPTION + "\n\n"
        + "Labels:" + LABEL_DEFINITIONS + "\n"
        + "Sentence: " + marked + "\n\n"
        + "Answer with exactly one label: none, mechanism, effect, advise, or int.\n"
        + "Answer:"
    )
    return prompt