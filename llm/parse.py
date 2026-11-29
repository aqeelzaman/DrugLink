"""Parse a model reply into one of the five DDI labels."""

import re

LABELS = ["mechanism", "effect", "advise", "int", "none"]


def parse_label(reply):
    """Map a model reply to one of the five labels.
    Returns (label, parsed_ok). If nothing matches, returns ("none", False)
    per the data contract, so the caller can count unparsable replies."""
    text = reply.strip().lower()

    # 1. Exact match
    if text in LABELS:
        return (text, True)

    # 2. Whole-word search: \b stops "int" from matching inside "interaction"
    found = []
    for label in LABELS:
        if re.search(r"\b" + label + r"\b", text):
            found.append(label)

    if len(found) == 1:
        return (found[0], True)

    # 3. Zero or several labels found: unparsable
    return ("none", False)