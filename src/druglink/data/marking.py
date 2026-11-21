"""Mark the two drugs of a pair inside their sentence, using the shared span offsets."""

from collections.abc import Sequence

STYLES: tuple[str, ...] = ("tags", "blind")
BLIND_TOKENS: tuple[str, str] = ("@DRUG1$", "@DRUG2$")


def mark_entities(
    sentence: str, e1_span: Sequence[int], e2_span: Sequence[int], style: str = "tags"
) -> str:
    """Return the sentence with e1 and e2 marked.

    ``tags`` wraps them: ``<e1>aspirin</e1> ... <e2>warfarin</e2>``.
    ``blind`` replaces them: ``@DRUG1$ ... @DRUG2$``.
    Spans are ``[start, end)``. Either entity may come first in the sentence.
    """
    spans = [_check_span(sentence, e1_span, "e1"), _check_span(sentence, e2_span, "e2")]
    if style == "tags":
        return _insert_tags(sentence, spans)
    if style == "blind":
        return _replace_blind(sentence, spans)
    raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def _check_span(sentence: str, span: Sequence[int], name: str) -> tuple[int, int]:
    """Return the span as a tuple, or raise if it is empty or outside the sentence."""
    start, end = span
    if not 0 <= start < end <= len(sentence):
        raise ValueError(f"{name} span {tuple(span)} is invalid for a sentence of length {len(sentence)}")
    return start, end


def _insert_tags(sentence: str, spans: list[tuple[int, int]]) -> str:
    """Insert <e1>/<e2> tags at the span boundaries.

    At a shared position, closing tags go before opening tags, the outer entity
    opens first, and the inner one closes first, so nested spans stay nested.
    """
    events = []
    for index, (start, end) in enumerate(spans):
        name = f"e{index + 1}"
        events.append(((start, 1, -end, index), f"<{name}>"))
        events.append(((end, 0, -start, -index), f"</{name}>"))
    pieces, previous = [], 0
    for (position, *_), tag in sorted(events):
        pieces.extend([sentence[previous:position], tag])
        previous = position
    pieces.append(sentence[previous:])
    return "".join(pieces)


def _replace_blind(sentence: str, spans: list[tuple[int, int]]) -> str:
    """Replace each span with its placeholder token.

    Overlapping spans cannot each be replaced on their own, so their combined
    range becomes both tokens, in e1, e2 order, separated by a space.
    """
    (s1, e1), (s2, e2) = spans
    if s1 < e2 and s2 < e1:
        start, end = min(s1, s2), max(e1, e2)
        return f"{sentence[:start]}{' '.join(BLIND_TOKENS)}{sentence[end:]}"
    # Replace from the right so the left span's offsets stay valid.
    ordered = sorted(zip(spans, BLIND_TOKENS), reverse=True)
    for (start, end), token in ordered:
        sentence = f"{sentence[:start]}{token}{sentence[end:]}"
    return sentence
