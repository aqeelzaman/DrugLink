"""Tests for marking the two drugs of a pair in their sentence."""

import pytest

from druglink.data.marking import mark_entities

SENTENCE = "Aspirin increases the effect of warfarin."
ASPIRIN = (0, 7)
WARFARIN = (32, 40)


def test_tags_in_order() -> None:
    marked = mark_entities(SENTENCE, ASPIRIN, WARFARIN, "tags")
    assert marked == "<e1>Aspirin</e1> increases the effect of <e2>warfarin</e2>."


def test_tags_when_e1_comes_after_e2() -> None:
    marked = mark_entities(SENTENCE, WARFARIN, ASPIRIN, "tags")
    assert marked == "<e2>Aspirin</e2> increases the effect of <e1>warfarin</e1>."


def test_blind_in_order() -> None:
    assert mark_entities(SENTENCE, ASPIRIN, WARFARIN, "blind") == "@DRUG1$ increases the effect of @DRUG2$."


def test_blind_when_e1_comes_after_e2() -> None:
    assert mark_entities(SENTENCE, WARFARIN, ASPIRIN, "blind") == "@DRUG2$ increases the effect of @DRUG1$."


def test_default_style_is_tags() -> None:
    assert mark_entities(SENTENCE, ASPIRIN, WARFARIN).startswith("<e1>Aspirin</e1>")


@pytest.mark.parametrize("style", ["tags", "blind"])
def test_entities_at_sentence_start_and_end(style: str) -> None:
    sentence = "aspirin and warfarin"
    marked = mark_entities(sentence, (0, 7), (12, 20), style)
    expected = {"tags": "<e1>aspirin</e1> and <e2>warfarin</e2>", "blind": "@DRUG1$ and @DRUG2$"}
    assert marked == expected[style]


def test_adjacent_spans_are_not_merged() -> None:
    sentence = "ab"
    assert mark_entities(sentence, (0, 1), (1, 2), "tags") == "<e1>a</e1><e2>b</e2>"
    assert mark_entities(sentence, (0, 1), (1, 2), "blind") == "@DRUG1$@DRUG2$"


def test_nested_spans_from_corpus() -> None:
    # Real case DDI-MedLine.d66.s0.p0: e2 is the first piece of a discontinuous entity inside e1.
    sentence = "x synthetic steroidal estrogen y"
    e1, e2 = (2, 30), (2, 21)
    assert mark_entities(sentence, e1, e2, "tags") == "x <e1><e2>synthetic steroidal</e2> estrogen</e1> y"
    assert mark_entities(sentence, e1, e2, "blind") == "x @DRUG1$ @DRUG2$ y"


def test_identical_spans_nest_cleanly() -> None:
    assert mark_entities("abc", (0, 3), (0, 3), "tags") == "<e1><e2>abc</e2></e1>"


def test_crossing_spans_keep_all_text() -> None:
    marked = mark_entities("abcdef", (0, 4), (2, 6), "tags")
    assert marked == "<e1>ab<e2>cd</e1>ef</e2>"
    assert mark_entities("abcdef", (0, 4), (2, 6), "blind") == "@DRUG1$ @DRUG2$"


@pytest.mark.parametrize("span", [(3, 3), (5, 2), (-1, 2), (0, 99)])
def test_invalid_span_raises(span: tuple[int, int]) -> None:
    with pytest.raises(ValueError):
        mark_entities(SENTENCE, span, WARFARIN)


def test_unknown_style_raises() -> None:
    with pytest.raises(ValueError):
        mark_entities(SENTENCE, ASPIRIN, WARFARIN, "brackets")
