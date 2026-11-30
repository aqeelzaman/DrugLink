# LLM notes

## Nov 23: smoke test, prompt v1 (zero-shot)
- Data: sample split, 30 pairs (6 per label).
- Model: Claude (claude.ai web app), run by hand, all 30 prompts in one chat.
- Result: 28/30 correct, 0 unparsable replies.
- Errors:
  - DDI-DrugBank.d334.s19.p2: gold effect, pred none. The effect (lithium toxicity) is implied, not stated as caused by the pair.
  - DDI-DrugBank.d48.s1.p10: gold mechanism, pred advise. The sentence has both a PK statement ("may increase exposure") and advice ("should be avoided"); the model picked advise.
- Idea for v2: add a tie-break rule, e.g. "if the sentence gives a pharmacokinetic mechanism, choose mechanism even if it also gives advice." Check against the DDI 2013 guidelines first.
