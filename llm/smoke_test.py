"""Print prompts for the 30 sample pairs so they can be run by hand."""
from druglink.data.loaders import load_split
from llm.prompt import build_prompt

s = load_split("sample")
for i, r in s.iterrows():
    print(f"===== {r.pair_id} | gold={r.label} =====")
    print(build_prompt(r.sentence, r.e1_span, r.e2_span))
    print()