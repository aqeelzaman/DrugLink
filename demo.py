# DrugLink demo - Gradio web page that shows what PubMed sentences say about two drugs
# Run: pip install -e ".[bert]" gradio requests, then python demo.py
import os
import re
import xml.etree.ElementTree as ET
from collections import Counter

import gradio as gr
import requests
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_ID = os.getenv("MODEL_ID", "saniaanwar/druglink-pubmedbert")  # fine-tuned PubMedBERT on Hugging Face
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"  # free NCBI search API
TOOL = "druglink-demo"
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")  # split after . ! ? when a capital letter follows

# ---------------- PubMed search ----------------

def search_pmids(drug1, drug2, max_results=20):
    # Return PubMed IDs of articles whose title or abstract mentions both drugs
    # Both drugs plus "interact*", most relevant results first
    term = f'"{drug1}"[tiab] AND "{drug2}"[tiab] AND interact*[tiab]'
    r = requests.get(f"{EUTILS}/esearch.fcgi", timeout=15, params={
        "db": "pubmed", "term": term, "retmax": max_results, "retmode": "json",
        "sort": "relevance", "tool": TOOL})
    r.raise_for_status()
    return r.json()["esearchresult"]["idlist"]


def fetch_abstracts(pmids):
    # Returns a list of {pmid, title, abstract} for the given IDs
    if not pmids:
        return []
    r = requests.get(f"{EUTILS}/efetch.fcgi", timeout=30, params={
        "db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "tool": TOOL})
    r.raise_for_status()
    # Pulls the ID, title and abstract text out of each article's XML
    articles = []
    for art in ET.fromstring(r.content).iter("PubmedArticle"):
        title_el = art.find(".//ArticleTitle")
        articles.append({
            "pmid": art.findtext(".//PMID"),
            "title": "".join(title_el.itertext()) if title_el is not None else "",
            "abstract": " ".join("".join(t.itertext()) for t in art.findall(".//Abstract/AbstractText")),
        })
    return articles


def find_span(drug, sentence):
    # Character span of the first mention of the drug (case-insensitive, allows a plural 's')
    m = re.search(r"\b" + re.escape(drug) + r"s?\b", sentence, flags=re.IGNORECASE)
    return (m.start(), m.end()) if m else None


def find_sentences(drug1, drug2, max_results=20):
    # Returns sentences that mention both drugs, with spans ordered as in training (e1 comes first)
    results = []
    for a in fetch_abstracts(search_pmids(drug1, drug2, max_results)):
        for sent in SENT_SPLIT.split(a["abstract"]):
            # Keep only sentences that mention both drugs
            s1, s2 = find_span(drug1, sent), find_span(drug2, sent)
            if not s1 or not s2:
                continue
            e1, e2 = sorted([s1, s2])  # whichever drug appears first becomes e1
            if e1[1] > e2[0]:  # overlapping mentions
                continue
            results.append({
                "pmid": a["pmid"], "title": a["title"], "sentence": sent,
                "e1_span": list(e1), "e2_span": list(e2),
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{a['pmid']}/",
            })
    return results

# ---------------- Model ----------------

# Download the model and tokenizer from Hugging Face (about 440 MB the first time)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID).eval()


def mark(sentence, e1, e2):
    # Wrap the two drugs in <e1>/<e2> tags, as in training (e1 comes first)
    return (sentence[:e1[0]] + "<e1>" + sentence[e1[0]:e1[1]] + "</e1>"
            + sentence[e1[1]:e2[0]] + "<e2>" + sentence[e2[0]:e2[1]] + "</e2>"
            + sentence[e2[1]:])


def classify(hits):
    # Returns one {label, confidence} per sentence
    texts = [mark(h["sentence"], h["e1_span"], h["e2_span"]) for h in hits]

    # Label all sentences in one batch; softmax turns the scores into probabilities
    enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, -1)

    # Keeps the most likely label and its probability for each sentence
    out = []
    for row in probs:
        i = int(row.argmax())
        out.append({"label": model.config.id2label[i], "confidence": float(row[i])})
    return out

# ---------------- Web page ----------------

# Meaning of each label, shown in the "Types" panel
LABEL_INFO = {
    "mechanism": "One drug changes how the body absorbs, breaks down, or clears the other (for example, raises its blood levels).",
    "effect": "Taking them together changes what the drugs do (for example, more bleeding or more drowsiness).",
    "advise": "A warning or recommendation about using them together.",
    "int": "Says the drugs interact, without details.",
    "none": "No interaction between these two drugs is described.",
}

TYPES = "### Types\n\n" + "\n\n".join(f"**{label}**: {text}" for label, text in LABEL_INFO.items())

ABOUT = ("**About the model:** PubMedBERT fine-tuned on the DDI 2013 corpus. "
         "Test micro-F1 0.83 over the four interaction types. "
         "It labels what each sentence says about the interaction between 2 drugs.\n\n"
         "*Research demo, not medical advice.*")

# Page styling
CSS = """
#title {text-align: center;}
#title h1 {font-size: 3rem;}
#check-btn {background: #86efac !important; color: #0f172a !important; border: none !important;}
#examples svg {display: none !important;}
#types strong {color: #7dd3fc;}
footer {display: none !important;}
"""

# Bolds the 2 drugs in a sentence
def highlight(sentence, e1, e2):
    return (sentence[:e1[0]] + "**" + sentence[e1[0]:e1[1]] + "**"
            + sentence[e1[1]:e2[0]] + "**" + sentence[e2[0]:e2[1]] + "**"
            + sentence[e2[1]:])

# Runs when "Check interaction" is clicked
# Search PubMed, label sentences, build the results text
def check(drug1, drug2, show_all):
    drug1, drug2 = drug1.strip(), drug2.strip()
    if not drug1 or not drug2:
        return "Enter two drug names."
    if drug1.lower() == drug2.lower():
        return "Enter two different drugs."
    try:
        hits = find_sentences(drug1, drug2)
    except requests.RequestException:
        return "Couldn't reach PubMed. Try again in a moment."
    if not hits:
        return f"No PubMed sentences found that mention both **{drug1}** and **{drug2}**."

    preds = classify(hits)
    # Interactions first, most confident first; "none" at the end
    rows = sorted(zip(hits, preds), key=lambda hp: (hp[1]["label"] == "none", -hp[1]["confidence"]))
    found = [(h, p) for h, p in rows if p["label"] != "none"]

    lines = []

    # Summary line at the top
    if found:
        counts = Counter(p["label"] for _, p in found).most_common()
        lines.append(f"## {len(found)} of {len(hits)} sentences describe an interaction "
                     f"between {drug1} and {drug2}")
        lines.append("Types found: " + ", ".join(f"**{label}** ({n})" for label, n in counts)
                     + ". See the types on the right for what each one means.")
    else:
        lines.append(f"## No sentences describe an interaction between {drug1} and {drug2}")
        lines.append(f"Checked {len(hits)} sentences that mention both. "
                     "This does **not** mean the combination is safe.")

    # One line per sentence; "none" sentences only if the checkbox is ticked
    shown = rows if show_all else found
    if shown:
        lines.append("")
        for h, p in shown:
            lines.append(f"- **{p['label']}** ({p['confidence']:.0%}): "
                         f"{highlight(h['sentence'], h['e1_span'], h['e2_span'])} "
                         f"[PubMed {h['pmid']}]({h['url']})")

    hidden = len(hits) - len(found)
    if not show_all and hidden:
        lines.append(f"\n*{hidden} sentences labeled none are hidden. "
                     "Tick \"Show all sentences\" to see them.*")
    return "\n".join(lines)

# Page layout
with gr.Blocks(title="DrugLink") as demo:
    gr.Markdown("# DrugLink\nSee what PubMed abstracts say about how two drugs interact",
                elem_id="title")
    with gr.Row():
        with gr.Column(scale=3):
            with gr.Row():
                d1 = gr.Textbox(label="Drug 1", placeholder="Drug 1")
                d2 = gr.Textbox(label="Drug 2", placeholder="Drug 2")
            show_all = gr.Checkbox(label="Show all sentences (including none)", value=False)
            btn = gr.Button("Check interaction", elem_id="check-btn")
            gr.Examples(
                [["warfarin", "aspirin"],
                 ["ketoconazole", "midazolam"],
                 ["simvastatin", "clarithromycin"],
                 ["digoxin", "amiodarone"],
                 ["sildenafil", "nitroglycerin"]],
                [d1, d2], elem_id="examples")
            out = gr.Markdown()
        with gr.Column(scale=1):
            gr.Markdown(TYPES, elem_id="types")
            gr.Markdown("---")
            gr.Markdown(ABOUT)

    # Rerun check when the button is clicked or the checkbox changes
    btn.click(check, [d1, d2, show_all], out)
    show_all.change(check, [d1, d2, show_all], out)

if __name__ == "__main__":
    demo.launch(css=CSS)