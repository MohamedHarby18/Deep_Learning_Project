import os
import re
import unicodedata
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

# Folder produced by trainer.model.save_pretrained(...) in the notebook
MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        str(Path(__file__).resolve().parent / "arabert-ner-fixed216-final"),
    )
).expanduser()
MAX_LEN = 216

if not MODEL_DIR.is_dir():
    raise SystemExit(
        f"Model folder '{MODEL_DIR}' not found. Unzip your saved model next to "
        "App.py, or set the MODEL_DIR environment variable to its path."
    )

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(device)
model.eval()

# Same normalization used during training (notebook section 3.2)
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")


def normalize_text(word: str) -> str:
    word = unicodedata.normalize("NFKC", word)
    word = DIACRITICS.sub("", word)
    word = word.replace("ـ", "")
    word = word.replace("ی", "ي").replace("ک", "ك").replace("گ", "ك")
    word = word.replace("/", "-")
    return word


def predict(text: str):
    words = text.split()
    if not words:
        return [], []

    clean = [normalize_text(w) or w for w in words]
    enc = tokenizer(
        clean,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
    preds = logits.argmax(-1)[0].tolist()

    # First subword of each word carries the word's label (as in training)
    word_labels = ["O"] * len(words)
    seen = set()
    for idx, wid in enumerate(enc.word_ids(0)):
        if wid is None or wid in seen:
            continue
        seen.add(wid)
        word_labels[wid] = model.config.id2label[preds[idx]]

    spans, current = [], None
    for word, label in zip(words, word_labels):
        if label == "O":
            current = None
            continue
        prefix, _, etype = label.partition("-")
        if prefix == "I" and current and current["type"] == etype:
            current["words"].append(word)
        else:
            current = {"type": etype, "words": [word]}
            spans.append(current)

    highlighted = []
    for i, (word, label) in enumerate(zip(words, word_labels)):
        if i:
            highlighted.append((" ", None))
        highlighted.append((word, None if label == "O" else label.split("-", 1)[-1]))

    table = [[" ".join(s["words"]), s["type"]] for s in spans]
    return highlighted, table


CSS = ".rtl textarea, .rtl .textfield, .rtl {direction: rtl; text-align: right;}"

with gr.Blocks(title="Arabic NER with AraBERT", css=CSS) as demo:
    gr.Markdown("# Arabic Named Entity Recognition\nFine-tuned AraBERT. Enter Arabic text and click **Tag entities**.")
    inp = gr.Textbox(label="Arabic text", lines=4, rtl=True, elem_classes="rtl",
                     placeholder="اكتب جملة هنا...")
    btn = gr.Button("Tag entities", variant="primary")
    out = gr.HighlightedText(label="Entities", elem_classes="rtl", show_legend=True)
    tbl = gr.Dataframe(headers=["Entity", "Type"], label="Extracted entities", interactive=False)
    gr.Examples(
        examples=[
            ["سافر محمد إلى لندن لحضور مؤتمر في جامعة أكسفورد"],
            ["افتتح البنك الأهلي المصري فرعا جديدا في الإسكندرية عام 2020"],
            ["فاز المنتخب المصري على المنتخب المغربي في بطولة كأس الأمم الإفريقية"],
            ["التقى وزير الخارجية المصري بنظيره الفرنسي في باريس يوم الخميس"],
            ["بلغ سعر الدولار الأمريكي خمسين جنيها مصريا في السوق"],
            ["تحررت غزة من الاحتلال، وأعادوا بناء فلسطين."],
        ],
        inputs=inp,
    )
    btn.click(predict, inp, [out, tbl])
    inp.submit(predict, inp, [out, tbl])

if __name__ == "__main__":
    demo.launch()