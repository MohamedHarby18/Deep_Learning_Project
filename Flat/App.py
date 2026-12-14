import os
import json
import re
import unicodedata
from pathlib import Path

import gradio as gr
import torch
from torch import nn
from transformers import AutoModelForTokenClassification, AutoTokenizer

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        str(APP_DIR / "arabert-ner-fixed216-final"),
    )
).expanduser()
ARABERT_MAX_LEN = 216
BILSTM_DIR = APP_DIR / "BILSTM"

if not MODEL_DIR.is_dir():
    raise SystemExit(
        f"Model folder '{MODEL_DIR}' not found. Unzip your saved model next to "
        "App.py, or set the MODEL_DIR environment variable to its path."
    )

for model_file in ("bilstm_model.pt", "word2id.json", "label2id.json"):
    if not (BILSTM_DIR / model_file).is_file():
        raise SystemExit(f"BiLSTM model file not found: '{BILSTM_DIR / model_file}'")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
arabert_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
arabert_model = AutoModelForTokenClassification.from_pretrained(MODEL_DIR).to(device)
arabert_model.eval()

with (BILSTM_DIR / "word2id.json").open(encoding="utf-8") as file:
    word2id = json.load(file)
with (BILSTM_DIR / "label2id.json").open(encoding="utf-8") as file:
    label2id = json.load(file)

bilstm_checkpoint = torch.load(
    BILSTM_DIR / "bilstm_model.pt",
    map_location=device,
    weights_only=True,
)


class BiLSTMNER(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
        padding_idx: int,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeddings = self.embedding(input_ids)
        outputs, _ = self.lstm(embeddings)
        return self.classifier(self.dropout(outputs))


if len(word2id) != bilstm_checkpoint["vocab_size"]:
    raise SystemExit("BiLSTM vocabulary size does not match the saved model.")
if len(label2id) != bilstm_checkpoint["num_labels"]:
    raise SystemExit("BiLSTM label count does not match the saved model.")

bilstm_model = BiLSTMNER(
    vocab_size=bilstm_checkpoint["vocab_size"],
    num_labels=bilstm_checkpoint["num_labels"],
    embedding_dim=bilstm_checkpoint["embedding_dim"],
    hidden_dim=bilstm_checkpoint["hidden_dim"],
    dropout=bilstm_checkpoint["dropout"],
    padding_idx=word2id["<PAD>"],
).to(device)
bilstm_model.load_state_dict(bilstm_checkpoint["model_state_dict"])
bilstm_model.eval()
bilstm_id2label = {int(label_id): label for label, label_id in label2id.items()}
bilstm_max_len = bilstm_checkpoint["max_len"]

# Same normalization used during training (notebook section 3.2)
DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")


def normalize_text(word: str) -> str:
    word = unicodedata.normalize("NFKC", word)
    word = DIACRITICS.sub("", word)
    word = word.replace("ـ", "")
    word = word.replace("ی", "ي").replace("ک", "ك").replace("گ", "ك")
    word = word.replace("/", "-")
    return word


def predict(text: str, selected_model: str):
    words = text.split()
    if not words:
        return [], []

    word_labels = ["O"] * len(words)
    if selected_model == "AraBERT":
        clean = [normalize_text(word) or word for word in words]
        enc = arabert_tokenizer(
            clean,
            is_split_into_words=True,
            truncation=True,
            max_length=ARABERT_MAX_LEN,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = arabert_model(**{key: value.to(device) for key, value in enc.items()}).logits
        preds = logits.argmax(-1)[0].tolist()

        seen = set()
        for idx, word_id in enumerate(enc.word_ids(0)):
            if word_id is None or word_id in seen:
                continue
            seen.add(word_id)
            word_labels[word_id] = arabert_model.config.id2label[preds[idx]]
    elif selected_model == "BiLSTM":
        input_ids = [
            word2id.get(word, word2id["<UNK>"])
            for word in words[:bilstm_max_len]
        ]
        inputs = torch.tensor([input_ids], dtype=torch.long, device=device)
        with torch.no_grad():
            preds = bilstm_model(inputs).argmax(-1)[0].tolist()
        for idx, label_id in enumerate(preds):
            word_labels[idx] = bilstm_id2label[label_id]
    else:
        raise ValueError(f"Unknown model: {selected_model}")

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

with gr.Blocks(title="Arabic Named Entity Recognition", css=CSS) as demo:
    gr.Markdown("# Arabic Named Entity Recognition\nChoose AraBERT or BiLSTM, enter Arabic text, and click **Tag entities**.")
    model_choice = gr.Dropdown(
        choices=["AraBERT", "BiLSTM"],
        value="AraBERT",
        label="Model",
    )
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
    btn.click(predict, [inp, model_choice], [out, tbl])
    inp.submit(predict, [inp, model_choice], [out, tbl])

if __name__ == "__main__":
    demo.launch()