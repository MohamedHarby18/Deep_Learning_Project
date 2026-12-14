# Arabic Named Entity Recognition with AraBERT

Fine-tuning **AraBERT** (`aubmindlab/bert-base-arabertv02`) for Arabic Named Entity Recognition (NER) and comparing it with a **BiLSTM** baseline and with the results of the paper *ANER: Arabic and Arabizi Named Entity Recognition using Transformer-Based Approach* (IEEE, 2023).

> Deep Learning course project.

## Table of Contents
1. [Overview](#overview)
2. [Results](#results)
3. [Dataset](#dataset)
4. [Preprocessing](#preprocessing)
5. [Models](#models)
6. [Training Configuration](#training-configuration)
7. [Repository Structure](#repository-structure)
8. [Setup and Usage](#setup-and-usage)
9. [Differences from the Paper](#differences-from-the-paper)
10. [Limitations and Future Work](#limitations-and-future-work)
11. [Team](#team)

## Overview

**Task:** token classification. Every Arabic word is tagged with an entity type (person, organization, country/city, date, ...) in BIO format.

```
زار       O
الرئيس    B-OCC
الأمريكي  I-OCC
جامعة     B-ORG
بيرزيت    I-ORG
في        O
فلسطين    B-GPE
```

**Pipeline:** data exploration -> flattening nested labels -> text normalization -> subword label alignment -> fine-tuning AraBERT -> evaluation with `seqeval` -> Gradio demo.
A BiLSTM trained from scratch is used as a baseline.

## Results

Entity-level Precision / Recall / F1 (computed with `seqeval`).

| Model | Precision | Recall | F1 |
|---|---|---|---|
| **AraBERT (ours), test** | 84.80% | 87.90% | **86.33%** |
| AraBERT (ours), validation (best epoch 9) | - | - | 83.61% |
| BiLSTM baseline, test | 58.65% | 41.49% | 48.60% |
| BiLSTM baseline, validation | 61.28% | 37.40% | 46.45% |
| Paper (ANER, WikiFANE Gold) | 90.50% | 87.00% | 88.70% |

Comparison with the paper: recall is +0.90 points higher, precision is -5.70 points lower, and F1 is -2.37 points lower.
The comparison is approximate: the paper uses a different and much larger dataset (WikiFANE Gold, about 500K tokens, 50 classes).

**Training behaviour (AraBERT).** Validation loss was lowest at epoch 3 (0.2225). Validation F1 peaked at epoch 9 (0.8361). At epoch 10 the training loss reached 0.0052 while the validation loss rose to 0.2792, which indicates mild overfitting with a stable validation F1.
The best checkpoint (epoch 9, `checkpoint-630`) is the one evaluated on the test set and saved.

**Baseline behaviour.** The BiLSTM scores well on frequent, regular types such as `DATE` (F1 0.78) and fails on rare types such as `CARDINAL`, `FAC`, `LOC` and `MONEY` (F1 0.00). It is trained from scratch on about 1.1K sentences, has about 0.88M parameters, and has no pretrained knowledge of Arabic.

## Dataset

<!-- TODO: write the dataset name, source link, and license here. -->
**Dataset:** `<DATASET NAME>` (`<SOURCE LINK>`). Arabic NER corpus with **nested** annotations and **21 entity types**.

| Split | Sentences | Words |
|---|---|---|
| Train | 1,115 | 18,537 |
| Validation | 159 | 2,687 |
| Test | 357 | 5,227 |

- **Entity types (21):** CARDINAL, CURR, DATE, EVENT, FAC, GPE, LANGUAGE, LAW, LOC, MONEY, NORP, OCC, ORDINAL, ORG, PERCENT, PERS, PRODUCT, QUANTITY, TIME, UNIT, WEBSITE.
- **Labels (42):** 21 types x {B-, I-} + `O`.
- **Nested annotations (train):** 755 of 18,537 words (4.07%) carry more than one label, spread over 395 of 1,115 sentences.
- **Class imbalance:** `O` is 65% of the words. Several types have fewer than 10 training examples (e.g. `PERCENT`, `QUANTITY`, `CURR`, `UNIT`, `PRODUCT`).

The `Data/` folder holds the original nested files and `Flat/` holds the flattened version used for training.

## Preprocessing

All steps are in `Flat/ANER_AraBERT_pipeline.ipynb`.

1. **Flattening (section 1.2).** Each word keeps its **first** label only, so every word has exactly one label. The word count is verified to be unchanged (18,537 / 2,687 / 5,227).
2. **BIO validation (1.2 to 1.4).** One invalid sequence found in the training set (`الفرنسي  I-FAC` without a preceding `B-FAC`) and corrected to `B-FAC`.
3. **Text normalization (section 3).**
   - Unicode NFKC normalization (e.g. presentation forms such as `ﻻ` become `لا`).
   - Removal of diacritics (162 distinct diacritized words were all mapped to `[UNK]` by the tokenizer before cleaning, and 0 afterwards).
   - Removal of tatweel (`ـ`).
   - Persian letters mapped to Arabic ones (`ی` -> `ي`, `ک` -> `ك`, `گ` -> `ك`).
   - `/` replaced with `-` (`/` is unknown to the tokenizer).
   - Result: **0 unknown words** in train, validation and test.
4. **Label mapping (section 4).** Labels are collected from the three splits together (42 labels), so a label that appears only in validation (`I-CURR`) still has an id.
5. **Subword alignment (section 5).** The label goes on the **first** subword of each word. Remaining subwords and `[CLS]` / `[SEP]` get `-100`, which the loss ignores.
6. **Padding (section 6).** Sequences are padded to 216, the longest training sequence (average length is about 21).

## Models

### AraBERT (main model)
`aubmindlab/bert-base-arabertv02` (BERT-base, 12 layers, hidden size 768, about 110M parameters) with a token-classification head: `Linear(768 -> 42)`, softmax and cross-entropy loss.

### BiLSTM (baseline)
`Embedding(6331, 100)` -> `BiLSTM(hidden=128)` -> `Dropout(0.3)` -> `Linear(256 -> 42)`.
Word-level vocabulary built from the training set, 879,414 parameters, trained from scratch.

## Training Configuration

| Setting | AraBERT | BiLSTM |
|---|---|---|
| Epochs | 10 | 10 |
| Learning rate | 5e-5 (linear decay, no warmup) | 1e-3 |
| Optimizer | AdamW (Trainer default) | AdamW |
| Batch size | 16 | 32 |
| Weight decay | 0.0 | default |
| Max sequence length | 216 | 256 |
| Loss | Cross-entropy (ignores `-100`) | Cross-entropy (ignores `-100`) |
| Model selection | Best validation F1 (checked every epoch) | Last epoch |
| Training steps | 700 | 350 |
| Training time | about 20 min (Colab GPU) | a few minutes |

## Repository Structure

```
.
├── Data/                                   # Original nested dataset
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── Flat/
│   ├── ANER_AraBERT_pipeline.ipynb         # Full pipeline: data, preprocessing, training, evaluation
│   ├── BILSTM.ipynb                        # BiLSTM baseline
│   ├── App.py                              # Gradio demo
│   ├── train_flat.txt / val_flat.txt / test_flat.txt   # Flattened data
│   ├── arabert-ner-fixed216-final/         # Fine-tuned model + tokenizer
│   └── BILSTM/                             # Baseline weights, vocabulary, label map, plots
├── ANER_Paper_Summary.pdf                  # Summary of the reference paper
├── Arabic NER with AraBERT.pptx            # Presentation
├── Result.docx                             # Results and comparison with the paper
├── requirements.txt
└── README.md
```

## Setup and Usage

### 1. Install
```bash
git clone <REPO URL>
cd Deep_Learning_Project
pip install -r requirements.txt
```

### 2. Get the model weights
`model.safetensors` is stored with **Git LFS**. Downloading the repository as a ZIP gives only a tiny pointer file, so use git:
```bash
git lfs install
git lfs pull
```
Alternatively, re-train the model (step 4) and place the saved folder in `Flat/`.

### 3. Run the demo
```bash
python Flat/App.py
```
Open `http://127.0.0.1:7860`, type an Arabic sentence and click **Tag entities**.
To use a model stored elsewhere:
```bash
MODEL_DIR=/path/to/arabert-ner-fixed216-final python Flat/App.py
```
Try: `زار الرئيس الأمريكي جامعة بيرزيت في فلسطين`

### 4. Re-train AraBERT
Use a GPU (Google Colab works).
1. Upload `Data/train.txt`, `Data/val.txt` and `Data/test.txt` next to `Flat/ANER_AraBERT_pipeline.ipynb`. The notebook reads them by these names and creates the `*_flat.txt` files itself.
2. Run all cells in order. Training takes about 20 minutes.
3. The model is saved to `./arabert-ner-fixed216-final`.

### 5. Re-run the baseline
Open `Flat/BILSTM.ipynb`, define `TRAIN_PATH`, `VALID_PATH` and `TEST_PATH` in the first code cell (pointing to the `*_flat.txt` files), and run all cells.

## Differences from the Paper

| | Paper (ANER) | This project |
|---|---|---|
| Backbone | AraBERTv0.2-base | AraBERTv0.2-base (same) |
| Head | Fully connected + softmax | Linear + softmax (same) |
| Loss | Cross-entropy | Cross-entropy (same) |
| Epochs | 10 | 10 (same) |
| Dataset | WikiFANE Gold (~500K tokens) | Nested Arabic NER corpus (~26K words) |
| Output labels | 102 (101 classes + non-entity) | 42 (21 types in BIO) |
| Max length | 256 | 216 |
| Split | 80 / 10 / 10 | 68 / 10 / 22 (predefined splits) |
| Arabizi support | Yes (transliteration module) | No |

## Limitations and Future Work

- **Nested entities are lost.** Flattening keeps only the first label, so a word such as `الأسد` inside the organization `مجلس الأمن ضد الأسد` is tagged only as part of the organization. A multi-label output head would address this.
- **Rare types** have very few examples and are rarely predicted correctly. `I-CURR` and `I-UNIT` have no training examples after flattening.
- **Small dataset** (about 26K words) compared with the paper.
- **Mild overfitting** after epoch 3; early stopping could shorten training.
- No Arabizi support and no dialect-specific handling.

## References

- Reference paper: *ANER: Arabic and Arabizi Named Entity Recognition using Transformer-Based Approach*, IEEE, 2023.
- Antoun, Baly, Hajj. *AraBERT: Transformer-based Model for Arabic Language Understanding*, 2020. Model: [`aubmindlab/bert-base-arabertv02`](https://huggingface.co/aubmindlab/bert-base-arabertv02).
- `seqeval` for entity-level evaluation, Hugging Face `transformers` for training.
