# Khmer HTR — Zero-Shot Baseline with Netra-OCR

[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/)

A baseline evaluation notebook that runs an **off-the-shelf Khmer OCR model (Netra-OCR, trained on printed Khmer)** on handwritten Khmer validation and test sets — **no training or fine-tuning**. The scores show how far a printed-text model is from handwriting models.

---

## 📋 Overview

| | |
|---|---|
| **Task** | Khmer handwritten text recognition (HTR) |
| **Model** | [Netra-OCR](https://huggingface.co/Netra-Lab/Netra-OCR) — pretrained on printed Khmer |
| **Training** | None (zero-shot inference only) |
| **Splits** | `val` and `test` (train is never loaded) |
| **Metrics** | CER, Cluster CER, WER, Exact Match |
| **Runtime** | ~5 min on CPU (~0.15 s/line, ~1,860 lines) |

---

## 🗂️ Datasets

Two datasets are used (attached via *Add Data* on Kaggle):

1. **Gold line dataset** — line-level handwritten Khmer with `metadata.csv` per split. *Keep private (course-only data).*
2. **Word/phrase dataset** (`khmer_ocr_dataset`) — `validation.csv` / `test.csv` with `images/`.

| Split | Group | Source | N |
|---|---|---|---|
| val | gold_lines | gold | 194 |
| val | words | laysopanha | 397 |
| val | words | soyvitou | 346 |
| test | gold_lines | gold | 217 |
| test | words | laysopanha | 398 |
| test | words | soyvitou | 307 |

---

## 🚀 Quick Start (Kaggle)

1. **Add Data** — attach both datasets.
2. **Settings → Internet: On** — needed once to `pip install` and download the model from Hugging Face.
3. **Accelerator: None (CPU)** — sufficient for ~900 short lines.
4. **Run all cells.**

```bash
pip install -q "netra-ocr[cpu]" rapidfuzz
```

---

## ⚙️ Configuration

Edit the `CONFIG` block in the second code cell:

| Variable | Default | Description |
|---|---|---|
| `MODEL_NAME` | `"Netra-OCR (zero-shot)"` | Label shown in results |
| `MODEL_URI` | `"hf://Netra-Lab/Netra-OCR/recognition"` | Hugging Face model URI |
| `DEVICE` | `"cpu"` | `"cpu"` / `"cuda"` / `"auto"` |
| `GOLD_DIR` | auto-detected | Set manually if detection fails |
| `OCR_DIR` | auto-detected | Set manually if detection fails |
| `DECODER` | `"default"` | Value in the `decoder` column |
| `WORDS_LABEL` | `"words_hand"` | Name of the all-words row |
| `MAX_ROWS` | `None` | e.g. `30` for a quick smoke test |

---

## 🧹 Text Normalization

Reference and prediction go through the **same** cleaning:

- Unicode **NFC**
- Zero-width characters removed (`\u200b`, `\u200c`, `\u200d`, `\u2060`, `\ufeff`)
- Subscript ដ → ត (`\u17d2\u178a` → `\u17d2\u178f`) — they look identical
- Curly quotes / dashes normalized
- Whitespace collapsed

Without this, visually identical strings would be counted as errors.

---

## 📊 Metrics

| Metric | Definition |
|---|---|
| **CER** | Character edit distance / reference characters (corpus level) |
| **Cluster CER** | Same, but a Khmer cluster (base + subscripts + vowel signs, e.g. `ស្ត្រី`) counts as one unit. Stricter. |
| **WER** | Whitespace-separated tokens. Rough — Khmer lines have few spaces. |
| **Exact** | Whole line identical |

All error rates are **corpus level, in percent**.

---

## 📈 Results

### Validation & Test

| Set | Source | N | CER | WER | Cluster CER | Exact |
|---|---|---|---|---|---|---|
| val | **ALL** | 937 | 52.66 | 166.10 | 72.16 | 14.19 |
| val | gold | 194 | 51.71 | 163.69 | 70.52 | 0.00 |
| val | soyvitou | 346 | 47.52 | 119.33 | 59.14 | 30.06 |
| val | laysopanha | 397 | 55.83 | 222.17 | 81.04 | 7.30 |
| val | words_hand | 743 | 53.25 | 167.53 | 73.20 | 17.90 |
| test | **ALL** | 922 | 48.37 | 147.99 | 64.29 | 11.82 |
| test | gold | 217 | 50.90 | 155.88 | 67.66 | 1.38 |
| test | soyvitou | 307 | 34.30 | 88.42 | 41.31 | 26.71 |
| test | laysopanah | 398 | 53.73 | 208.79 | 76.65 | 6.03 |
| test | words_hand | 705 | 46.77 | 143.30 | 62.22 | 15.04 |

### Gold test lines by legibility

| Subset | N | CER | WER | Cluster CER | Exact |
|---|---|---|---|---|---|
| clear | 186 | 52.12 | 151.20 | 68.53 | 1.61 |
| partly unclear | 31 | 43.74 | 190.32 | 62.34 | 0.00 |

### Gold test lines by script

| Subset | N | CER | WER | Cluster CER | Exact |
|---|---|---|---|---|---|
| khmer | 215 | 50.78 | 154.69 | 67.33 | 1.40 |
| mixed | 2 | 62.86 | 242.86 | 100.00 | 0.00 |

---

## 🔍 Error Analysis

The notebook prints the **worst 10 lines** and **best (non-trivial) 10 lines** by per-row CER, plus a CER / Cluster CER bar chart for the test set.

Typical failures of a printed-text model on handwriting:

- **Numeric hallucination** — e.g. `ពេញលេញ` → `៩៤៣៩៨៩៧៥ )`
- **Script confusion** — Latin/digits mixed with Khmer
- **Cluster splitting/merging** — subscript consonants misread
- **Punctuation noise** — stray `! , )` inserted

---

## 📁 Outputs

Written to `/kaggle/working/results/`:

```
results/
├── predictions/
│   └── netra_ocr_predictions.csv   # per-line ref, pred, normalized text, edit counts
├── evaluation_netra_baseline.csv   # summary table
└── netra_baseline_cer.png          # CER / Cluster CER bar chart
```

`netra_ocr_predictions.csv` columns:

`set, file_name, group, source, text, pred_raw, ref_norm, hyp_norm, e_char, n_char`

---

## 📦 Requirements

```
netra-ocr[cpu]
rapidfuzz
```

Also uses: `numpy`, `pandas`, `matplotlib`, `tqdm`, `Pillow` (pre-installed on Kaggle).

---

## 🧩 Notebook Structure

| Section | Contents |
|---|---|
| **0. Setup** | Config, imports, output dirs |
| **1. Load splits** | Auto-detect dataset roots, load `val`/`test` |
| **2. Metrics** | Normalization, cluster tokenizer, `row_stats`, `summarise` |
| **3. Load model** | `Recognizer(MODEL_URI)`, RGB-retry wrapper, smoke test |
| **4. Inference** | Run on all lines, save predictions |
| **5. Results** | Summary tables, legibility/script breakdown, bar chart |
| **6. Error analysis** | Worst/best lines |

---

## ⚠️ Notes

- Some images are RGBA / palette / grayscale — the loader retries with a plain RGB PNG copy if inference fails.
- Failed inferences are scored as **empty strings** and counted separately (`0 failed` in the reference run).
- Normalization is applied to **both** reference and prediction so visually identical strings aren't counted as errors.
- Train split is **never loaded**.

---

## 📄 License

Datasets are course-only — keep the gold dataset **private**. Model weights are subject to the [Netra-OCR](https://huggingface.co/Netra-Lab/Netra-OCR) license.
