# Khmer Handwritten Text Recognition

Line-level recognition of Khmer handwriting: the input is an image of **one handwritten
text line** and the output is the recognised Khmer text.

We compare a zero-shot OCR model (Netra-OCR) with our own **ResNet + Transformer + CTC**
model in three versions: plain baseline, with pretraining, and with data augmentation.

- **Trained model (Hugging Face):** https://huggingface.co/RaneChoeun/khmer-htr-resnet-transformer-ctc
- **Source code (GitHub):** https://github.com/Choeunrane/khmer-handwriting-recognition

---

## Results (official test set, 217 lines)

| Model | Training on our data | CER | WER |
|---|---|---|---|
| Netra-OCR (zero-shot) | none | 50.92% | 155.88% |
| ResNet + Transformer + CTC (baseline) | yes | 27.74% | 92.29% |
| + Pretraining, then fine-tuning | yes | 22.87% | 88.25% |
| **+ Data augmentation (best model)** | yes | **19.70%** | **83.62%** |

- **CER** (character error rate) = (substitutions + deletions + insertions) / number of reference characters.
- **WER** (word error rate) is computed on words separated by spaces. Khmer text has few spaces,
  so each "word" is a long chunk and one wrong character makes the whole chunk wrong. This is why
  WER is much higher than CER, and why it can be above 100% for the zero-shot model.
- All models are evaluated on the **same 217 test lines**. The test set is used only for the final report.
- The best epoch is chosen with the validation set only.

The best model is the **augmented** ResNet + Transformer + CTC model. Pretraining on the extra
word-level data did not beat augmentation alone.

---

## Repository structure

Each team member works in their own folder.

```
khmer-handwriting-recognition/
├── README.md
├── requirements.txt
├── .gitignore
├── dataset/
│   └── README.md                  how to get the data (the data is not stored here)
├── RESTNET-TRANSFORMER-CTC/       ResNet + Transformer + CTC notebook (Choeun Rane)
├── (folders of the other team members)
├── results/
│   ├── predictions/
│   │   └── test_predictions.csv   test predictions of the best model
│   └── evaluation.csv             CER / WER of all models
├── demo/
│   └── app.py                     Streamlit demo
└── reports/
    └── project_paper.pdf
```

The Netra-OCR zero-shot baseline and the ResNet baseline / pretraining experiments are
also included as notebooks in this repository.

---

## Dataset

The data is **not stored in this repository** (too large for GitHub).

| Dataset | Use | Size |
|---|---|---|
| `khmer_hw_ocr_v1.0_gold` | training, validation and testing | 1,606 train / 194 validation / 217 test lines |
| `khmer_ocr_dataset` | extra data, used only for pretraining | see `dataset/README.md` |

Each split folder contains the line images and a `metadata.csv` with the columns
`file_name`, `text`, `writer_id`, `script` and `legibility`.

Add the dataset to a Kaggle notebook as an input, or download it and place it in `dataset/`
(this folder is ignored by Git). Then set `DATA_DIR` in the first cell of the notebook, for example:

```python
DATA_DIR = "/kaggle/input/datasets/<owner>/khmer-ocr/khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold"
```

Labels are normalised with Unicode **NFC** before training and evaluation.

---

## Model

**ResNet + Transformer + CTC** (the same architecture in all three versions):

1. **Preprocessing:** grayscale, resize to height 128 while keeping the aspect ratio, normalise to [-1, 1].
2. **ResNet-34 encoder:** one-channel input; the strides of the last two stages are changed to `(2, 1)`
   to keep the width (time) resolution; the height is averaged to one row.
3. **Transformer encoder:** 4 layers, 8 heads, model size 256, feed-forward size 1024, sinusoidal positional encoding.
4. **CTC head:** a linear layer over the character vocabulary (156 characters in the training labels plus blank and unknown).
5. **Decoding:** greedy CTC decoding, then NFC normalisation.

| Version | What is different |
|---|---|
| Baseline | plain training on the gold training lines |
| Augmented (best model) | adds data augmentation, 70 epochs |
| Pretrained | pretrains on the extra dataset, then fine-tunes on the gold lines |

The checkpoint with the lowest **validation CER** is kept in each experiment.

---

## How to train

1. Open the notebook in the `RESTNET-TRANSFORMER-CTC` folder in Kaggle and turn on a **GPU**.
2. Add the Khmer OCR dataset as input and check `DATA_DIR` in the first cell.
3. Run all cells (use **Save Version -> Save & Run All** to keep the output files).
4. The best checkpoint is saved as `best_resnet_transformer_ctc_aug.pth` and the vocabulary as `vocab.json`.

## How to evaluate

The last cells of the notebook load the best checkpoint and evaluate it on the **official test set**.
They print CER and WER and save `test_predictions.csv`.

To evaluate **without training**, download the weights from Hugging Face:

```python
import json, torch
from huggingface_hub import hf_hub_download

repo = "RaneChoeun/khmer-htr-resnet-transformer-ctc"
weights = hf_hub_download(repo, "best_resnet_transformer_ctc_aug.pth")
vocab = json.load(open(hf_hub_download(repo, "vocab.json"), encoding="utf-8"))

# ResNetTransformerCTC is defined in the notebook of the RESTNET-TRANSFORMER-CTC folder
# and in demo/app.py
model = ResNetTransformerCTC(num_classes=len(vocab), dropout=0.25)
model.load_state_dict(torch.load(weights, map_location="cpu"))
model.eval()
```

Then run the evaluation cells of the notebook on the test split.

## Test predictions

`results/predictions/test_predictions.csv` contains the predictions of the best model
on the 217 test lines:

| line_id | predicted_text |
|---|---|
| image file name of the line | recognised Khmer text |

`results/evaluation.csv` summarises the CER and WER of all models.

---

## Demo

A small web app: upload an image of one handwritten Khmer line, click **Recognize text**,
and the recognised text is shown. The model is downloaded automatically from Hugging Face.

```bash
pip install -r requirements.txt
streamlit run demo/app.py
```

The demo works on a clear, **cropped line**. It does not detect or split lines from a full page.

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 or newer is recommended. A GPU is needed only for training.

---

## Limitations and future work

- Small dataset (1,606 training lines, 194 validation lines), so small score differences may be noise.
- WER is computed on space-separated tokens, which is very strict for Khmer.
- Greedy CTC decoding only, with no language model.
- The demo works on single cropped lines, not on full pages.

Future work: a larger line-level pretraining corpus, a Khmer language model for decoding,
word-segmented WER, and a line-detection step for full pages.

---

## Team

- Im Sreypin
- Ouk Vatana
- Chhorn Sothea
- Kim Solida
- Choeun Rane

Course project, Cambodia Academy of Digital Technology (CADT).
