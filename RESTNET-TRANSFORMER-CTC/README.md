# Khmer Handwritten Text Recognition

Line-level recognition of Khmer handwriting: the input is an image of **one handwritten text line** and the output is the recognised text.

We compare a zero-shot OCR model (Netra-OCR) with our own **ResNet + Transformer + CTC** model, trained as a baseline, with data augmentation, and with pretraining.

- **Trained model (Hugging Face):** [https://huggingface.co/RaneChoeun/khmer-htr-resnet-transformer-ctc](https://huggingface.co/RaneChoeun/Restnet-Transform-CTC)
- **Source code (GitHub):** [https://github.com/Choeunrane/khmer-handwriting-recognition](https://github.com/Choeunrane/Khmer-OCR-Project)

## Results (official test set, 217 lines)

| Model | Training on our data | CER | WER |
|---|---|---|---|
| Netra-OCR (zero-shot) | none | 50.92% | 155.88% |
| ResNet + Transformer + CTC (baseline) | yes | 27.74% | 92.29% |
| + Pretraining, first attempt | yes | 22.87% | 88.25% |
| + Data augmentation | yes | 19.70% | 83.62% |
| **+ Improved pretraining, then fine-tuning (best model)** | yes | **13.19%** | **77.65%** |

Best model by script:

| Script | Lines | CER | WER |
|---|---|---|---|
| Khmer | 215 | 13.14% | 76.95% |
| Mixed | 2 | 18.57% | 128.57% |

The test set has no Latin-only lines.

- **CER** (character error rate) = (substitutions + deletions + insertions) / number of reference characters.
- **WER** (word error rate) is computed on words separated by spaces. Khmer text has few spaces, so each "word" is a long chunk and one wrong character makes the whole chunk wrong. This is why WER is much higher than CER, and why it can exceed 100%.
- The best epoch is chosen with the validation set only. The test set is used only for reporting.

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
│   └── app.py                     Gradio demo
└── reports/
    └── project_paper.pdf
```

The Netra-OCR zero-shot baseline and the ResNet baseline / pretraining experiments are also included as notebooks in this repository.

## Dataset

The data is not stored in this repository (too large for GitHub).

| Dataset | Use | Size |
|---|---|---|
| `khmer_hw_ocr_v1.0_gold` | training, validation and testing | 1,606 train / 194 validation / 217 test lines |
| Extra data (handwritten and printed) | pretraining only | 11,491 lines |

Each gold split folder contains the images and a `metadata.csv` with the columns `file_name`, `text`, `writer_id`, `script` and `legibility`. For the sources of the extra data, see `dataset/README.md`.

Add the dataset to a Kaggle notebook as an input, or download it into `dataset/` (ignored by Git). Then set `DATA_DIR` in the notebook, for example:

```python
DATA_DIR = "/kaggle/input/datasets/<owner>/khmer-ocr/khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold"
```

Labels are normalised with Unicode NFC before training and evaluation.

## Model

- **Preprocessing:** grayscale, resize to height 128 keeping the aspect ratio, normalise to [-1, 1].
- **ResNet-34 encoder:** ImageNet initialisation, one-channel input; the last two stages use stride (2, 1) to keep the width (time) resolution; the height is averaged to one row.
- **Transformer encoder:** 4 layers, 8 heads, model size 256, feed-forward size 1024, sinusoidal positional encoding.
- **CTC head:** a linear layer over 158 classes (156 characters from the gold training labels, plus blank and unknown).
- **Decoding:** greedy CTC decoding, then NFC normalisation.

### Training of the best model

1. **Pretraining:** 30 epochs on the 11,491 extra lines.
2. **Fine-tuning:** 60 epochs on the gold training lines, with an exponential moving average (EMA) of the weights.

Both stages use data augmentation (rotation, shear, contrast, stroke thickness, horizontal stretch and noise). The checkpoint with the lowest validation CER is kept.

## How to train

1. Open the notebook in `RESTNET-TRANSFORMER-CTC/` in Kaggle, and turn on a GPU and Internet.
2. Add the datasets as input and check the data paths.
3. Run all cells (use **Save Version → Save & Run All** to keep the output files).

The best checkpoint is saved as `best_resnet_transformer_ctc_pretrained.pth` and the vocabulary as `vocab.json`.

## How to evaluate

The evaluation cells load the best checkpoint and print CER and WER on the official test set.

To evaluate without training, download the weights from Hugging Face. `ResNetTransformerCTC` is defined in the notebook.

```python
import json, torch
from huggingface_hub import hf_hub_download

repo = "RaneChoeun/khmer-htr-resnet-transformer-ctc"
weights = hf_hub_download(repo, "best_resnet_transformer_ctc_pretrained.pth")
with open(hf_hub_download(repo, "vocab.json"), encoding="utf-8") as f:
    vocab = json.load(f)

model = ResNetTransformerCTC(num_classes=len(vocab), dropout=0.15)
model.load_state_dict(torch.load(weights, map_location="cpu"))
model.eval()
```

## Demo

A small web app: upload an image of one handwritten line, click **Submit**, and the recognised text is shown.

1. Install the requirements:

   ```bash
   pip install -r requirements.txt
   ```

2. Download `best_resnet_transformer_ctc_pretrained.pth` and `vocab.json` from Hugging Face into `demo/`.
3. Start the app:

   ```bash
   python demo/app.py
   ```

4. Open http://127.0.0.1:7860.

The demo works on a clear, cropped line. It does not split a full page into lines.

## Installation

`requirements.txt` for the demo and evaluation:

```
torch
torchvision
gradio
pillow
numpy
huggingface_hub
```

Python 3.10 or newer is recommended. A GPU is needed only for training.

## Limitations and future work

- Small gold dataset (1,606 training and 194 validation lines), so small score differences may be noise.
- Only 2 mixed-script test lines and no Latin-only lines, so results for those scripts are not reliable.
- WER on space-separated tokens is very strict for Khmer.
- Greedy CTC decoding only, with no language model.
- **Future work:** a larger line-level pretraining corpus, a Khmer language model for decoding, word-segmented WER, and line detection for full pages.

## Team

- Im Sreypin
- Ouk Vatana
- Chhorn Sothea
- Kim Solida
- Choeun Rane

Computer Vision, Cambodia Academy of Digital Technology (CADT).
