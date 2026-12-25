# Khmer Handwritten Text Recognition (line level)

Final project, Computer Vision (CADT). A line image goes in, its Khmer / Latin / mixed transcription comes out.

## Model
TrOCR's pretrained image encoder (`microsoft/trocr-base-handwritten`, ViT) + a multilingual `xlm-roberta-base`
decoder with new cross-attention layers. The stock TrOCR tokenizer cannot produce Khmer, so the decoder was replaced.
Input lines are padded to a square (aspect ratio kept). Decoder word embeddings are frozen to save GPU memory.
Baseline: Netra-OCR run zero-shot (printed-Khmer model).

## Data
- **B: `khmer_hw_ocr_v1.0_gold`** is the class dataset. Its **test split is the official test set** (headline results).
- **A: `khmer_ocr_dataset`** is extra handwritten data. Its test split is reported as a secondary result.
- Cleaning: NFC normalization, empty/over-long labels and missing images removed, images that also appear in any
  validation/test split removed, exact duplicates removed. Counts are written to `models/TrOCR/results/dataset_stats.json`.

| Dataset | train | val | test |
|---|---|---|---|
| A | FILL | FILL | FILL |
| B | FILL | FILL | FILL |

Lines actually used for training: A = FILL, B = FILL.

## Layout
```
models/baseline/baseline.ipynb   zero-shot Netra-OCR on the test sets
models/TrOCR/TrOCR.ipynb         training, evaluation, error analysis (run on Colab, T4 GPU)
models/TrOCR/predictions/        test_predictions.csv  (line_id, predicted_text)
models/TrOCR/results/            metrics JSON, error CSV
demo/app.py                      Gradio demo
```
`dataset/` and `checkpoints/` are not in git.

## How to run
1. Put the two dataset zips in the root of Google Drive (`khmer_ocr_dataset.zip`, `khmer_hw_ocr_v1.0_gold.zip`).
2. Open `models/TrOCR/TrOCR.ipynb` in Colab (GPU runtime) and run the cells in order. It unzips the data, trains,
   saves the best model by validation CER, evaluates, and writes the predictions CSV.
3. Open `models/baseline/baseline.ipynb` in a separate Colab session and run all cells.
4. Demo: `MODEL_PATH=YOUR_USERNAME/khmer-trocr python demo/app.py`

## Evaluation
CER (main) and WER on the test set, with NFC normalization on both prediction and label. CER is also reported
separately for Khmer, Latin and mixed lines. WER splits on spaces, and Khmer has few spaces, so WER is only a rough guide.

## Results
| Model | Test set | CER | WER | CER Khmer | CER Latin | CER mixed |
|---|---|---|---|---|---|---|
| Netra-OCR (zero-shot) | B test | | | | | |
| TrOCR (A+B) | B test | | | | | |

Model weights: https://huggingface.co/YOUR_USERNAME/khmer-trocr
