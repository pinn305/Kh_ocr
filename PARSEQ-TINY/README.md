# Khmer Handwritten Text Recognition (PARSeq-tiny encoder + autoregressive decoder)

Line-level recognition of Khmer handwriting: the input is an image of **one handwritten text line** (or word) and the output is the recognised Khmer text. The image encoder is the ViT of **PARSeq-tiny**, pretrained on scene text and fully fine-tuned; the text decoder is a small autoregressive Transformer trained from scratch and decoded with **beam search**.

---

## Architecture

```
image 64×512 → ViT encoder (PARSeq-tiny, 12 layers) → 1-layer Transformer decoder (cross-attention) → beam search (width 10)
```

- **Encoder**: PARSeq-tiny ViT — patch 4×8, dim 192, 12 layers, 3 heads, no class token. Pretrained position grid 8×16 resampled to 16×32 (64×256 input) and then 16×64 (64×512 input). 5.55M params.
- **Decoder**: one pre-norm block — causal self-attention (6 heads) → cross-attention to the 1,024 image patches → FFN 192→768→192 (GELU); RMSNorm, learned position embedding (82 positions), linear head over 188 tokens. 0.68M params.
- **Tokenizer**: 184 characters (89 Khmer, 52 Latin, 10 digits, 33 other) + `<s> </s> <pad> <unk>`.
- **Total**: 6.24M parameters.

---

## Datasets

1. **Gold dataset** (`khmer_hw_ocr_v1.0_gold`) — handwritten lines, split by writer: train 1,606 / val 194 / test 217. Must be added as a **private** Kaggle dataset. 35 training lines with characters outside the vocabulary or longer than 80 characters are dropped.
2. **Words dataset** (`khmer_ocr_dataset`) — SoyVitou and LaySopanha handwritten words/phrases plus printed words, each with its own split (`train.csv`, `validation.csv`, `test.csv`, `charset.txt`, `images/`).

Validation and test sources: **gold** (lines), **laysopanha**, **soyvitou**. Printed words are used for training only.

### Label cleaning

Unicode NFC, zero-width characters removed (`U+200B–U+200D`, `U+FEFF`), subscript DA (`U+17D2 U+178A`) normalised to subscript TA (`U+17D2 U+178F`), whitespace collapsed.

### Image preprocessing

- Resize to height 64 keeping the aspect ratio, pad the right side with white (only images wider than the input are squeezed); RGB, normalised to [-1, 1] as in PARSeq.
- Training augmentation: random affine (rotation ±3°, shear, scale 0.85–1.05, translation), elastic distortion, perspective, stroke thickening/thinning, colour jitter, Gaussian blur, random greyscale.

---

## Training

Two stages, both with AdamW (β 0.9/0.95, weight decay 0.05 on weight matrices only), OneCycleLR (10% warm-up, cosine), peak LR 3e-4 (encoder) / 1e-3 (decoder) × `lr_scale`, gradient clipping 1.0, bf16 autocast, label smoothing 0.1, batch 32, and an **EMA** of the weights (decay 0.999) that is validated and saved.

| Stage | Model | Input | Data mix per batch | Epochs | LR scale | Validation (model selection) |
|---|---|---|---|---|---|---|
| 1 | `run2` (baseline) | 64×256 | handwritten words 70%, printed 30% | 60 | 1.0 | word val (743) |
| 2 | `gold512_e80` (**final**) | 64×512 | gold lines 50%, handwritten words 35%, printed 15% | 80 | 0.3 | gold val (194) |

Stage 2 starts from the stage-1 model. The mix is kept with a `WeightedRandomSampler`. The best epoch is chosen by greedy validation CER (stage 1: epoch 58 of 60; stage 2: epoch 57 of 80). Beam width 10 and length normalisation 1.0 were chosen on gold val. **The test sets were never used for any choice.**

Training time on a laptop RTX 3050 (4 GB): stage 1 ≈ 53 min, stage 2 ≈ 1 h.

---

## Metrics

All metrics are **corpus-level percentages**:

| Metric | Description |
|---|---|
| **CER** | Character error rate per Unicode code point, spaces included |
| **WER** | Word error rate on words from the `khmer-nltk` segmenter (Khmer writes no spaces between words) |
| **WER_space** | Error rate on space-separated tokens (closer to a phrase error rate); reported in the notebook for comparison |
| **ClusterCER** | Error rate over Khmer clusters (base character + coeng subscripts + vowel/diacritic signs) |
| **Exact** | Exact-match rate of the whole line |

**ALL** pools gold + handwritten words; **words_handwritten** pools LaySopanha + SoyVitou.

---

## Results

Beam search (width 10), in %:

|    | set | model | source | decoder | N | CER | WER | ClusterCER | Exact |
|---:|---|---|---|---|---:|---:|---:|---:|---:|
| 0 | val | baseline | ALL | beam10 | 937 | 24.50 | 49.99 | 31.31 | 44.40 |
| 1 | val | baseline | gold | beam10 | 194 | 47.46 | 79.67 | 57.94 | 6.70 |
| 2 | val | baseline | laysopanha | beam10 | 397 | 9.74 | 29.71 | 14.11 | 52.64 |
| 3 | val | baseline | soyvitou | beam10 | 346 | 11.57 | 37.15 | 15.29 | 56.07 |
| 4 | val | baseline | words_handwritten | beam10 | 743 | 10.31 | 32.11 | 14.53 | 54.24 |
| 5 | test | baseline | ALL | beam10 | 922 | 27.97 | 52.87 | 34.23 | 38.61 |
| 6 | test | baseline | gold | beam10 | 217 | 53.97 | 84.83 | 65.15 | 6.91 |
| 7 | test | baseline | laysopanha | beam10 | 398 | 10.50 | 30.55 | 14.71 | 50.75 |
| 8 | test | baseline | soyvitou | beam10 | 307 | 13.26 | 36.74 | 15.81 | 45.28 |
| 9 | test | baseline | words_handwritten | beam10 | 705 | 11.49 | 32.74 | 15.16 | 48.37 |
| 10 | val | final (gold512_e80) | ALL | beam10 | 937 | 11.81 | 32.37 | 15.77 | 47.17 |
| 11 | val | final (gold512_e80) | gold | beam10 | 194 | 16.83 | 38.93 | 21.31 | 20.62 |
| 12 | val | final (gold512_e80) | laysopanha | beam10 | 397 | 7.49 | 25.03 | 10.72 | 53.65 |
| 13 | val | final (gold512_e80) | soyvitou | beam10 | 346 | 11.41 | 35.47 | 15.09 | 54.62 |
| 14 | val | final (gold512_e80) | words_handwritten | beam10 | 743 | 8.70 | 28.41 | 12.29 | 54.10 |
| 15 | test | final (gold512_e80) | ALL | beam10 | 922 | **12.84** | **33.89** | **17.12** | **41.87** |
| 16 | test | final (gold512_e80) | gold | beam10 | 217 | **19.46** | **45.98** | **25.48** | **14.75** |
| 17 | test | final (gold512_e80) | laysopanha | beam10 | 398 | 7.85 | 24.62 | 11.33 | 52.76 |
| 18 | test | final (gold512_e80) | soyvitou | beam10 | 307 | 10.06 | 29.30 | 12.90 | 46.91 |
| 19 | test | final (gold512_e80) | words_handwritten | beam10 | 705 | 8.64 | 26.28 | 11.97 | 50.21 |

- The baseline was trained on words only; fine-tuning on the gold lines (stage 2) cuts gold test CER from 53.97% to 19.46% and also improves the word sets.
- Beam search vs greedy (final model, gold val): CER 16.83% vs 20.29%.

---

## Usage

### Kaggle notebook

1. Add the datasets with **+ Add Input**: `khmer_hw_ocr_v1.0_gold` (**private** — do not make it public or redistribute it) and `khmer_ocr_dataset`.
2. To reproduce the reported results without training, also add the checkpoint folder (`run2/` and `gold512_e80/`, each with `best_hw_model.pt` and `train.log`; 25 MB per model, shared separately by the author).
3. Settings → Accelerator: **GPU (T4 or P100)**. Internet on for the first run (installs `khmer-nltk`; stage 1 downloads the PARSeq-tiny weights).
4. **Run All**. Folders are found automatically under `/kaggle/input`; set `GOLD_DIR` / `WORDS_DIR` / `WEIGHTS_DIR` in the config cell to override.

The `TRAIN` switch in the config cell:

| `TRAIN` | What the notebook does |
|---|---|
| `False` (default) | Loads the two saved checkpoints, prints their original training logs and validation curves, and evaluates them. **The outputs saved in the notebook come from this mode.** |
| `True` | Trains both stages from scratch, then evaluates the new models. Results will differ slightly from the table above. |

### Single-image inference

After the evaluation cell has run:

```python
text = read_line('path/to/line.png')            # beam search, width 10
text = read_line('path/to/line.png', beam=1)    # greedy (faster)
```

---

## Outputs

Written to `/kaggle/working`:

| File | Contents |
|---|---|
| `results.csv` | All metrics (val + test, per source, both models), percentages, including `WER_space` |
| `test_predictions.csv` | Test references and predictions of both models (UTF-8 BOM; contains gold text — keep private) |
| `training_curves.png` | Greedy validation CER per epoch of both stages |
| `run2/`, `gold512_e80/` | Only with `TRAIN = True`: `best_hw_model.pt` and `train.log` of each stage |

---

## Notebook cells

1. **Configuration** — `TRAIN`, beam settings, stage settings, dataset paths
2. **Imports and data discovery**
3. **Data** — gold lines and word sets
4. **Tokenizer and model** — `CharTokenizer`, `ImageEncoder`, `TextDecoder`, `OCRModel`
5. **Preprocessing and augmentation** — `ResizePad`, `make_transforms`, `CsvDataset`
6. **Decoding and metrics** — `greedy_decode`, `beam_decode`, `text_metrics`
7. **Training** — `train_stage` (or the saved models' logs) and validation curves
8. **Final evaluation** — results table, example predictions (public test sets only), speed
9. **Single image** — `read_line`

---

## References

- **PARSeq**: Bautista & Atienza, *"Scene Text Recognition with Permuted Autoregressive Sequence Models"* (ECCV 2022), [arXiv:2207.06966](https://arxiv.org/abs/2207.06966) — source of the pretrained encoder (`parseq_tiny`).
- **ViT**: Dosovitskiy et al., *"An Image is Worth 16x16 Words"* (ICLR 2021).
- **Transformer**: Vaswani et al., *"Attention Is All You Need"* (NeurIPS 2017).
- **Datasets**: SoyVitou Khmer handwriting (Hugging Face), [LaySopanha Khmer-Handwritten-Dataset](https://github.com/LaySopanha/Khmer-Handwritten-Dataset).

---

## License / data policy

The gold dataset (`khmer_hw_ocr_v1.0_gold`) is **private**, for this course only, and must not be made public or redistributed. The notebook shows only aggregate metrics for it; example predictions come from the public SoyVitou / LaySopanha test sets.
