# Khmer Handwritten Text Recognition (TRBA-style)

A PyTorch implementation of a **TRBA-style** model for **Khmer handwritten text recognition**, with an auxiliary CTC head. Trains on a gold line-level dataset and a word-level dataset together, and evaluates them with a single unified protocol so results are comparable across architectures (CRNN+CTC, PARSeq-tiny, ResNet+Transformer+CTC, PaddleOCR SVTR).

---

## Architecture

```
ResNet-34 (to layer3) → BiLSTM → 2-layer Transformer decoder (cross-attention) + auxiliary CTC head
```

- **Backbone**: torchvision ResNet-34, modified to take grayscale input and preserve horizontal resolution (stride `(2,1)` on layers 2–3). ~8.16M params.
- **Encoder head**: linear projection + 2-layer BiLSTM (128 hidden each direction, total 256) with LayerNorm and dropout. ~1.05M params.
- **Decoder**: 2-layer pre-norm Transformer decoder with 8 heads, FFN 1024, KV-cached greedy decoding. ~2.24M params.
- **CTC head**: linear projection to vocabulary, used with weight 0.3 during training and as a fast decoder at inference. ~0.05M params.
- **Total**: ~11.5M parameters (fits a 20M budget; `backbone_layers=4` would exceed it).

---

## Datasets

Two datasets are used together:

1. **Gold dataset** (`khmer_hw_ocr_v1.0_gold`) — line-level handwritten Khmer, must be added as a **private** Kaggle dataset. Contains `train/`, `val/`, `test/` splits with `metadata.csv` each.
2. **Words dataset** (`khmer_ocr_dataset`) — word-level samples from `soyvitou`, `laysopanha`, and `printed` sources, with `train.csv`, `validation.csv`, `test.csv` and an `images/` folder.

Data is auto-discovered under `/kaggle/input`. To override, set `GOLD_DIR` / `WORDS_DIR` in the config cell.

### Label cleaning

- Unicode NFC normalization
- Zero-width characters removed (`U+200B`, `U+200C`, `U+200D`, `U+FEFF`)
- Subscript `DA` (`U+17D2 U+178A`) normalized to subscript `TA` (`U+17D2 U+178F`)
- Whitespace collapsed

### Image preprocessing

- EXIF rotation handled via `ImageOps.exif_transpose`
- Alpha composited onto white
- Converted to grayscale, resized to height 64 (aspect-preserving, capped at width 512)
- Polarity normalization (inverts light-on-dark images) and contrast stretch (75th percentile → white)

---

## Training

### Batch composition

Fixed-share batch sampler keeps the same per-batch composition every step:

| Group | Share |
|---|---|
| Gold lines | 40% |
| Handwritten words (soyvitou + laysopanha) | 40% |
| Printed words | 20% |

With batch size 64, that is roughly `{gold: 25, hand: 26, print: 13}` per batch. Set `CFG['sampler']='weighted'` to use a `WeightedRandomSampler` instead (shares only in expectation).

### Optimization

- **Optimizer**: AdamW with weight decay 0.01 (applied to ndim ≥ 2 params only)
- **LR schedule**: OneCycleLR (`pct_start=0.15`, cosine annealing)
  - Head LR peak: `8e-4`
  - Backbone LR peak: `2e-4` if pretrained weights loaded, else same as head
- **Precision**: AMP (fp16) on CUDA
- **Gradient clipping**: 1.0
- **EMA**: decay 0.999 with warm-up; EMA weights are used for validation, checkpoint saving, and test evaluation
- **Loss**: `CE (label smoothing 0.1) + 0.3 × CTC`
- **Epochs**: 40 × 150 steps/epoch = 6000 steps
- **Batch size**: 64

### Augmentation

Applied only during training:

- Horizontal stretch (0.85–1.15)
- Random affine: rotation ±2.5°, shear ±0.12, translation ±4/±3 px
- Stroke thickening/thinning (Min/Max filter blend)
- Gaussian blur (0.3–1.1)
- Faded ink + grey paper shading
- Uneven illumination (gradient)
- Gaussian noise (σ 2–7)

### Model selection

Validation only — mean of **gold-val CER** and **words-val CER**. The test sets are scored **once**, at the end, from the best checkpoint.

---

## Metrics

All metrics are **corpus-level percentages**:

| Metric | Description |
|---|---|
| **CER** | Character error rate, counting every character including spaces |
| **WER** | Whitespace-token error rate. Khmer is written without spaces between words, so this is close to a line/phrase error rate; reported for completeness |
| **ClusterCER** | Error rate over Khmer grapheme-like clusters (combining marks `U+17B4–U+17D3`, `U+17DD`, and coeng `U+17D2` + following char attach to the previous cluster) |
| **Exact** | Exact-match rate |

`rapidfuzz` is used for edit distance when available; otherwise a pure-Python fallback is used.

---

## Results

Best checkpoint from epoch 38 (val mean CER 10.31%). Test results (%):

| Source | Decoder | N | CER | WER | Cluster CER | Exact |
|---|---|---:|---:|---:|---:|---:|
| ALL | attn | 922 | 10.75 | 62.43 | 15.30 | 40.35 |
| gold | attn | 217 | 16.77 | 82.08 | 23.37 | 12.90 |
| soyvitou | attn | 307 | 9.79 | 54.11 | 13.17 | 41.04 |
| laysopanha | attn | 398 | 5.34 | 46.73 | 8.35 | 54.77 |
| words_handwritten | attn | 705 | 6.94 | 50.74 | 10.32 | 48.79 |
| ALL | ctc | 922 | 11.94 | 67.24 | 18.97 | 35.47 |
| gold | ctc | 217 | 18.05 | 87.28 | 28.16 | 11.06 |
| soyvitou | ctc | 307 | 11.42 | 57.05 | 16.50 | 36.81 |
| laysopanha | ctc | 398 | 6.21 | 53.27 | 11.09 | 47.74 |
| words_handwritten | ctc | 705 | 8.07 | 55.33 | 13.30 | 42.98 |

### Speed (Tesla T4, batch 128, AMP, warm-up excluded)

| Decoder | ms / image |
|---|---:|
| Attention greedy | 1.61 |
| CTC | 0.87 |

### Training curve

Validation CER over 40 epochs (log scale) — the mean curve was used for checkpoint selection. See `result_plots.png` after running.

---

## Usage

### Kaggle notebook

1. Add both datasets to the notebook (`+ Add Input`). `khmer_hw_ocr_v1.0_gold` must be **private** — do not make it public or redistribute it.
2. Settings → Accelerator: **GPU (T4 or P100)**. Internet can stay off.
3. (Optional) Attach any dataset containing a torchvision `resnet34*.pth` file for pretrained weights; it is found automatically. Otherwise the backbone starts from random init (logged).
4. **Run All**. Nothing needs editing. If auto-discovery picks the wrong folder, set `GOLD_DIR` / `WORDS_DIR` in the config cell.

Training takes ~20 minutes on a T4 and peaks at ~1.7 GB GPU memory.

### Single-image inference

After the notebook has run, `read_line` recognises one image file:

```python
text = read_line('path/to/image.png')                # attention decoder (best accuracy)
text = read_line('path/to/image.png', decoder='ctc') # CTC decoder (fastest)
```

---

## Configuration

All knobs live in one cell (`CFG`). Key options:

```python
CFG = dict(
    img_h=64, img_w=512, max_label_len=100,
    backbone='resnet34', backbone_layers=3,      # 3 -> ~11.5M params; 4 adds layer4 (~+13M)
    pretrained=True, pretrained_path=None,
    d_model=256, lstm_hidden=128, lstm_layers=2,
    dec_layers=2, dec_heads=8, dec_ff=1024, dropout=0.1,
    label_smoothing=0.1, ctc_weight=0.3,
    epochs=40, steps_per_epoch=150, batch_size=64,
    lr_head=8e-4, lr_backbone=2e-4,
    weight_decay=0.01, pct_start=0.15, grad_clip=1.0, ema_decay=0.999,
    amp=True, num_workers=3,
    group_share=dict(gold=0.4, hand=0.4, print=0.2),
    sampler='fixed',   # or 'weighted'
    eval_every=2, eval_bs=128,
    allow_test_rerun=False,
    aug=dict(...),
)
```

### Notes

- `allow_test_rerun=False` guards against accidentally scoring the test sets twice in one session. Set to `True` deliberately if you need to re-score.
- `backbone_layers=4` will trigger a warning if total params exceed 20M.
- `sampler='fixed'` gives exactly the configured shares in every batch; `'weighted'` uses `WeightedRandomSampler` (shares only in expectation).

---

## Outputs

Written to `/kaggle/working`:

| File | Contents |
|---|---|
| `best_model.pt` | Best EMA checkpoint: model state, vocab, config, epoch, validation metrics |
| `training_history.csv` | Per-epoch loss, LR, train time, and validation metrics |
| `results.csv` | All metrics (val + test, per source, both decoders), percentages |
| `test_predictions.csv` | Test set references and both decoder predictions (UTF-8 BOM) |
| `speed.json` | Inference speed measurement details |
| `result_plots.png` | Validation CER curve + test CER bar chart |

---

## Repository layout (notebook cells)

1. **Config** — the only cell you may want to edit
2. **Imports, label cleaning, metrics** — `clean_text`, `khmer_clusters`, `score`
3. **Data discovery and loading** — `discover_gold`, `discover_words`, `build_items`
4. **Vocabulary, augmentation, samplers** — `OCRDataset`, `FixedShareBatchSampler`, `augment`
5. **Model** — `MHA`, `DecLayer`, `Decoder`, `Encoder`, `TRBA`
6. **Training utilities** — `EMA`, `ids_to_text`, `ctc_to_text`, `decode_batch`, `predict`, `evaluate`, `measure_speed`
7. **Training loop** — OneCycleLR, EMA, validation, checkpointing
8. **Final evaluation** — best checkpoint, test scoring, speed, `read_line`
9. **Result plots** — validation curve + test CER bar chart

---

## Notes on Khmer text

- Khmer is written **without spaces between words**, so WER (whitespace tokens) is close to a line/phrase error rate. **CER and ClusterCER are the meaningful metrics.**
- The `ClusterCER` metric groups combining marks (`U+17B4–U+17D3`, `U+17DD`) and coeng (`U+17D2`) with their base character, which better reflects Khmer orthography than raw character distance.
- OOV characters in validation/test are mapped to `<unk>` and always counted as errors. Observed OOV rates: 0.000–0.010%.

---

## References

- **TRBA**: Baek et al., *"What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis"* (ICCV 2019) — the architecture this notebook follows (TPS-free variant: ResNet → BiLSTM → Transformer decoder + CTC).
- **ResNet**: He et al., *"Deep Residual Learning for Image Recognition"* (CVPR 2016).
- **CTC**: Graves et al., *"Connectionist Temporal Classification"* (ICML 2006).

---

## License / data policy

The gold dataset (`khmer_hw_ocr_v1.0_gold`) is **private** and must not be made public or redistributed. This notebook is provided for reproducible research on Khmer handwritten text recognition. Check the individual dataset licenses before any redistribution of derived artifacts.
