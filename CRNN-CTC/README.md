# Khmer Handwriting OCR (CRNN + CTC)

This project trains and evaluates a line-level Khmer handwriting recognizer. The model uses a CNN for image features, a bidirectional LSTM for sequence modeling, and CTC for alignment-free transcription.

The notebook keeps the CRNN + CTC architecture and labels unchanged across controlled experiments. It evaluates preprocessing, augmentation, stage-2 training hyperparameters, beam decoding, and a validated combined configuration.

## Notebook

Use the main notebook:

- [kh-ocr-crnn-ctc-metrics.ipynb](kh-ocr-crnn-ctc-metrics.ipynb)

## Requirements

- Kaggle with a GPU accelerator (T4 or P100).
- A dataset containing a `khmer_ocr` directory and its two ZIP archives.
- Internet enabled for the initial installation of `editdistance` and `khmer-nltk`.

The notebook uses one GPU even when a T4 x2 accelerator is selected.

## Run on Kaggle

1. Open the notebook and select a GPU accelerator under **Session options**.
2. Enable **Internet**.
3. Use **Add Input** to attach the dataset containing `khmer_ocr`.
4. Configure the setup cell:
   - `PROFILE = 'fast'` for a shorter first pass.
   - `PROFILE = 'full'` for the complete experiment schedule.
   - `SEEDS = [42]` or another list of seeds.
5. Run all cells.

The notebook recursively searches `/kaggle/input`, so either extracted folders or the two ZIP archives can be used.

### Runtime

Typical estimates are:

- One complete two-stage run: about 1 hour.
- `fast` profile: about 2 hours.
- `full` profile: about 5-6 hours.

Runtime varies by accelerator and configuration. Kaggle sessions have a 12-hour limit.

## Experiments

| Experiment | Purpose |
|---|---|
| Baseline | Original CRNN + CTC architecture and settings |
| E1 | Improved preprocessing |
| E2 | Optimized augmentation |
| E3 | Stage-2 hyperparameter search |
| E4 | Greedy and beam-search decoding |
| E5 | Validated combination of improvements |

The test set is reserved for one final evaluation. Experiment and model selection use validation data only.

Beam search is evaluated without retraining the model. The combined experiment includes only changes that pass the notebook's validation rule.

## Metrics

The notebook reports:

- Character error rate (CER)
- Cluster CER
- CER without spaces
- Exact match
- WER
- WER with space splitting
- Training and validation loss
- Bootstrap confidence intervals
- Paired bootstrap comparisons

The validation set has 194 lines, so small differences can be affected by sampling noise. The notebook's uncertainty estimates should be considered when interpreting results.

## Generated Results

The following seed-42 full-profile results were produced by the existing experiment package:

| Model | Split | CER | Cluster CER | Exact Match |
|---|---|---:|---:|---:|
| Baseline, greedy | Test | 0.1668 | 0.2616 | 7.37% |
| E5, greedy | Test | 0.1344 | 0.2137 | 11.98% |
| E5, beam20 | Test | 0.1330 | 0.2101 | 12.90% |

The validation set used by model selection contains 194 lines. The final combined run reported a greedy-decoding CER of 0.1166 and cluster CER of 0.1787. These results are from a single seed and should not be treated as a multi-run guarantee.

Additional reports and plots are available under [improved_experiments/](improved_experiments/).

## Outputs

New notebook outputs are written to:

```text
/kaggle/working/khmer_ocr_crnn/improved_experiments/
```

Important output locations include:

- `final_model/`: exported model, vocabulary, configuration, and inference script
- `checkpoints/`: stage-1 and stage-2 checkpoints
- `runs/`: per-experiment metrics and predictions
- `figures/`: training curves and experiment plots
- `results_report.md`: generated summary report

Use **Save Version -> Save & Run All** to preserve Kaggle notebook output. Kaggle clears `/kaggle/working` when a session ends. For a new session, attach the previous saved output as an input to resume completed and unfinished runs.

## Local Inference

A standalone inference package is saved in [final_model/](final_model/).

```bash
python final_model/khmer_crnn_infer.py path/to/line-image.png
```

For multiple images:

```bash
python final_model/khmer_crnn_infer.py image1.png image2.png
```

You can also call it from Python:

```python
from pathlib import Path
from final_model.khmer_crnn_infer import Recognizer

recognizer = Recognizer(Path("final_model"))
text = recognizer.read("path/to/line-image.png")
print(text)
```

## Reproducibility and Safeguards

- Keep the CRNN + CTC architecture fixed between experiments.
- Use validation data for model selection.
- Evaluate the test set only once at the end.
- Build the vocabulary from training labels only.
- Do not edit labels or silently replace unsupported characters.
- Record software versions and run seeds.
- Report uncertainty and avoid interpreting small validation differences as definitive improvements.
