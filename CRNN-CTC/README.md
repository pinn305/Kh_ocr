# Khmer Handwriting OCR (CRNN + CTC)

This notebook trains and evaluates a line-level handwriting recognizer for Khmer. The model uses a CNN to extract image features, a bidirectional LSTM to model the sequence, and CTC for alignment-free transcription. The architecture and labels are kept unchanged across the experiments.

## Requirements

- Kaggle Notebook with a GPU accelerator (T4 or P100 recommended).
- The OCR dataset containing a `khmer_ocr` directory and its two ZIP archives. The notebook searches recursively under `/kaggle/input` and can use either the archives or already-extracted folders.
- Internet enabled for the initial installation of `editdistance` and `khmer-nltk`.

The notebook uses one GPU, including when a T4 x2 accelerator is selected.

## Train the model

1. Open the notebook in Kaggle.
2. In **Session options**, select a GPU accelerator and enable **Internet** if the dependencies are not already installed.
3. Use **Add Input** to attach the dataset containing `khmer_ocr`.
4. Choose the experiment profile and seed(s) in the notebook's setup/configuration cell:
   - `PROFILE = 'fast'` runs a shortened experiment pass, useful for an initial check.
   - `PROFILE = 'full'` uses the full experiment schedule.
   - `SEEDS` controls the per-run random seeds. Multiple seeds improve the robustness of comparisons but multiply the runtime.
5. Run all cells. Each run trains the baseline and evaluates the configured experiments. The notebook records run configuration and software versions for reproducibility.

Training follows the notebook's two-stage schedule. It audits the data and CTC target lengths, caches decoded images, trains the baseline CRNN, then evaluates controlled changes to preprocessing, augmentation, and training hyperparameters. Beam search is evaluated without retraining. The final combined experiment includes only changes that pass the notebook's validation rule.

Typical estimates are about 1 hour for one complete two-stage run, about 2 hours for the `fast` profile, and about 5–6 hours for `full` with the full experiment set. Times vary by hardware and configuration. Kaggle sessions have a 12-hour limit.

## Evaluate

The notebook evaluates the models on validation data during the experiment process and reserves the test set for a single final evaluation. Do not select settings or experiments based on test results.

Reported measures include:

- **CER** (character error rate) and **cluster CER**.
- **CER without spaces** and exact match.
- **WER**, with both reference and prediction segmented using `khmer-nltk`, and **WER_space**, which splits on spaces in the labels.
- Validation loss, to help monitor overfitting.
- Bootstrap confidence intervals and paired comparisons for experiment results.

### Available reference results

These are the original notebook's reported results, included for reference; they were not produced by running the experiment workflow described above.

| Split | CER | Cluster CER | Exact match |
|---|---:|---:|---:|
| Validation | 0.1380 | 0.2071 | 13.9% |
| Test | 0.1606 | 0.2522 | 9.7% |

The notebook's new experiment results are generated when you run it and are saved under the output directory below.

Vocabulary is built from training labels only. The audit reports characters outside that vocabulary and samples whose targets are too long for the available CTC frames. The validation set has 194 lines, so small CER differences may be sampling noise; use the reported uncertainty and avoid claiming improvement unless the run's results support it.

## Outputs and resuming

Run outputs are written to:

```text
/kaggle/working/khmer_ocr_crnn/improved_experiments/
```

To preserve outputs, choose **Save Version → Save & Run All**. Kaggle clears `/kaggle/working` when a session ends. To continue in a new session, add the previous notebook version's output as an input; the notebook copies it back and skips completed runs where possible. Unfinished runs can resume within the current session.

## Experimental safeguards

- Keep the CRNN + CTC architecture fixed while comparing experiments.
- Use validation data for model and experiment selection; evaluate on the test set only once at the end.
- Do not edit labels. Vocabulary is derived only from training labels.
- Treat small validation-set differences cautiously and report uncertainty.
