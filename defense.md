### Total Perspective Vortex — Defense Playbook (py_tpv)

Use this script during defense. Each item mirrors the marking sheet: question, what to run, what to show/say.

## Setup (once)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r py_tpv/requirements.txt
```

## Data note

- Default dataset is EEGBCI (downloaded automatically via MNE).
- For local EDF or BNCI2014-001, pass `--dataset` and `--data-dir` paths.

## Preprocessing

- **Question**: "Were the data parsed then visualized with a script, showing raw and filtered data? Do filtered plots look cleaner (mu/beta kept)?"
- **Command(s)**:
```bash
# Visualize raw vs filtered (default 8–30 Hz), 10s window
python -m py_tpv.plot_signals 4 --t-start 0 --t-duration 10

# Optional: motor cortex only and notch at 50 Hz, save to file
python -m py_tpv.plot_signals 4 --motor-ch-only --notch 50 --save raw_vs_filtered.png
```
- **Answer**: Yes. We parse EEGBCI with MNE, standardize channel names, set montage, apply optional notch, then band-pass 8–30 Hz. The filtered trace suppresses out‑band noise and reveals ERD/ERS‑relevant rhythms.
- **Explain**: In `py_tpv/data.py`, `preprocess_raw` standardizes names, sets montage (`standard_1005`), applies notch if requested, then filters `[l_freq, h_freq]` (defaults 8–30 Hz).

## Feature extraction

- **Question**: "Are the significant frequencies for motor imagery (≈8–40 Hz) kept? Any learning/selection of relevant features?"
- **Command(s)**:
```bash
# Train CSP pipeline (default 8–30 Hz)
python -m py_tpv.cli 4 14 train --pipeline csp --classifier lda --grid-search

# Alternative features: wavelet bandpower (Morlet)
python -m py_tpv.cli 4 14 train --pipeline wavelet --classifier svm
```
- **Answer**: Yes. We keep mu/beta (8–30 Hz by default). We implement CSP (learned spatial filters) and provide a wavelet bandpower pipeline. `--grid-search` tunes key hyperparameters (e.g., CSP components, classifier settings).
- **Explain**: `CustomCSP` learns a projection maximizing inter‑class variance. `WaveletBandpowerTransformer` aggregates Morlet power across bands within 8–30 Hz.

## Classification pipeline — Train

- **Question**: "Does the program have a train mode using sklearn validation tools? Are scores displayed?"
- **Command(s)**:
```bash
# Cross‑validated training (prints fold scores and mean, then saves model)
python -m py_tpv.cli 4 14 train --pipeline csp --classifier lda --grid-search
```
- **Answer**: Yes. We use `StratifiedKFold` and `cross_val_score`, print fold accuracies and the mean, then fit and save `model_subject04.joblib` plus JSON metadata.
- **Explain**: In `py_tpv/cli.py::cmd_train`, we build the pipeline and run `cross_val_score(..., scoring="accuracy")` before final fitting and serialization.

## Classification pipeline — Predict

- **Question**: "Is there a predict mode using validation tools? Is the prediction output displayed (class id is enough)?"
- **Command(s)**:
```bash
# Per‑epoch predictions for a held‑out run (prints epoch‑wise prediction and final accuracy)
python -m py_tpv.cli 4 14 predict --model-path model_subject04.joblib
```
- **Answer**: Yes. We load the saved pipeline and print each epoch’s predicted class vs truth, plus overall accuracy.
- **Explain**: `cmd_predict` iterates over epochs from the specified run, calls `pipeline.predict` and reports per‑epoch correctness and aggregate accuracy.

## Realtime (stream simulation)

- **Question**: "Is prediction made as data is streamed to the pipeline and produced within 0–2 seconds after the event?"
- **Command(s)**:
```bash
# Same as predict; includes a per‑epoch latency check vs a 2s deadline
python -m py_tpv.cli 4 14 predict --model-path model_subject04.joblib
```
- **Answer**: Yes. We simulate streaming by iterating epochs sequentially. We measure per‑prediction latency and warn if it exceeds 2s. On a typical machine, predictions are well below this threshold.
- **Explain**: Timing uses `time.perf_counter()` around `pipeline.predict(x_i)`, compared to a 2‑second deadline.

## Implementation — Integration

- **Question**: "Was the implementation integrated into sklearn pipelines, inheriting from BaseEstimator/TransformerMixin?"
- **Command(s)**:
```bash
# Show pipeline summary via training logs (ensures steps wired in)
python -m py_tpv.cli 4 14 train --pipeline csp --classifier lda
```
- **Answer**: Yes. `CustomCSP`, `PerEpochStandardizer`, and the wavelet transformer are sklearn‑style transformers; pipelines are composed via `sklearn.pipeline.Pipeline`.
- **Explain**: See `py_tpv/model.py`: classes subclass `BaseEstimator, TransformerMixin`, enabling grid search and CV.

## Implementation — Dimensionality reduction

- **Question**: "Is a dimensionality reduction algorithm implemented (PCA/CSP/etc.) with understanding of the method? Libraries allowed for eig/SVD/cov."
- **Command(s)**:
```bash
# Train CSP pipeline (our own CSP)
python -m py_tpv.cli 4 14 train --pipeline csp --classifier lda
```
- **Answer**: Yes. We implemented CSP: compute class‑wise normalized covariances, regularize, whiten using the sum covariance, then diagonalize one class in the whitened space. Filters project epochs; log‑variance per component forms features.
- **Explain**: In `CustomCSP.fit`, we compute `C0`, `C1`, whitening matrix from `C=C0+C1`, then eigen-decompose `S0=White @ C0 @ White.T` to get spatial filters; in `transform` we project and take (log) variance per component.

## Score (aggregate over experiment runs / subjects)

- **Question**: "Is there a script executing training over each subject and computing mean scores by type of experiment runs? Is the global mean above the threshold?"
- **Command(s)**:
```bash
# Aggregate accuracy across the six standard runs for given subjects (subject IDs are examples)
python -m py_tpv.cli --subjects 1 2 3

# Optional: benchmark combinations for one subject and save results
python -m py_tpv.benchmark --subject 4 --output "benchmark_results.json"
```
- **Answer**: Yes. We provide `cmd_aggregate` to train on five runs and test on the held‑out run, cycling through all six, reporting per‑experiment means and overall mean. Sample benchmarks (e.g., `benchmark_results copy.json`) show combinations ≥0.75 accuracy for some settings.
- **Explain**: The aggregate follows the subject’s example (six experiments). If the evaluator requests four experiment types, we can subset runs accordingly via `--runs`/`--experiment` in the benchmark tool.

## Bonus — Datasets

- **Question**: "Are there other datasets processed? Is scoring correct?"
- **Command(s)**:
```bash
# BNCI2014-001 (requires downloaded .gdf files and path)
python -m py_tpv.cli 1 1 train --dataset bnci2014_001 --data-dir /path/to/BNCI2014-001

# Local EDF layout (S###/*.edf) with predefined experiments
python -m py_tpv.cli 1 1 train --dataset local_edf --data-dir /path/to/data --pipeline csp
```
- **Answer**: Yes. In addition to EEGBCI, we support BNCI2014‑001 and local EDF layouts.
- **Explain**: `fetch_subject_paths` resolves EEGBCI/BNCI/local files. Preprocessing and pipelines are identical; scoring uses the same CV.

## Bonus — Feature engineering

- **Question**: "Relevance of preprocessing and data fed to the algorithm (e.g., Fourier/wavelets)?"
- **Command(s)**:
```bash
# Wavelet bandpower features
python -m py_tpv.cli 4 14 train --pipeline wavelet --classifier svm

# Mu/beta + ERD/ERS/MRCP with ICA statistics
python -m py_tpv.cli 4 14 train --pipeline mu_beta --classifier mlp
```
- **Answer**: Yes. We provide wavelet bandpower and an ERD/ERS/MRCP feature variant with ICA statistics.
- **Explain**: `WaveletBandpowerTransformer` (Morlet) and `extract_mu_beta_features` construct alternative, physiologically motivated features.

## Bonus — Implementations depth

- **Question**: "Depth: own decomp/covariance, complex dim. reduction, hyperparameter learning, own classifier?"
- **Command(s)**:
```bash
# Grid search for CSP components and classifier params
python -m py_tpv.cli 4 14 train --pipeline csp --classifier lda --grid-search

# Try multiple classifiers via benchmark
python -m py_tpv.benchmark --subject 4 --quick
```
- **Answer**: We implemented our own CSP and per‑epoch standardization. We support hyperparameter search, multiple classifiers, and a DL baseline (optional if TF available).
- **Explain**: `CustomCSP` performs whitening + eigendecomposition. Grid search tunes `csp__n_components` and classifier params. Optional CNN baseline is included.

## Typical Q&A (concise)

- **Why 8–30 Hz?** Motor imagery ERD/ERS resides in mu (8–12) and beta (12–30) bands.
- **Why CSP+LDA?** CSP yields discriminative spatial filters; LDA is a strong, simple linear classifier for MI.
- **How do you avoid leakage?** CV splits are stratified; aggregate evaluates on held‑out runs; metadata saved for reproducibility.
- **Realtime?** Per‑epoch inference is <2s with a warning if exceeded.


