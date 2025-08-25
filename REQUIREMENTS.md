### Total Perspective Vortex — Requirements and Functionalities

Derived from `totalperspectivevortex.subject.pdf` (Version 2.1).

## Project goal
- **Objective**: Build a Brain–Computer Interface (BCI) using EEG data and machine learning to infer which of two motor imagery/motion classes (A/B; e.g., hand vs feet) a subject is performing within a time window.

## Core stack and libraries
- **Language**: Python
- **EEG processing**: `MNE`
- **Machine learning**: `scikit-learn`
- **Linear algebra utilities**: `NumPy` / `SciPy` (eigenvalues, SVD, covariance)

## High-level objectives
- **Process EEG data**: parsing and filtering
- **Implement a dimensionality reduction algorithm**: e.g., PCA, ICA, CSP, CSSP; your own implementation integrated with sklearn
- **Use sklearn Pipeline**: rely on `BaseEstimator` and `TransformerMixin` for custom transformers
- **Classify a data stream in real time**: simulate streaming playback from file

## Program structure (three phases)

### V.1.1 Preprocessing, parsing, formatting
- Parse EEG from PhysioNet using `MNE`.
- Visualize raw signals.
- Filter to keep useful frequency bands; visualize again post-filtering.
- Choose and extract features for the pipeline input (e.g., per-channel, per-frequency power; spectral features via Fourier or wavelet transforms).

### V.1.2 Treatment pipeline
- Build a processing pipeline including:
  - **Dimensionality reduction transformer**: custom (e.g., CSP recommended for EEG; PCA/ICA/CSSP acceptable).
  - **Classifier**: any suitable `scikit-learn` classifier.
  - **Playback**: simulate a data stream by reading chunks from file.
- Provide separate scripts:
  - **Training** script.
  - **Prediction** script operating on streamed chunks with end-to-end latency < 2s after chunk arrival.
- Do not use `mne-realtime`.
- Mandatory: implement using sklearn’s `Pipeline` and proper estimator/transformer APIs (`BaseEstimator`, `TransformerMixin`).

### V.1.3 Dimensionality reduction implementation
- Implement an algorithm yielding a projection matrix `W` to transform the data into features maximizing variance/information for classification.
- **PCA**: determine basis components ordered by explained variance.
- **CSP**: supervised projection maximizing class separability; preferred for EEG BCI.
- Formalism:
  - Events `{E_n}` with shape (channels × time).
  - Flatten per-event to vector dimension d = channels × time; build X with shape (d × N).
  - Goal: find `W` such that `W^T X = X_csp` (or `X_pca`, `X_ica`, …).
- May use `NumPy`/`SciPy` functions to compute eigenvalues, singular values, and covariance estimates.

### V.1.4 Train, validation, test
- Use `cross_val_score` on the full processing pipeline to evaluate classification.
- Define clear Train/Validation/Test splits; avoid overfitting; use consistent logic for different splits.
- Achieve **≥ 60% mean accuracy** on all subjects used in Test data:
  - Accuracy measured across the six experiment run types and on never-learned data.
- You can choose subject(s) and task(s) for training/prediction.
- Example CLI and outputs:

```bash
python mybci.py 4 14 train
# Example output (per-fold and mean):
[0.6666 0.4444 0.4444 0.4444 0.4444 0.6666 0.8888 0.1111 0.7777 0.4444]
cross_val_score: 0.5333

python mybci.py 4 14 predict
# Example per-epoch output with truth and correctness, plus final accuracy
```

## I/O and UX expectations
- **Training**: print individual CV fold scores and overall `cross_val_score` mean.
- **Prediction**: for each epoch/chunk print `[prediction] [truth] equal?` and final accuracy.
- **Aggregate evaluation**: print mean accuracy per experiment across subjects, and grand mean.

## Constraints and guidance
- Use sklearn `Pipeline`; custom transformers must subclass `BaseEstimator` and `TransformerMixin`.
- Simulate streaming from file; do not use `mne-realtime`.
- Implement your own dimensionality reduction (CSP recommended). You may prototype with existing sklearn/MNE components first.
- Feature engineering likely involves spectral analysis (FFT or wavelets).

## Success criteria
- Functional end-to-end pipeline:
  - Data ingestion → preprocessing/filtering → feature extraction → custom dimensionality reduction → classifier → evaluation.
- Real-time constraint: prediction latency **< 2s** after chunk arrival.
- Quantitative metric: **≥ 0.60 mean accuracy** across required evaluations.

## Bonus opportunities
- Enhanced preprocessing via spectral dynamics (e.g., wavelet transforms).
- Implement a custom classifier or additional custom pipeline steps.
- Explore other datasets.
- Advanced: implement your own eigendecomposition/SVD/covariance estimation robustly under noise and non-square shapes.

## Turn-in
- Submit via Git repository; only the Python program needs to be present in the repo (dataset excluded).


