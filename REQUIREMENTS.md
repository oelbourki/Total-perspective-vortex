## Total Perspective Vortex — Functional Requirements (v2.1)

### Purpose
Design and implement a brain–computer interface (BCI) that classifies motor imagery EEG data using a machine learning pipeline in Python. The system must parse, preprocess, reduce dimensionality with a custom transformer integrated into scikit-learn, classify in near real time, and meet specified accuracy targets.

### Scope
- EEG dataset: PhysioNet motor imagery experiments (subjects perform or imagine hand/feet movements). Labels indicate task intervals.
- Programming language: Python.
- Libraries: MNE (EEG processing), scikit-learn (ML). NumPy/SciPy allowed for linear algebra (covariance, eigen, SVD).

### Definitions
- **Event / epoch**: A labeled time window when the subject performs a task.
- **Chunk**: A contiguous segment of EEG data passed to the pipeline (typically an epoch).
- **Pipeline**: scikit-learn `Pipeline` combining preprocessing features, a custom dimensionality reduction transformer, and a classifier.

## Functional Requirements

### Data Acquisition and Parsing
- Load EEG recordings from PhysioNet using MNE.
- Parse annotations/labels that mark task intervals (e.g., hand vs feet imagery).
- Expose utilities to select subject(s), experiment/run type(s), and tasks for training and prediction.

### Visualization (Exploration)
- Provide a script/workflow to visualize:
  - Raw EEG signals per channel for a selected subject/run.
  - Post-filter signals for the same selection (before/after comparison).
- Visualizations must help justify preprocessing choices.

### Preprocessing
- Apply filtering to keep useful frequency bands relevant to motor imagery (e.g., mu/beta). The exact bands are up to the implementer, but must be justified and consistent.
- Ensure consistent channel handling (EEG channels only; handle bad channels if applicable).
- Optionally include re-referencing and resampling if justified. Document choices.
- Segment continuous data into labeled epochs aligned with events.

### Feature Engineering
- Extract features per epoch suitable for classification.
- Allowed feature examples (not exhaustive):
  - Spectral power by frequency band and channel (via FFT or wavelet transform).
  - Bandpower features in chosen bands (e.g., 8–12 Hz, 12–30 Hz), channel-wise.
- Shape and dtype of features must be compatible with scikit-learn estimators.

### Dimensionality Reduction (Core Implementation)
- Implement a custom dimensionality reduction transformer and integrate it into scikit-learn:
  - Conform to `BaseEstimator` and `TransformerMixin` interfaces.
  - Provide `fit(X, y=None)` and `transform(X)`; optionally `fit_transform`.
  - Expose hyperparameters via `get_params`/`set_params` for grid search and reproducibility.
  - Produce a projection matrix W that performs a change of basis maximizing relevant variance/contrast.
- Accepted algorithmic choices include (choose at least one and implement it):
  - PCA, ICA, CSP, CSSP (CSP recommended for motor imagery EEG).
- May use NumPy/SciPy for covariance estimation, eigenvalue/eigenvector calculations, and SVD.

### Classifier
- Use any suitable scikit-learn classifier (e.g., LDA, SVM, Logistic Regression, RandomForest).
- Classifier must be part of the same `Pipeline` as the custom reducer.

### End-to-End Pipeline
- Construct an sklearn `Pipeline` in the following order (high-level):
  1) Feature extraction step (from preprocessed epochs to feature vectors)
  2) Custom dimensionality reduction transformer (implemented by the student)
  3) Classifier
- The pipeline must be the object evaluated with cross-validation and used for prediction.

### Streaming Simulation (Playback)
- Implement a playback mechanism that reads from file to simulate a live data stream.
- Feed chunks/epochs sequentially to the pipeline for online prediction.
- Enforce per-chunk prediction deadline: produce the class decision within 2 seconds after the chunk is sent into the pipeline.
- Do not use `mne-realtime`.

### Training, Validation, and Testing
- Evaluate the entire pipeline using `sklearn.model_selection.cross_val_score` (on the pipeline object).
- Define and document the split strategy between Train, Validation, and Test sets.
  - Avoid overfitting; use appropriate cross-validation and ensure Test data is strictly held out.
- Performance target: achieve at least 60% mean accuracy on all subjects used in the Test set, across the six experiment types, using never-seen data.
  - Report per-experiment accuracy and their mean across the six experiments for the evaluated subjects.

### Command-Line Interface (CLI)
- Provide a primary script (e.g., `mybci.py`) supporting at least:
  - `train` mode: trains/evaluates and prints fold scores and overall `cross_val_score` on the pipeline.
  - `predict` mode: runs playback on held-out data, prints per-epoch predictions with truth labels and equality flag, and prints final accuracy.
- Example behaviors to mirror:
  - Printing arrays of fold scores during training and the aggregated cross-validation score.
  - During prediction, print per-epoch lines like: `epoch 00: [prediction] [truth] equal?` and a final `Accuracy: X.XXXX`.
- Optionally support a mode that aggregates accuracy across experiments and multiple subjects, printing per-subject/per-experiment and overall means.

## Non-Functional Requirements

### Performance and Latency
- End-to-end per-chunk classification latency must be ≤ 2 seconds after the chunk reaches the pipeline.
- Memory usage should be reasonable for typical workstation setups; no GPU dependency required.

### Code Quality and API
- Clear, readable, and well-structured Python code.
- The custom transformer must be reusable and sklearn-compatible.
- Use seeds/configuration to enable reproducibility where appropriate.

### Logging and Reporting
- Provide informative console outputs matching the examples for train/predict.
- Save or display summary metrics: per-fold CV scores, per-epoch correctness, per-experiment means, overall mean.

### Visualization Artifacts
- Scripts to display raw and filtered EEG for selected channels/subjects/runs.
- Optional: plots to illustrate feature distributions or component projections.

## Deliverables
- Python program(s) only (do not commit the dataset).
- Code must be submitted via Git repository; only repository contents are graded.
- Recommended top-level items:
  - `mybci.py` (entry point with `train`/`predict` modes)
  - Module(s) for preprocessing, feature extraction, custom reducer, classification, and evaluation
  - This `REQUIREMENTS.md`

## Evaluation Criteria
- Correctness and completeness of the sklearn pipeline.
- Functionality and integration of the custom dimensionality reduction component.
- Ability to meet or exceed the 60% mean accuracy across experiments on held-out subjects.
- Compliance with the 2-second per-chunk prediction deadline.
- Quality of preprocessing, feature design, and justifications.
- Code quality, clarity, and organization.

## Bonus (Optional Enhancements)
- Preprocessing improvements using spectral variation analyses (e.g., wavelet transforms) and advanced features.
- Implement your own classifier or other custom pipeline steps beyond the reducer.
- Support additional EEG datasets beyond the specified PhysioNet set.
- Implement numerical methods from scratch: eigenvalue/SVD decompositions or covariance estimation robust to noise and non-square data (advanced/difficult).

## Examples (Reference Behavior)
- Training example (illustrative):
  - `python mybci.py 4 14 train`
  - Output:
    - `[0.6666 0.4444 0.4444 0.4444 0.4444 0.6666 0.8888 0.1111 0.7777 0.4444]`
    - `cross_val_score: 0.5333`
- Prediction example (illustrative):
  - `python mybci.py 4 14 predict`
  - Output:
    - `epoch 00:        [2]    [1] False`
    - ...
    - `Accuracy: 0.6666`
- Aggregated evaluation (illustrative):
  - `python mybci.py`
  - Outputs per subject and experiment, then experiment-wise means and the overall mean (e.g., `Mean accuracy of 6 experiments: 0.6261`).


