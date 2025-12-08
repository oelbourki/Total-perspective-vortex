# Total Perspective Vortex (vortexm)

A clean, modular Brain-Computer Interface (BCI) toolkit for EEG data processing, feature extraction, classification, and real-time prediction. Built with scikit-learn compatibility and designed for motor imagery and motor execution tasks.

## Features

- **Multi-dataset Support**: Works with EEGBCI and BNCI2014-001 datasets
- **Flexible Feature Extraction**: Bandpower, Welch PSD, and wavelet-based features
- **Dimensionality Reduction**: Custom PCA and CSP (Common Spatial Patterns) implementations
- **Multiple Classifiers**: SVM, LDA, Logistic Regression, Random Forest, and custom LDA
- **scikit-learn Integration**: Full Pipeline compatibility with cross-validation
- **Real-time Simulation**: Simulate real-time BCI predictions with timing analysis
- **Hyperparameter Tuning**: Grid search with GroupKFold cross-validation
- **Visualization**: Automatic EEG data visualization and analysis plots
- **Model Persistence**: Save and load trained pipelines

## Installation

### Requirements

- Python 3.10+
- NumPy >= 1.21.0, < 2.0.0
- SciPy >= 1.7.0, < 2.0.0
- scikit-learn >= 1.0.0, < 2.0.0
- Matplotlib >= 3.5.0, < 4.0.0
- MNE >= 1.0.0, < 2.0.0
- joblib >= 1.1.0, < 2.0.0

### Optional Dependencies

- **PyWavelets** >= 1.3.0, < 2.0.0 - For wavelet-based feature extraction
- **moabb** >= 0.4.0, < 1.0.0 - For BNCI2014-001 dataset support
- **TensorFlow** >= 2.10.0, < 2.16.0 - For deep learning models (optional)

### Install

```bash
pip install -r requirements.txt
```

## Quick Start

### Command Line Interface

Train a model on a subject:

```bash
python -m vortexm.mybci 1 imagery_vs_action__feet train
```

Train with visualization:

```bash
python -m vortexm.mybci 1 imagery_vs_action__feet train --visualize
```

Make predictions:

```bash
python -m vortexm.mybci 1 imagery_vs_action__feet predict
```

Run real-time simulation:

```bash
python -m vortexm.mybci 1 imagery_vs_action__feet predict --realtime
```

Hyperparameter tuning:

```bash
python -m vortexm.mybci 1 imagery_vs_action__feet train --tune
```

### Python API

```python
from vortexm.data import DataProcessor
from vortexm.pipeline import BCIPipeline

# Load data
processor = DataProcessor(dataset='eegbci')
data = processor.load_subject(subject_id=1, experiment='imagery_vs_action__feet')
X, y = data['X'], data['y']

# Create and train pipeline
pipeline = BCIPipeline(
    feature_extractor='bandpower',
    reducer='pca',
    classifier='svm',
    n_components=4,
    sfreq=data['sfreq']
)
pipeline.fit(X, y)

# Cross-validation
scores = pipeline.cross_validate(X, y, cv=10)
print(f"Mean CV accuracy: {scores.mean():.4f}")

# Save model
pipeline.save('models/my_pipeline.joblib')

# Make predictions
predictions = pipeline.predict(X)
probabilities = pipeline.predict_proba(X)
```

## Architecture

### Core Modules

#### `data.py` - Data Processing
- **DataProcessor**: Loads and preprocesses EEG data from multiple datasets
- Supports EEGBCI (109 subjects) and BNCI2014-001 (9 subjects)
- Automatic filtering (8-40 Hz bandpass)
- Epoch extraction with configurable time windows
- Visualization tools for raw data, PSD, and class distributions

#### `features.py` - Feature Extraction
- **BandpowerExtractor**: Log-bandpower features in 8-40 Hz band
- **WelchBandpowerExtractor**: Welch's method for robust PSD estimation
- **WaveletFeatureExtractor**: Wavelet decomposition (Daubechies 4) with statistical features

#### `reducers.py` - Dimensionality Reduction
- **CustomPCA**: Principal Component Analysis with whitening option
- **CustomCSP**: Common Spatial Patterns for multi-class BCI tasks

#### `classifiers.py` - Classification Models
- **get_classifier()**: Factory function for standard classifiers
- **CustomLDAClassifier**: Custom LDA with shrinkage and robust covariance estimation

#### `pipeline.py` - BCI Pipeline
- **BCIPipeline**: End-to-end pipeline with feature extraction, scaling, reduction, and classification
- GroupKFold cross-validation to prevent temporal leakage
- Model persistence (save/load)

#### `realtime.py` - Real-time Prediction
- **SimulatedRealTimePredictor**: Simulates real-time BCI predictions with timing analysis

#### `hyperparameter_tuner.py` - Model Tuning
- Grid search with GroupKFold cross-validation
- Predefined parameter grids for common classifiers

## Datasets

### EEGBCI Dataset
- **Subjects**: 109 subjects
- **Experiments**: 6 binary classification tasks
  - `left_vs_right__action`: Left vs right hand execution
  - `left_vs_right__imagery`: Left vs right hand imagery
  - `hands_vs_feet__action`: Hands vs feet execution
  - `hands_vs_feet__imagery`: Hands vs feet imagery
  - `imagery_vs_action__hands`: Imagery vs action (hands)
  - `imagery_vs_action__feet`: Imagery vs action (feet)
- **Sampling Rate**: 160 Hz
- **Channels**: 64 EEG channels

### BNCI2014-001 Dataset
- **Subjects**: 9 subjects
- **Experiments**: 6 binary classification tasks
  - `left_vs_right`: Left vs right hand
  - `left_vs_feet`: Left hand vs feet
  - `right_vs_feet`: Right hand vs feet
  - `tongue_vs_feet`: Tongue vs feet
  - `left_vs_tongue`: Left hand vs tongue
  - `right_vs_tongue`: Right hand vs tongue
- **Sampling Rate**: 250 Hz
- **Channels**: 22 EEG channels

## Usage Examples

### Custom Pipeline Configuration

```python
from vortexm.pipeline import BCIPipeline
from vortexm.data import DataProcessor

# Load data
data = DataProcessor(dataset='eegbci').load_subject(1, 'imagery_vs_action__feet')
X, y = data['X'], data['y']

# Advanced features with wavelet extraction
pipeline = BCIPipeline(
    feature_extractor='advanced',  # Uses wavelet + statistics
    reducer='pca',
    classifier='random_forest',
    n_components=8,
    sfreq=data['sfreq']
)

# Train and evaluate
pipeline.fit(X, y)
scores = pipeline.cross_validate(X, y, cv=10, n_jobs=-1)
print(f"CV Accuracy: {scores.mean():.4f} ± {scores.std():.4f}")
```

### Real-time Simulation

```python
from vortexm.realtime import SimulatedRealTimePredictor
from vortexm.pipeline import BCIPipeline
from vortexm.data import DataProcessor

# Load and train pipeline
data = DataProcessor().load_subject(1, 'imagery_vs_action__feet')
X, y = data['X'], data['y']
pipeline = BCIPipeline().fit(X, y)

# Simulate real-time predictions
predictor = SimulatedRealTimePredictor(
    pipeline=pipeline,
    data_processor=DataProcessor(),
    subject_id=1,
    experiment='imagery_vs_action__feet'
)
results = predictor.simulate(duration=30.0, epoch_interval=1.0)
```

### Hyperparameter Tuning

```python
from vortexm.hyperparameter_tuner import tune
from vortexm.data import DataProcessor

# Load data
data = DataProcessor().load_subject(1, 'imagery_vs_action__feet')
X, y = data['X'], data['y']

# Tune hyperparameters
results = tune(X, y, classifier='svm', cv_folds=5)
print(f"Best score: {results['best_score']:.4f}")
print(f"Best params: {results['best_params']}")
```

### Batch Evaluation Across Subjects

```python
from vortexm.mybci import run_aggregate

# Evaluate across all subjects and experiments
results = run_aggregate(
    subject_ids=list(range(1, 110)),
    experiments=[
        'left_vs_right__action',
        'left_vs_right__imagery',
        'hands_vs_feet__action',
        'hands_vs_feet__imagery',
        'imagery_vs_action__hands',
        'imagery_vs_action__feet'
    ],
    feature_extractor='bandpower',
    reducer='pca',
    classifier='svm',
    n_components=4,
    jobs=24
)
```

### Visualization

```python
from vortexm.data import DataProcessor

# Load and visualize data
processor = DataProcessor(dataset='eegbci')
data = processor.load_subject(1, 'imagery_vs_action__feet')
processor.visualize(data)  # Saves plots to plots/ directory
```

## Command Line Options

### Training Mode

```bash
python -m vortexm.mybci <subject_id> <experiment> train [options]
```

Options:
- `--visualize`: Generate visualization plots
- `--tune`: Run hyperparameter tuning
- `--feature-extractor <name>`: Choose feature extractor (bandpower|welch|advanced)
- `--reducer <name>`: Choose reducer (pca|csp)
- `--classifier <name>`: Choose classifier (svm|lda|logistic|random_forest|custom_lda)
- `--n-components <n>`: Number of components for dimensionality reduction
- `--jobs <n>`: Number of parallel jobs for CV
- `--dataset <name>`: Dataset name (eegbci|bnci2014_001)
- `--pipelines <presets>`: Evaluate multiple pipeline presets (e.g., pca_svm pca_lda)

### Prediction Mode

```bash
python -m vortexm.mybci <subject_id> <experiment> predict [options]
```

Options:
- `--realtime`: Run real-time simulation
- `--visualize`: Generate visualization plots
- `--dataset <name>`: Dataset name

### Aggregate Mode

Run without subject/experiment arguments to evaluate across all subjects:

```bash
python -m vortexm.mybci --dataset eegbci --jobs 24
```

## Output Files

- **Models**: Saved to `models/` directory as `.joblib` files
- **Plots**: Saved to `plots/` directory:
  - `eeg_analysis_subject_<id>_<experiment>.png`: Analysis overview
  - `eeg_raw_subject_<id>.png`: Raw EEG visualization
  - `eeg_psd_raw_subject_<id>.png`: Raw PSD
  - `eeg_psd_filtered_subject_<id>.png`: Filtered PSD

## Design Principles

1. **scikit-learn Compatibility**: All components follow sklearn's BaseEstimator/TransformerMixin interface
2. **Temporal Leakage Prevention**: Uses GroupKFold to ensure no data leakage in cross-validation
3. **Modularity**: Each component can be used independently or in pipelines
4. **Reproducibility**: Deterministic processing with configurable random seeds
5. **Performance**: Efficient implementations with optional parallelization

## Notes

- The toolkit uses **GroupKFold** cross-validation by default, treating each epoch as its own group to prevent temporal leakage
- For BNCI2014-001, MOABB is required (`pip install moabb`)
- GPU acceleration is optional and only used for deep learning models if TensorFlow is available
- All feature extractors expect input shape `(n_epochs, n_channels, n_times)`

## License

This project is part of the 42 School curriculum.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{vortexm,
  title = {Total Perspective Vortex: A Clean BCI Toolkit},
  author = {[Otmane El Bourki]},
  year = {2024},
  url = {[https://github.com/oelbourki/Total-perspective-vortex]}
}
```

