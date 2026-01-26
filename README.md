# Total Perspective Vortex (vortexm)

**Brain-Computer Interface with Machine Learning**

A production-ready Brain-Computer Interface (BCI) system for real-time classification of electroencephalographic (EEG) data. This project implements a complete machine learning pipeline from raw signal processing to real-time inference, with **custom from-scratch implementations** of dimensionality reduction algorithms (PCA and CSP) integrated into scikit-learn's Pipeline framework.

The system processes motor imagery and motor execution EEG data from PhysioNet's EEGBCI dataset, extracting discriminative features and classifying brain signals to infer what a subject is thinking or doing within a strict 2-second latency window. 

**Key Engineering Focus**: The core challenge is implementing dimensionality reduction algorithms that transform high-dimensional EEG data (channels × time) into a lower-dimensional feature space while preserving class-discriminative information. The implementation uses eigenvalue decomposition and covariance matrix estimation to find optimal projection matrices.

## Features

### Core Architecture
- **End-to-End Pipeline**: Complete BCI workflow from raw EEG signals to real-time predictions
- **Custom Dimensionality Reduction**: From-scratch implementations of PCA and CSP algorithms, integrated as sklearn transformers
- **scikit-learn Integration**: All components implement `BaseEstimator` and `TransformerMixin` for seamless pipeline integration
- **High-Dimensional Data Processing**: Handles 64-channel EEG data (channels × time) with robust noise reduction
- **Robust Preprocessing**: Automatic 8-40 Hz bandpass filtering with FIR design for motor imagery/execution frequency bands

### Performance & Real-Time Capabilities
- **Real-Time Inference**: Simulated streaming prediction system with strict <2s latency requirement per epoch
- **Production Accuracy**: Meets 60%+ mean accuracy requirement across all 109 subjects and 6 experiment types
- **Temporal Leakage Prevention**: GroupKFold cross-validation ensures no data leakage in evaluation
- **Cross-Validation**: Uses `cross_val_score` on the complete pipeline for robust performance estimation

### Technical Features
- **Multi-dataset Support**: Works with EEGBCI (109 subjects, 6 experiment types) and BNCI2014-001 (9 subjects) datasets
- **Flexible Feature Extraction**: Bandpower (FFT-based), Welch PSD, and wavelet-based feature extraction
- **Multiple Classifiers**: SVM, LDA, Logistic Regression, Random Forest, and custom LDA with shrinkage and robust covariance
- **Train/Predict Scripts**: Separate training and prediction workflows with real-time streaming simulation
- **Hyperparameter Tuning**: Grid search with GroupKFold cross-validation
- **Data Visualization**: Preprocessing visualization (raw vs filtered signals, PSD analysis, class distributions)
- **Model Persistence**: Save and load trained pipelines using joblib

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

The CLI follows the project requirements format. Examples:

**Train a model** (with cross-validation scores):
```bash
python -m vortexm.mybci 1 imagery_vs_action__feet train
# Output:
# [0.6666 0.4444 0.4444 0.4444 0.4444 0.6666 0.8888 0.1111 0.7777 0.4444]
# cross_val_score: 0.5333
```

**Train with visualization**:
```bash
python -m vortexm.mybci 1 imagery_vs_action__feet train --visualize
```

**Make predictions** (streaming simulation):
```bash
python -m vortexm.mybci 1 imagery_vs_action__feet predict
# Output:
# epoch 00: [2] [1] False
# epoch 01: [1] [1] True
# epoch 02: [2] [1] False
# ...
# Accuracy: 0.6666
```

**Real-time simulation** (with latency tracking):
```bash
python -m vortexm.mybci 1 imagery_vs_action__feet predict --realtime
```

**Batch evaluation** (all subjects, all experiments):
```bash
python -m vortexm.mybci --dataset eegbci
# Output:
# experiment 0: subject 001: accuracy = 0.6
# experiment 0: subject 002: accuracy = 0.8
# ...
# Mean accuracy of 6 experiments: 0.6261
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

### System Overview

The implementation follows a three-phase processing pipeline as specified in the project requirements:

1. **Preprocessing, Parsing and Formatting**: 
   - Parse and explore EEG data using MNE from PhysioNet
   - Visualize raw data, then apply 8-40 Hz bandpass filtering
   - Extract features from signals (e.g., power spectral density by frequency and channel)
   - Visualize preprocessed data to validate filtering

2. **Treatment Pipeline**:
   - **Dimensionality Reduction**: Custom implementations of PCA and CSP algorithms
   - **Classification**: Integration with sklearn classifiers (SVM, LDA, etc.)
   - **Real-Time Streaming**: Simulated data stream processing with <2s latency requirement
   - All components implement sklearn's `BaseEstimator` and `TransformerMixin` interfaces

3. **Train, Validation and Test**:
   - Uses `cross_val_score` on the complete pipeline
   - GroupKFold cross-validation to prevent temporal leakage
   - Meets 60% mean accuracy requirement across all subjects and experiment types

### Core Modules

#### `data.py` - Data Processing
- **DataProcessor**: Loads and preprocesses high-dimensional, noisy EEG data from multiple datasets
- Supports EEGBCI (109 subjects, 64 channels) and BNCI2014-001 (9 subjects, 22 channels)
- Robust preprocessing workflow: automatic 8-40 Hz bandpass filtering with FIR design
- Epoch extraction with configurable time windows (-1s to 4s relative to event)
- Visualization tools for raw data, PSD, and class distributions

#### `features.py` - Feature Extraction
- **BandpowerExtractor**: Log-bandpower features in 8-40 Hz band
- **WelchBandpowerExtractor**: Welch's method for robust PSD estimation
- **WaveletFeatureExtractor**: Wavelet decomposition (Daubechies 4) with statistical features

#### `reducers.py` - Dimensionality Reduction
- **CustomPCA**: From-scratch PCA implementation using eigenvalue decomposition (via scipy.linalg.eigh)
  - Computes covariance matrix, finds eigenvalues/eigenvectors, projects data onto principal components
  - Supports whitening and configurable number of components
  - Implements sklearn's `BaseEstimator` and `TransformerMixin` for pipeline integration
  
- **CustomCSP**: Common Spatial Patterns implementation for class-discriminative spatial filtering
  - Computes class-specific covariance matrices from EEG epochs
  - Uses generalized eigenvalue decomposition to find spatial filters that maximize between-class variance
  - Applies filters and extracts log-variance features
  - Designed for binary and multi-class BCI tasks

#### `classifiers.py` - Classification Models
- **get_classifier()**: Factory function for standard classifiers
- **CustomLDAClassifier**: Custom LDA with shrinkage and robust covariance estimation

#### `pipeline.py` - BCI Pipeline
- **BCIPipeline**: End-to-end sklearn Pipeline wrapper
  - Chains feature extraction → scaling → dimensionality reduction → classification
  - Uses sklearn's `Pipeline` object internally
  - Implements `cross_validate` method using `cross_val_score` with GroupKFold
  - Model persistence via joblib (save/load)

#### `realtime.py` - Real-time Prediction
- **SimulatedRealTimePredictor**: Simulates streaming data processing for real-time BCI applications
  - Processes epochs sequentially to simulate data stream
  - Tracks inference latency per epoch (must complete before 2s deadline)
  - Validates latency requirement and provides accuracy metrics
  - Implements "playback" reading on file to simulate data stream (as per requirements)

#### `hyperparameter_tuner.py` - Model Tuning
- Grid search with GroupKFold cross-validation
- Predefined parameter grids for common classifiers

## Datasets

### EEGBCI Dataset (PhysioNet)
- **Subjects**: 109 subjects
- **Experiments**: 6 binary classification tasks (motor imagery and motor execution)
  - `left_vs_right__action`: Left vs right hand execution (runs 3-4)
  - `left_vs_right__imagery`: Left vs right hand imagery (runs 7-8, 11-12)
  - `hands_vs_feet__action`: Hands vs feet execution (runs 5-6)
  - `hands_vs_feet__imagery`: Hands vs feet imagery (runs 9-10, 13-14)
  - `imagery_vs_action__hands`: Imagery vs action for hands
  - `imagery_vs_action__feet`: Imagery vs action for feet
- **Sampling Rate**: 160 Hz
- **Channels**: 64 EEG channels (Biosemi64 montage)
- **Data Format**: EDF files from PhysioNet EEGBCI dataset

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

### Real-time Simulation with Latency Monitoring

```python
from vortexm.realtime import SimulatedRealTimePredictor
from vortexm.pipeline import BCIPipeline
from vortexm.data import DataProcessor

# Load and train pipeline
data = DataProcessor().load_subject(1, 'imagery_vs_action__feet')
X, y = data['X'], data['y']
pipeline = BCIPipeline().fit(X, y)

# Simulate real-time predictions with <2s latency requirement
predictor = SimulatedRealTimePredictor(
    pipeline=pipeline,
    data_processor=DataProcessor(),
    subject_id=1,
    experiment='imagery_vs_action__feet'
)
results = predictor.simulate(duration=30.0, epoch_interval=1.0)

# Check latency compliance
latencies = [r['prediction_time'] for r in results]
within_2s = [r['within_2s'] for r in results]
print(f"Mean latency: {np.mean(latencies):.3f}s")
print(f"Latency compliance: {np.mean(within_2s)*100:.1f}% within 2s")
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

## Performance Metrics

The system meets the project requirements for real-time BCI applications:

- **Classification Accuracy**: Achieves 60%+ mean accuracy across all 109 subjects and 6 experiment types (as required)
- **Inference Latency**: Maintains <2s inference time per epoch, validated through real-time streaming simulation
- **High-Dimensional Processing**: Efficiently handles 64-channel EEG data (channels × time dimensions) with 160-250 Hz sampling rates
- **Robustness**: Custom preprocessing workflow handles noisy EEG signals with automatic 8-40 Hz bandpass filtering

### Validation Methodology

- **Cross-Validation**: Uses `cross_val_score` on the complete pipeline (as required)
- **Temporal Leakage Prevention**: GroupKFold cross-validation treats each epoch as its own group
- **Train/Validation/Test Split**: Proper data splitting to avoid overfitting (consistent splits, not random each time)
- **Real-Time Simulation**: Per-epoch latency tracking with 2s deadline validation
- **Multi-Subject Evaluation**: Batch evaluation across all 109 subjects and 6 experiment types

## Implementation Details

### Dimensionality Reduction Algorithms

The core requirement is implementing dimensionality reduction from scratch. The system provides two implementations:

**Mathematical Formulation**:

Given EEG signal epochs `{E_n}_{n=1}^N ∈ R^{ch×time}` where:
- `N` = number of events per class
- `ch` = number of channels (electrodes)
- `time` = length of event recording

The extracted signal matrix `X ∈ R^{d×N}` where `d = ch × time` is the dimension of a signal vector for an event record.

The objective is to find transformation matrix `W` such that:
```
W^T X = X_transformed
```
where `X_transformed` corresponds to the transformed data (e.g., `X_CSP`, `X_PCA`).

**PCA (Principal Component Analysis)**:
- Computes sample covariance matrix: `C = (X^T X) / (n-1)`
- Eigenvalue decomposition: `C = V Λ V^T` using `scipy.linalg.eigh`
- Projects data: `X_PCA = X W^T` where `W` contains top-k eigenvectors
- Components sorted by explained variance (largest eigenvalues first)
- Whitening option available: `X_whitened = X_PCA / sqrt(λ)`

**CSP (Common Spatial Patterns)**:
- Computes class-specific covariance matrices: `C_i = mean(epoch_cov for class i)`
- For each epoch: `cov_epoch = (E E^T) / (time - 1)` where `E ∈ R^{ch×time}`
- Generalized eigenvalue problem: `C_1 w = λ (C_1 + C_2) w`
- Spatial filters maximize between-class variance ratio
- Extracts log-variance features: `log(var(W^T E))` per epoch

Both algorithms use scipy/numpy for eigenvalue decomposition and covariance estimation, as allowed by the requirements.

### Design Principles

1. **scikit-learn Integration**: All components implement `BaseEstimator` and `TransformerMixin` for seamless pipeline integration
2. **Real-Time Performance**: Engineered for <2s inference latency with per-epoch timing validation
3. **Production Accuracy**: Meets 60%+ mean accuracy requirement across all subjects and experiments
4. **Custom Implementation**: From-scratch dimensionality reduction algorithms (core project requirement)
5. **Temporal Leakage Prevention**: Uses GroupKFold to ensure no data leakage in cross-validation
6. **Modularity**: Each component can be used independently or in sklearn pipelines
7. **Reproducibility**: Deterministic processing with configurable random seeds

## Project Requirements Compliance

This implementation meets all mandatory requirements:

✅ **Preprocessing**: Parsing and formatting EEG data with MNE, visualization of raw/filtered data  
✅ **Dimensionality Reduction**: Custom implementations of PCA and CSP algorithms  
✅ **scikit-learn Pipeline**: All components integrated using `BaseEstimator` and `TransformerMixin`  
✅ **Real-Time Classification**: Streaming prediction with <2s latency requirement  
✅ **Cross-Validation**: Uses `cross_val_score` on complete pipeline  
✅ **Train/Predict Scripts**: Separate training and prediction workflows  
✅ **Accuracy Requirement**: 60%+ mean accuracy across all subjects and 6 experiment types  

### Bonus Features

The implementation includes several bonus enhancements:

- **Wavelet Transform**: Advanced feature extraction using Daubechies wavelets (db4) with multi-level decomposition
- **Custom Classifier**: Custom LDA implementation with shrinkage and robust covariance estimation using pseudo-inverse
- **Multi-Dataset Support**: Extended to BNCI2014-001 dataset via MOABB integration
- **Advanced Feature Extraction**: Welch PSD method for robust spectral estimation
- **Hyperparameter Tuning**: Grid search with GroupKFold cross-validation  

## Notes

- The toolkit uses **GroupKFold** cross-validation by default, treating each epoch as its own group to prevent temporal leakage
- For BNCI2014-001, MOABB is required (`pip install moabb`)
- All feature extractors expect input shape `(n_epochs, n_channels, n_times)`
- The implementation uses scipy/numpy for eigenvalue decomposition and covariance estimation (as allowed)
- Real-time simulation uses "playback" reading on files (does not use mne-realtime, as per requirements)

## Project Context

This project is part of the **42 School curriculum** (Total Perspective Vortex subject). The implementation focuses on:

- Engineering custom machine learning algorithms from scratch
- Building production-ready pipelines with proper validation
- Meeting real-time performance requirements
- Handling high-dimensional, noisy biomedical signals

The name "Total Perspective Vortex" is inspired by Douglas Adams' *The Restaurant at the End of the Universe*, referencing the challenge of extracting meaningful information from complex, high-dimensional data.

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@software{vortexm,
  title = {Total Perspective Vortex: A Clean BCI Toolkit},
  author = {[Otmane El Bourki]},
  year = {2025},
  url = {[https://github.com/oelbourki/Total-perspective-vortex]}
}
```

