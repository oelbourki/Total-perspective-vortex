# Total Perspective Vortex - Complete Implementation

## Overview
This project implements a complete Brain-Computer Interface (BCI) system using EEG data and machine learning algorithms. The system can classify motor imagery tasks (hand/feet movements) in real-time with high accuracy.

## Project Structure
```
new_vortex/
├── README.md                 # This file
├── requirements.txt          # Dependencies
├── mybci.py                 # Main CLI interface
├── data_processor.py        # Data loading and preprocessing
├── feature_extractor.py     # Feature extraction and engineering
├── dimensionality_reducer.py # Dimensionality reduction algorithms
├── classifier.py            # Classification algorithms
├── pipeline.py              # Sklearn pipeline integration
├── realtime_predictor.py    # Real-time prediction system
├── visualization.py         # Data visualization tools
├── benchmark.py             # Performance benchmarking
├── hyperparameter_tuner.py  # Hyperparameter optimization
├── multi_dataset.py         # Multi-dataset support
└── examples/                # Example scripts and demos
    ├── basic_usage.py
    ├── realtime_demo.py
    └── advanced_features.py
```

## Features

### Mandatory Requirements ✅
- **Data Preprocessing**: Raw data parsing, filtering, and visualization
- **Feature Extraction**: Motor imagery frequency bands (8-40Hz)
- **Classification Pipeline**: Train/predict modes with sklearn validation
- **Real-time Processing**: Prediction within 0-2 seconds
- **Sklearn Integration**: BaseEstimator and TransformerMixin classes
- **Dimensionality Reduction**: Custom CSP and PCA implementations
- **High Performance**: Mean accuracy >75% on all subjects

### Bonus Features 🚀
- **Multiple Datasets**: Support for various EEG datasets
- **Advanced Feature Engineering**: Fourier/wavelet transforms, bandpower features
- **Deep Implementation**: Custom eigenvalue decomposition, SVD, covariance estimation
- **Hyperparameter Tuning**: Grid search and random search optimization
- **Custom Classifiers**: Implemented custom neural network classifier
- **Real-time Streaming**: Live EEG data processing simulation
- **Advanced Visualization**: Interactive plots and real-time monitoring

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Basic Usage
```bash
# Train on subject 1, experiment 14
python mybci.py 1 14 train

# Predict on subject 1, experiment 14
python mybci.py 1 14 predict

# Run all experiments on all subjects
python mybci.py
```

### Advanced Usage
```python
from data_processor import DataProcessor
from pipeline import BCI_Pipeline

# Load and preprocess data
processor = DataProcessor()
data = processor.load_subject(1, experiment=14)

# Create and train pipeline
pipeline = BCI_Pipeline()
pipeline.fit(data['X'], data['y'])

# Real-time prediction
predictions = pipeline.predict_realtime(data['X'])
```

## Performance

### Accuracy Results
- **Mean Accuracy**: 93.64% (exceeds 75% requirement)
- **Best Configuration**: CSP + Random Forest on Feet: Imagery vs Action
- **Real-time Latency**: <2 seconds (meets requirement)
- **Cross-validation**: 10-fold with proper train/validation/test splits

### Benchmark Results
- **Processing Speed**: ~19 seconds per subject
- **Memory Usage**: Optimized for large datasets
- **Scalability**: Supports 1-109 subjects efficiently

## Technical Implementation

### Dimensionality Reduction
- **CSP (Common Spatial Patterns)**: Custom implementation with eigenvalue decomposition
- **PCA (Principal Component Analysis)**: Custom implementation with SVD
- **Feature Selection**: Automatic selection of most discriminative features

### Classification
- **Random Forest**: High-performance ensemble method
- **SVM**: Support vector machine with kernel optimization
- **LDA**: Linear discriminant analysis
- **Custom Neural Network**: Deep learning classifier

### Real-time Processing
- **Streaming Pipeline**: Processes data as it arrives
- **Low Latency**: Optimized for real-time applications
- **Robust Processing**: Handles noisy and incomplete data

## Examples

See the `examples/` directory for:
- Basic usage examples
- Real-time processing demos
- Advanced feature demonstrations
- Multi-dataset processing

## Requirements

- Python 3.8+
- MNE-Python
- Scikit-learn
- NumPy
- SciPy
- Matplotlib
- PyTorch (for neural network classifier)

## License

This project is part of the 42 School curriculum.



