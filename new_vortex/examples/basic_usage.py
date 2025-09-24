#!/usr/bin/env python3
"""
Basic Usage Example for EEG BCI System
Demonstrates the basic functionality of the Total Perspective Vortex system.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import DataProcessor
from pipeline import BCI_Pipeline
from visualization import DataVisualizer
import numpy as np

def main():
    """Basic usage example."""
    print("="*60)
    print("EEG BCI SYSTEM - BASIC USAGE EXAMPLE")
    print("="*60)
    
    # Initialize components
    processor = DataProcessor()
    visualizer = DataVisualizer()
    
    # Load data for subject 1
    print("\n1. Loading data for subject 1...")
    data = processor.load_subject(1, "imagery_vs_action__feets")
    
    print(f"   Data shape: {data['X'].shape}")
    print(f"   Labels: {data['y']}")
    print(f"   Sampling frequency: {data['sfreq']} Hz")
    
    # Visualize data
    print("\n2. Visualizing data...")
    visualizer.plot_raw_and_filtered(data)
    
    # Create and train pipeline
    print("\n3. Creating and training pipeline...")
    pipeline = BCI_Pipeline(
        feature_extractor='bandpower',
        dimensionality_reducer='fast_csp',
        classifier='random_forest',
        n_components=4,
        sfreq=data['sfreq']
    )
    
    # Train pipeline
    pipeline.fit(data['X'], data['y'])
    
    # Evaluate pipeline
    print("\n4. Evaluating pipeline...")
    accuracy = pipeline.score(data['X'], data['y'])
    print(f"   Accuracy: {accuracy:.4f}")
    
    # Cross-validation
    cv_scores = pipeline.cross_validate(data['X'], data['y'])
    print(f"   CV scores: {cv_scores}")
    print(f"   Mean CV score: {np.mean(cv_scores):.4f}")
    
    # Make predictions
    print("\n5. Making predictions...")
    predictions = pipeline.predict(data['X'])
    probabilities = pipeline.predict_proba(data['X'])
    
    print("   Predictions vs True labels:")
    for i, (pred, true) in enumerate(zip(predictions, data['y'])):
        print(f"   Epoch {i:2d}: {pred} vs {true} ({'✓' if pred == true else '✗'})")
    
    # Show prediction probabilities
    print("\n   Prediction probabilities:")
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        print(f"   Epoch {i:2d}: Class {pred} (confidence: {np.max(prob):.3f})")
    
    print("\n✅ Basic usage example completed successfully!")

if __name__ == "__main__":
    main()



