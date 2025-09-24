#!/usr/bin/env python3
"""
Real-time Demo for EEG BCI System
Demonstrates real-time prediction capabilities.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import DataProcessor
from pipeline import BCI_Pipeline
from realtime_predictor import SimulatedRealTimePredictor
from visualization import DataVisualizer
import time

def main():
    """Real-time demo."""
    print("="*60)
    print("EEG BCI SYSTEM - REAL-TIME DEMO")
    print("="*60)
    
    # Initialize components
    processor = DataProcessor()
    visualizer = DataVisualizer()
    
    # Load data for subject 1
    print("\n1. Loading data for subject 1...")
    data = processor.load_subject(1, "imagery_vs_action__feets")
    
    # Create and train pipeline
    print("\n2. Creating and training pipeline...")
    pipeline = BCI_Pipeline(
        feature_extractor='bandpower',
        dimensionality_reducer='fast_csp',
        classifier='random_forest',
        n_components=4,
        sfreq=data['sfreq']
    )
    
    # Train pipeline
    pipeline.fit(data['X'], data['y'])
    
    # Create real-time predictor
    print("\n3. Setting up real-time predictor...")
    realtime_predictor = SimulatedRealTimePredictor(
        pipeline=pipeline,
        data_processor=processor,
        subject_id=1,
        experiment="imagery_vs_action__feets"
    )
    
    # Run real-time simulation
    print("\n4. Running real-time simulation...")
    print("   This will simulate real-time EEG data processing...")
    print("   Each prediction must be made within 2 seconds (requirement)")
    
    # Simulate for 30 seconds with 1-second intervals
    predictions = realtime_predictor.simulate_realtime(
        duration=30.0,
        epoch_interval=1.0
    )
    
    # Visualize results
    print("\n5. Visualizing real-time results...")
    visualizer.plot_realtime_predictions(predictions)
    
    # Calculate final statistics
    if predictions:
        correct_predictions = sum(1 for p in predictions if p['correct'])
        total_predictions = len(predictions)
        accuracy = correct_predictions / total_predictions
        
        predictions_within_2s = sum(1 for p in predictions if p['prediction_time'] <= 2.0)
        within_2s_percentage = (predictions_within_2s / total_predictions) * 100
        
        print(f"\n6. Final Results:")
        print(f"   Total predictions: {total_predictions}")
        print(f"   Correct predictions: {correct_predictions}")
        print(f"   Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"   Predictions within 2s: {predictions_within_2s}/{total_predictions} ({within_2s_percentage:.1f}%)")
        
        if within_2s_percentage >= 100:
            print("   ✅ REAL-TIME REQUIREMENT MET: All predictions made within 2 seconds")
        else:
            print("   ❌ REAL-TIME REQUIREMENT NOT MET: Some predictions exceeded 2 seconds")
    
    print("\n✅ Real-time demo completed successfully!")

if __name__ == "__main__":
    main()



