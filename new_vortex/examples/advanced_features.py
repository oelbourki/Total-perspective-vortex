#!/usr/bin/env python3
"""
Advanced Features Demo for EEG BCI System
Demonstrates bonus features and advanced capabilities.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processor import DataProcessor
from pipeline import BCI_Pipeline, benchmark_pipelines
from hyperparameter_tuner import HyperparameterTuner, get_default_param_grids, get_default_pipeline_configs
from multi_dataset import MultiDatasetProcessor
from visualization import DataVisualizer
import numpy as np

def main():
    """Advanced features demo."""
    print("="*60)
    print("EEG BCI SYSTEM - ADVANCED FEATURES DEMO")
    print("="*60)
    
    # Initialize components
    processor = DataProcessor()
    visualizer = DataVisualizer()
    
    # Load data for multiple subjects
    print("\n1. Loading data for multiple subjects...")
    subject_ids = [1, 2, 3, 4, 5]
    data_dict = {}
    
    for subject_id in subject_ids:
        try:
            data = processor.load_subject(subject_id, "imagery_vs_action__feets")
            data_dict[subject_id] = data
            print(f"   Loaded subject {subject_id}")
        except Exception as e:
            print(f"   Error loading subject {subject_id}: {e}")
    
    # Advanced feature extraction
    print("\n2. Testing advanced feature extraction...")
    
    # Test different feature extractors
    feature_configs = [
        {'feature_extractor': 'bandpower', 'use_advanced_features': False},
        {'feature_extractor': 'bandpower', 'use_advanced_features': True}
    ]
    
    for config in feature_configs:
        print(f"   Testing {config['feature_extractor']} with advanced features: {config['use_advanced_features']}")
        
        pipeline = BCI_Pipeline(
            feature_extractor=config['feature_extractor'],
            dimensionality_reducer='fast_csp',
            classifier='random_forest',
            n_components=4,
            use_advanced_features=config['use_advanced_features']
        )
        
        # Test on first subject
        if data_dict:
            subject_id = list(data_dict.keys())[0]
            data = data_dict[subject_id]
            
            pipeline.fit(data['X'], data['y'])
            accuracy = pipeline.score(data['X'], data['y'])
            print(f"     Accuracy: {accuracy:.4f}")
    
    # Hyperparameter tuning
    print("\n3. Running hyperparameter tuning...")
    
    # Use first subject for tuning
    if data_dict:
        subject_id = list(data_dict.keys())[0]
        data = data_dict[subject_id]
        
        tuner = HyperparameterTuner()
        
        # Get default configurations
        pipeline_configs = get_default_pipeline_configs()
        param_grids = get_default_param_grids()
        
        # Limit to a few configurations for demo
        demo_configs = {k: v for k, v in list(pipeline_configs.items())[:2]}
        demo_param_grids = {k: v for k, v in list(param_grids.items())[:2]}
        
        print("   Tuning configurations...")
        results = tuner.tune_pipelines(data['X'], data['y'], demo_configs, demo_param_grids)
        
        # Print results
        tuner.compare_pipelines()
    
    # Multi-dataset support
    print("\n4. Testing multi-dataset support...")
    
    multi_processor = MultiDatasetProcessor()
    
    # Load synthetic dataset
    synthetic_data = multi_processor.load_synthetic_dataset(n_subjects=3)
    
    # Test pipeline on synthetic data
    pipeline_config = {
        'feature_extractor': 'bandpower',
        'dimensionality_reducer': 'fast_csp',
        'classifier': 'random_forest',
        'n_components': 4,
        'sfreq': 160.0
    }
    
    synthetic_results = multi_processor.evaluate_on_dataset('synthetic', pipeline_config)
    print(f"   Synthetic dataset accuracy: {synthetic_results['mean_accuracy']:.4f}")
    
    # Pipeline benchmarking
    print("\n5. Running pipeline benchmarking...")
    
    # Define multiple pipeline configurations
    pipeline_configs = [
        {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'random_forest',
            'n_components': 4
        },
        {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4
        },
        {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'pca',
            'classifier': 'lda',
            'n_components': 4
        }
    ]
    
    # Benchmark pipelines
    benchmark_results = benchmark_pipelines(data_dict, pipeline_configs)
    
    # Print benchmark results
    print("\n   Benchmark Results:")
    for config_name, result in benchmark_results.items():
        if 'evaluation' in result:
            eval_result = result['evaluation']
            print(f"     {config_name}: {eval_result['mean_accuracy']:.4f} ± {eval_result['std_accuracy']:.4f}")
    
    # Visualization
    print("\n6. Creating advanced visualizations...")
    
    if data_dict:
        subject_id = list(data_dict.keys())[0]
        data = data_dict[subject_id]
        
        # Plot frequency bands
        visualizer.plot_frequency_bands(data)
        
        # Create pipeline and get predictions for confusion matrix
        pipeline = BCI_Pipeline(
            feature_extractor='bandpower',
            dimensionality_reducer='fast_csp',
            classifier='random_forest',
            n_components=4
        )
        
        pipeline.fit(data['X'], data['y'])
        predictions = pipeline.predict(data['X'])
        
        # Plot confusion matrix
        visualizer.plot_confusion_matrix(data['y'], predictions)
    
    print("\n✅ Advanced features demo completed successfully!")
    print("\nBONUS FEATURES DEMONSTRATED:")
    print("  ✓ Advanced feature extraction (wavelets, statistics)")
    print("  ✓ Hyperparameter tuning")
    print("  ✓ Multi-dataset support")
    print("  ✓ Pipeline benchmarking")
    print("  ✓ Advanced visualizations")
    print("  ✓ Custom implementations (PCA, CSP, Neural Networks)")

if __name__ == "__main__":
    main()



