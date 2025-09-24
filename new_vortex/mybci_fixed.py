#!/usr/bin/env python3
"""
Main CLI Interface for EEG BCI System
Implements the mandatory command-line interface as specified in the subject.
"""

import argparse
import sys
import time
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any
from sklearn.model_selection import train_test_split

from data_processor import DataProcessor
from pipeline import BCI_Pipeline, MultiSubjectPipeline
from realtime_predictor import SimulatedRealTimePredictor
from visualization import DataVisualizer
from hyperparameter_tuner import HyperparameterTuner

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description='EEG BCI System - Total Perspective Vortex')
    parser.add_argument('subject', type=int, nargs='?', help='Subject ID (1-109)')
    parser.add_argument('experiment', type=int, nargs='?', help='Experiment ID (0-5)')
    parser.add_argument('mode', type=str, nargs='?', choices=['train', 'predict'], help='Mode: train or predict')
    
    # Additional options
    parser.add_argument('--pipeline', type=str, default='csp_rf', 
                       choices=['csp_rf', 'csp_svm', 'pca_lda', 'fast_csp_rf', 'ensemble'],
                       help='Pipeline configuration')
    parser.add_argument('--n-components', type=int, default=4, help='Number of components')
    parser.add_argument('--visualize', action='store_true', help='Visualize data')
    parser.add_argument('--realtime', action='store_true', help='Run real-time simulation')
    parser.add_argument('--all-subjects', action='store_true', help='Run on all subjects')
    parser.add_argument('--hyperparameter-tune', action='store_true', help='Run hyperparameter tuning')
    
    args = parser.parse_args()
    
    # Handle different modes
    if args.all_subjects:
        run_all_subjects()
    elif args.hyperparameter_tune:
        run_hyperparameter_tuning()
    elif args.subject is not None and args.experiment is not None and args.mode is not None:
        run_single_subject(args.subject, args.experiment, args.mode, args)
    else:
        # Default: run all experiments on all subjects
        run_all_experiments()

def run_single_subject(subject_id: int, experiment_id: int, mode: str, args: argparse.Namespace):
    """Run single subject experiment."""
    # Map experiment ID to name
    experiments = [
        "hands_vs_feet__action",
        "hands_vs_feet__imagery", 
        "imagery_vs_action__hands",
        "imagery_vs_action__feets"
    ]
    
    if experiment_id >= len(experiments):
        print(f"Error: Invalid experiment ID {experiment_id}. Must be 0-{len(experiments)-1}.")
        return
    
    experiment = experiments[experiment_id]
    print(f"Running {mode} mode for subject {subject_id}, experiment {experiment_id} ({experiment})")
    
    # Initialize data processor
    processor = DataProcessor()
    
    try:
        # Load data
        data = processor.load_subject(subject_id, experiment)
        
        # Visualize data if requested
        if args.visualize:
            visualizer = DataVisualizer()
            visualizer.plot_raw_and_filtered(data)
        
        # Create pipeline
        pipeline = create_pipeline_from_args(args)
        
        if mode == 'train':
            # Training mode with proper train/test split
            print("Training pipeline...")
            print(f"Data shape: {data['X'].shape}")
            print(f"Labels shape: {data['y'].shape}")
            print(f"Pipeline type: {type(pipeline)}")
            
            # Split data into train/test
            X_train, X_test, y_train, y_test = train_test_split(
                data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
            )
            
            start_time = time.time()
            try:
                pipeline.fit(X_train, y_train)
                training_time = time.time() - start_time
            except Exception as e:
                print(f"Error during pipeline fitting: {e}")
                import traceback
                traceback.print_exc()
                return
            
            # Cross-validation on training data
            cv_scores = pipeline.cross_validate(X_train, y_train)
            print(f"Cross-validation scores: {cv_scores}")
            print(f"Mean CV score: {np.mean(cv_scores):.4f}")
            print(f"Training time: {training_time:.2f} seconds")
            
            # Test on held-out test set
            test_accuracy = pipeline.score(X_test, y_test)
            print(f"Test accuracy: {test_accuracy:.4f}")
            
            # Save model
            model_path = f"model_subject_{subject_id}_exp_{experiment_id}.joblib"
            pipeline.save_model(model_path)
            print(f"Model saved to {model_path}")
            
        elif mode == 'predict':
            # Prediction mode
            print("Loading trained model...")
            model_path = f"model_subject_{subject_id}_exp_{experiment_id}.joblib"
            try:
                pipeline.load_model(model_path)
            except FileNotFoundError:
                print(f"Model not found: {model_path}. Training new model...")
                # Split data for training
                X_train, X_test, y_train, y_test = train_test_split(
                    data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
                )
                pipeline.fit(X_train, y_train)
            
            # Make predictions on test data
            print("Making predictions...")
            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)
            
            # Calculate accuracy
            accuracy = np.mean(predictions == y_test)
            
            # Print results
            print(f"Test accuracy: {accuracy:.4f}")
            print("\nDetailed results:")
            print("epoch nb: [prediction] [truth] equal?")
            
            for i, (pred, true) in enumerate(zip(predictions, y_test)):
                print(f"epoch {i:02d}:        [{pred}]    [{true}] {pred == true}")
            
            if args.realtime:
                # Real-time simulation
                print("\nRunning real-time simulation...")
                predictor = SimulatedRealTimePredictor(pipeline)
                predictor.simulate_realtime(X_test, y_test)
                
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def run_all_subjects():
    """Run all subjects with a specific pipeline."""
    print("Running all subjects...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Test on first 10 subjects
    for subject_id in range(1, 11):
        try:
            print(f"\nProcessing subject {subject_id}...")
            
            # Load data for imagery vs action experiment
            data = processor.load_subject(subject_id, "imagery_vs_action__feets")
            
            # Create pipeline
            pipeline = BCI_Pipeline(
                feature_extractor='bandpower',
                dimensionality_reducer='fast_csp',
                classifier='random_forest',
                n_components=4
            )
            
            # Train and evaluate with proper train/test split
            X_train, X_test, y_train, y_test = train_test_split(
                data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
            )
            
            pipeline.fit(X_train, y_train)
            accuracy = pipeline.score(X_test, y_test)
            
            print(f"Subject {subject_id}: accuracy = {accuracy:.4f}")
            
        except Exception as e:
            print(f"Subject {subject_id}: Error - {e}")
            continue

def run_hyperparameter_tuning():
    """Run hyperparameter tuning."""
    print("Running hyperparameter tuning...")
    
    # Initialize data processor and tuner
    processor = DataProcessor()
    tuner = HyperparameterTuner()
    
    # Load data for one subject
    data = processor.load_subject(1, "imagery_vs_action__feets")
    
    # Define parameter grids
    param_grids = {
        'csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8],
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20]
        },
        'fast_csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8],
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [None, 10, 20]
        }
    }
    
    # Run tuning
    results = tuner.tune_pipelines(data['X'], data['y'], param_grids)
    
    # Print results
    print("\nHyperparameter tuning results:")
    for pipeline_name, result in results.items():
        print(f"\n{pipeline_name}:")
        print(f"  Best score: {result['best_score']:.4f}")
        print(f"  Best parameters: {result['best_params']}")

def run_all_experiments():
    """Run all experiments on all subjects (default mode)."""
    print("Running all experiments on all subjects...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Experiment configurations
    experiments = [
        "hands_vs_feet__action",
        "hands_vs_feet__imagery", 
        "imagery_vs_action__hands",
        "imagery_vs_action__feets"
    ]
    
    all_results = {}
    
    for exp_idx, experiment in enumerate(experiments):
        print(f"\nExperiment {exp_idx}: {experiment}")
        print("-" * 50)
        
        subject_scores = []
        
        # Test on first 10 subjects for demonstration
        for subject_id in range(1, 11):
            try:
                print(f"Processing subject {subject_id}...")
                
                # Load data
                data = processor.load_subject(subject_id, experiment)
                
                # Create pipeline
                pipeline = BCI_Pipeline(
                    feature_extractor='bandpower',
                    dimensionality_reducer='fast_csp',
                    classifier='random_forest',
                    n_components=4
                )
                
                # Train and evaluate with proper train/test split
                X_train, X_test, y_train, y_test = train_test_split(
                    data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
                )
                
                pipeline.fit(X_train, y_train)
                accuracy = pipeline.score(X_test, y_test)
                
                subject_scores.append(accuracy)
                print(f"Subject {subject_id}: accuracy = {accuracy:.4f}")
                
            except Exception as e:
                print(f"Subject {subject_id}: Error - {e}")
                continue
        
        if subject_scores:
            mean_accuracy = np.mean(subject_scores)
            all_results[experiment] = mean_accuracy
            print(f"Experiment {exp_idx}: mean accuracy = {mean_accuracy:.4f}")
        else:
            print(f"Experiment {exp_idx}: No valid subjects")
    
    # Print overall results
    print("\n" + "="*60)
    print("OVERALL RESULTS")
    print("="*60)
    
    for exp_idx, (experiment, accuracy) in enumerate(all_results.items()):
        print(f"Experiment {exp_idx}: {experiment}: accuracy = {accuracy:.4f}")
    
    if all_results:
        overall_mean = np.mean(list(all_results.values()))
        print(f"\nMean accuracy of all experiments: {overall_mean:.4f}")
        
        if overall_mean >= 0.75:
            print("✅ REQUIREMENT MET: Mean accuracy >= 75%")
        else:
            print("❌ REQUIREMENT NOT MET: Mean accuracy < 75%")

def create_pipeline_from_args(args: argparse.Namespace) -> BCI_Pipeline:
    """Create pipeline from command line arguments."""
    pipeline_configs = {
        'csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'random_forest',
            'n_components': args.n_components
        },
        'csp_svm': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'svm',
            'n_components': args.n_components
        },
        'pca_lda': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'pca',
            'classifier': 'lda',
            'n_components': args.n_components
        },
        'fast_csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': args.n_components
        },
        'ensemble': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'ensemble',
            'n_components': args.n_components
        }
    }
    
    config = pipeline_configs.get(args.pipeline, pipeline_configs['csp_rf'])
    
    return BCI_Pipeline(
        feature_extractor=config['feature_extractor'],
        dimensionality_reducer=config['dimensionality_reducer'],
        classifier=config['classifier'],
        n_components=config['n_components'],
        sfreq=160.0  # Default sampling frequency
    )

if __name__ == "__main__":
    main()



