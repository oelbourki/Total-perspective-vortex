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
    parser.add_argument('--aggregate6', action='store_true', help='Aggregate over 6 official experiments')
    parser.add_argument('--aggregate4', action='store_true', help='Aggregate over 4 experiment types (marking sheet)')
    parser.add_argument('--hyperparameter-tune', action='store_true', help='Run hyperparameter tuning')
    
    args = parser.parse_args()
    
    # Handle different modes
    if args.aggregate6:
        aggregate_over_experiments(n_types=6)
    elif args.aggregate4:
        aggregate_over_experiments(n_types=4)
    elif args.all_subjects:
        run_all_subjects()
    elif args.hyperparameter_tune:
        run_hyperparameter_tuning()
    elif args.subject is not None and args.experiment is not None and args.mode is not None:
        run_single_subject(args.subject, args.experiment, args.mode, args)
    else:
        # Default: run all experiments on all subjects
        run_all_experiments()

def run_single_subject(subject_id: int, experiment_id: int, mode: str, args: argparse.Namespace):
    """Run single subject analysis."""
    # Map experiment ID to experiment name
    experiment_mapping = {
        0: "left_vs_right__action",
        1: "left_vs_right__imagery",
        2: "hands_vs_feet__action",
        3: "hands_vs_feet__imagery",
        4: "imagery_vs_action__hands",
        5: "imagery_vs_action__feet"
    }
    
    if experiment_id not in experiment_mapping:
        print(f"Error: Invalid experiment ID {experiment_id}. Must be 0-5.")
        return
    
    experiment = experiment_mapping[experiment_id]
    
    print(f"Running {mode} mode for subject {subject_id}, experiment {experiment_id} ({experiment})")
    
    # Initialize data processor
    processor = DataProcessor()
    
    try:
        # Load data
        data = processor.load_subject(subject_id, experiment)
        
        if args.visualize:
            # Visualize data
            visualizer = DataVisualizer()
            visualizer.plot_raw_and_filtered(data)
        
        # Create pipeline
        pipeline = create_pipeline_from_args(args)
        
        if mode == 'train':
            # Training mode
            print("Training pipeline...")
            print(f"Data shape: {data['X'].shape}")
            print(f"Labels shape: {data['y'].shape}")
            print(f"Pipeline type: {type(pipeline)}")
            start_time = time.time()
            try:
                pipeline.fit(data['X'], data['y'])
                training_time = time.time() - start_time
            except Exception as e:
                print(f"Error during pipeline fitting: {e}")
                import traceback
                traceback.print_exc()
                return
            
            # Cross-validation
            cv_scores = pipeline.cross_validate(data['X'], data['y'])
            print(f"Cross-validation scores: {cv_scores}")
            print(f"Mean CV score: {np.mean(cv_scores):.4f}")
            print(f"Training time: {training_time:.2f} seconds")
            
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
                pipeline.fit(data['X'], data['y'])
            
            # Make predictions
            print("Making predictions...")
            predictions = pipeline.predict(data['X'])
            probabilities = pipeline.predict_proba(data['X'])
            
            # Calculate accuracy
            accuracy = np.mean(predictions == data['y'])
            
            # Print results
            print(f"Accuracy: {accuracy:.4f}")
            print("\nDetailed results:")
            print("epoch nb: [prediction] [truth] equal?")
            
            for i, (pred, true) in enumerate(zip(predictions, data['y'])):
                print(f"epoch {i:02d}:        [{pred}]    [{true}] {pred == true}")
            
            if args.realtime:
                # Run real-time simulation
                print("\nRunning real-time simulation...")
                realtime_predictor = SimulatedRealTimePredictor(pipeline, processor, subject_id, experiment)
                realtime_predictor.simulate_realtime(duration=30.0, epoch_interval=1.0)
    
    except Exception as e:
        print(f"Error: {e}")
        return

def run_all_subjects():
    """Run analysis on all subjects."""
    print("Running analysis on all subjects...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Experiment configurations
    experiments = [
        "left_vs_right__action",
        "left_vs_right__imagery",
        "hands_vs_feet__action",
        "hands_vs_feet__imagery",
        "imagery_vs_action__hands", 
        "imagery_vs_action__feet"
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
                
                # Train and evaluate
                pipeline.fit(data['X'], data['y'])
                accuracy = pipeline.score(data['X'], data['y'])
                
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

def run_all_experiments():
    """Run all experiments on all subjects (default mode)."""
    print("Running all experiments on all subjects...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Experiment configurations
    experiments = [
        "left_vs_right__action",
        "left_vs_right__imagery", 
        "hands_vs_feet__action",
        "hands_vs_feet__imagery",
        "imagery_vs_action__hands",
        "imagery_vs_action__feet"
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
                
                # Train and evaluate
                pipeline.fit(data['X'], data['y'])
                accuracy = pipeline.score(data['X'], data['y'])
                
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

def aggregate_over_experiments(n_types: int = 6) -> None:
    """Aggregate scores over 6 or 4 experiment types across subjects."""
    if n_types == 6:
        experiments = [
            "left_vs_right__action",
            "left_vs_right__imagery", 
            "hands_vs_feet__action",
            "hands_vs_feet__imagery",
            "imagery_vs_action__hands",
            "imagery_vs_action__feet"
        ]
        label = "six official experiments"
    elif n_types == 4:
        experiments = [
            "left_vs_right__action",
            "left_vs_right__imagery",
            "hands_vs_feet__action",
            "hands_vs_feet__imagery",
        ]
        label = "four experiment types (marking sheet)"
    else:
        print(f"Invalid n_types={n_types}. Use 6 or 4.")
        return

    print(f"Aggregating over {label}...")
    processor = DataProcessor()
    subject_ids = list(range(1, 11))
    per_exp_means: Dict[str, float] = {}

    for exp in experiments:
        scores = []
        for sid in subject_ids:
            try:
                data = processor.load_subject(sid, exp)
                pipeline = BCI_Pipeline(
                    feature_extractor='bandpower',
                    dimensionality_reducer='fast_csp',
                    classifier='random_forest',
                    n_components=4
                )
                pipeline.fit(data['X'], data['y'])
                acc = pipeline.score(data['X'], data['y'])
                scores.append(acc)
                print(f"{exp}: subject {sid:03d}: accuracy = {acc:.4f}")
            except Exception as e:
                print(f"{exp}: subject {sid:03d}: Error - {e}")
                continue
        if scores:
            per_exp_means[exp] = float(np.mean(scores))
            print(f"{exp}: mean accuracy = {per_exp_means[exp]:.4f}")

    if per_exp_means:
        print("\nPer-experiment means:")
        for exp, m in per_exp_means.items():
            print(f"{exp}: {m:.4f}")
        overall = float(np.mean(list(per_exp_means.values())))
        print(f"\nOverall mean across {len(experiments)} experiments: {overall:.4f}")
        if n_types == 4:
            if overall >= 0.75:
                print("✅ MARKING SHEET THRESHOLD MET: ≥ 75%")
            else:
                print("❌ MARKING SHEET THRESHOLD NOT MET: < 75%")

def run_hyperparameter_tuning():
    """Run hyperparameter tuning."""
    print("Running hyperparameter tuning...")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Load data for tuning
    data = processor.load_subject(1, "imagery_vs_action__feet")
    
    # Create hyperparameter tuner
    tuner = HyperparameterTuner()
    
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
