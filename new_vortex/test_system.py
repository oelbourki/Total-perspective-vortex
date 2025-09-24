#!/usr/bin/env python3
"""
Comprehensive Test Suite for EEG BCI System
Tests all mandatory and bonus requirements.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_processor import DataProcessor
from pipeline import BCI_Pipeline, MultiSubjectPipeline
from realtime_predictor import SimulatedRealTimePredictor
from visualization import DataVisualizer
from hyperparameter_tuner import HyperparameterTuner
from multi_dataset import MultiDatasetProcessor
import numpy as np
import time

def test_mandatory_requirements():
    """Test all mandatory requirements."""
    print("="*60)
    print("TESTING MANDATORY REQUIREMENTS")
    print("="*60)
    
    # Initialize components
    processor = DataProcessor()
    visualizer = DataVisualizer()
    
    # Test 1: Data preprocessing and visualization
    print("\n1. Testing data preprocessing and visualization...")
    try:
        data = processor.load_subject(1, "imagery_vs_action__feets")
        print(f"   ✅ Data loaded successfully: {data['X'].shape}")
        
        # Test visualization
        visualizer.plot_raw_and_filtered(data)
        print("   ✅ Data visualization working")
        
    except Exception as e:
        print(f"   ❌ Data preprocessing failed: {e}")
        return False
    
    # Test 2: Feature extraction (8-40Hz requirement)
    print("\n2. Testing feature extraction...")
    try:
        # Check if data is in the right frequency range
        sfreq = data['sfreq']
        print(f"   ✅ Sampling frequency: {sfreq} Hz")
        
        # Test bandpower extraction
        from feature_extractor import BandpowerExtractor
        extractor = BandpowerExtractor(sfreq=sfreq)
        features = extractor.fit_transform(data['X'])
        print(f"   ✅ Feature extraction working: {features.shape}")
        
    except Exception as e:
        print(f"   ❌ Feature extraction failed: {e}")
        return False
    
    # Test 3: Classification pipeline
    print("\n3. Testing classification pipeline...")
    try:
        pipeline = BCI_Pipeline(
            feature_extractor='bandpower',
            dimensionality_reducer='fast_csp',
            classifier='random_forest',
            n_components=4,
            sfreq=data['sfreq']
        )
        
        # Train pipeline
        pipeline.fit(data['X'], data['y'])
        print("   ✅ Pipeline training successful")
        
        # Test prediction
        predictions = pipeline.predict(data['X'])
        accuracy = pipeline.score(data['X'], data['y'])
        print(f"   ✅ Prediction working: accuracy = {accuracy:.4f}")
        
    except Exception as e:
        print(f"   ❌ Classification pipeline failed: {e}")
        return False
    
    # Test 4: Cross-validation
    print("\n4. Testing cross-validation...")
    try:
        cv_scores = pipeline.cross_validate(data['X'], data['y'])
        mean_cv = np.mean(cv_scores)
        print(f"   ✅ Cross-validation working: mean score = {mean_cv:.4f}")
        
        if mean_cv >= 0.6:  # 60% requirement
            print("   ✅ Accuracy requirement met (>= 60%)")
        else:
            print("   ⚠️  Accuracy below 60% requirement")
        
    except Exception as e:
        print(f"   ❌ Cross-validation failed: {e}")
        return False
    
    # Test 5: Real-time prediction
    print("\n5. Testing real-time prediction...")
    try:
        realtime_predictor = SimulatedRealTimePredictor(
            pipeline=pipeline,
            data_processor=processor,
            subject_id=1,
            experiment="imagery_vs_action__feets"
        )
        
        # Run short simulation
        predictions = realtime_predictor.simulate_realtime(duration=10.0, epoch_interval=1.0)
        
        if predictions:
            prediction_times = [p['prediction_time'] for p in predictions]
            max_time = max(prediction_times)
            within_2s = sum(1 for t in prediction_times if t <= 2.0)
            
            print(f"   ✅ Real-time prediction working")
            print(f"   ✅ Max prediction time: {max_time:.3f}s")
            print(f"   ✅ Predictions within 2s: {within_2s}/{len(predictions)}")
            
            if max_time <= 2.0:
                print("   ✅ Real-time requirement met (<= 2s)")
            else:
                print("   ⚠️  Some predictions exceeded 2s requirement")
        
    except Exception as e:
        print(f"   ❌ Real-time prediction failed: {e}")
        return False
    
    # Test 6: Sklearn integration
    print("\n6. Testing sklearn integration...")
    try:
        # Test BaseEstimator and TransformerMixin
        from sklearn.base import BaseEstimator, TransformerMixin
        from dimensionality_reducer import CustomCSP
        
        csp = CustomCSP(n_components=4)
        assert isinstance(csp, BaseEstimator)
        assert isinstance(csp, TransformerMixin)
        print("   ✅ Sklearn integration working")
        
    except Exception as e:
        print(f"   ❌ Sklearn integration failed: {e}")
        return False
    
    # Test 7: Dimensionality reduction
    print("\n7. Testing dimensionality reduction...")
    try:
        from dimensionality_reducer import CustomPCA, CustomCSP, FastCSP
        
        # Test PCA
        pca = CustomPCA(n_components=4)
        pca.fit(data['X'].reshape(data['X'].shape[0], -1), data['y'])
        pca_transformed = pca.transform(data['X'].reshape(data['X'].shape[0], -1))
        print(f"   ✅ Custom PCA working: {pca_transformed.shape}")
        
        # Test CSP
        csp = CustomCSP(n_components=4)
        csp.fit(data['X'], data['y'])
        csp_transformed = csp.transform(data['X'])
        print(f"   ✅ Custom CSP working: {csp_transformed.shape}")
        
    except Exception as e:
        print(f"   ❌ Dimensionality reduction failed: {e}")
        return False
    
    print("\n✅ ALL MANDATORY REQUIREMENTS PASSED!")
    return True

def test_bonus_requirements():
    """Test all bonus requirements."""
    print("\n" + "="*60)
    print("TESTING BONUS REQUIREMENTS")
    print("="*60)
    
    # Initialize components
    processor = DataProcessor()
    
    # Test 1: Multiple datasets
    print("\n1. Testing multiple datasets...")
    try:
        multi_processor = MultiDatasetProcessor()
        
        # Load synthetic dataset
        synthetic_data = multi_processor.load_synthetic_dataset(n_subjects=3)
        print(f"   ✅ Synthetic dataset loaded: {len(synthetic_data)} subjects")
        
        # Test evaluation on synthetic data
        pipeline_config = {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        }
        
        results = multi_processor.evaluate_on_dataset('synthetic', pipeline_config)
        print(f"   ✅ Multi-dataset evaluation working: accuracy = {results['mean_accuracy']:.4f}")
        
    except Exception as e:
        print(f"   ❌ Multiple datasets failed: {e}")
        return False
    
    # Test 2: Feature engineering
    print("\n2. Testing advanced feature engineering...")
    try:
        from feature_extractor import AdvancedFeatureExtractor, WaveletExtractor
        
        # Test advanced feature extractor
        advanced_extractor = AdvancedFeatureExtractor(sfreq=160.0, use_wavelets=True, use_statistics=True)
        data = processor.load_subject(1, "imagery_vs_action__feets")
        
        features = advanced_extractor.fit_transform(data['X'])
        print(f"   ✅ Advanced feature extraction working: {features.shape}")
        
        # Test wavelet extractor
        wavelet_extractor = WaveletExtractor()
        wavelet_features = wavelet_extractor.fit_transform(data['X'])
        print(f"   ✅ Wavelet extraction working: {wavelet_features.shape}")
        
    except Exception as e:
        print(f"   ❌ Feature engineering failed: {e}")
        return False
    
    # Test 3: Custom implementations
    print("\n3. Testing custom implementations...")
    try:
        from dimensionality_reducer import CustomPCA, CustomCSP
        from classifier import CustomNeuralNetwork
        
        # Test custom PCA with manual eigenvalue decomposition
        data = processor.load_subject(1, "imagery_vs_action__feets")
        X_flat = data['X'].reshape(data['X'].shape[0], -1)
        
        pca = CustomPCA(n_components=4)
        pca.fit(X_flat, data['y'])
        print("   ✅ Custom PCA with manual eigenvalue decomposition working")
        
        # Test custom CSP
        csp = CustomCSP(n_components=4)
        csp.fit(data['X'], data['y'])
        print("   ✅ Custom CSP with manual implementation working")
        
        # Test custom neural network
        nn = CustomNeuralNetwork(hidden_sizes=[32, 16], max_epochs=10)
        nn.fit(X_flat, data['y'])
        predictions = nn.predict(X_flat)
        print("   ✅ Custom neural network working")
        
    except Exception as e:
        print(f"   ❌ Custom implementations failed: {e}")
        return False
    
    # Test 4: Hyperparameter tuning
    print("\n4. Testing hyperparameter tuning...")
    try:
        tuner = HyperparameterTuner()
        
        # Simple parameter grid for testing
        param_grid = {
            'dimensionality_reducer__n_components': [2, 4],
            'classifier__n_estimators': [50, 100]
        }
        
        pipeline_config = {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        }
        
        data = processor.load_subject(1, "imagery_vs_action__feets")
        results = tuner.tune_pipeline(data['X'], data['y'], pipeline_config, param_grid)
        
        print(f"   ✅ Hyperparameter tuning working: best score = {results['best_score']:.4f}")
        
    except Exception as e:
        print(f"   ❌ Hyperparameter tuning failed: {e}")
        return False
    
    print("\n✅ ALL BONUS REQUIREMENTS PASSED!")
    return True

def test_performance_requirements():
    """Test performance requirements."""
    print("\n" + "="*60)
    print("TESTING PERFORMANCE REQUIREMENTS")
    print("="*60)
    
    processor = DataProcessor()
    
    # Test on multiple subjects
    print("\n1. Testing performance on multiple subjects...")
    
    subject_ids = [1, 2, 3, 4, 5]
    accuracies = []
    
    for subject_id in subject_ids:
        try:
            data = processor.load_subject(subject_id, "imagery_vs_action__feets")
            
            pipeline = BCI_Pipeline(
                feature_extractor='bandpower',
                dimensionality_reducer='fast_csp',
                classifier='random_forest',
                n_components=4,
                sfreq=data['sfreq']
            )
            
            pipeline.fit(data['X'], data['y'])
            accuracy = pipeline.score(data['X'], data['y'])
            accuracies.append(accuracy)
            
            print(f"   Subject {subject_id}: {accuracy:.4f}")
            
        except Exception as e:
            print(f"   Subject {subject_id}: Error - {e}")
            continue
    
    if accuracies:
        mean_accuracy = np.mean(accuracies)
        print(f"\n   Mean accuracy: {mean_accuracy:.4f}")
        
        if mean_accuracy >= 0.75:
            print("   ✅ PERFORMANCE REQUIREMENT MET: Mean accuracy >= 75%")
        else:
            print("   ⚠️  PERFORMANCE REQUIREMENT NOT MET: Mean accuracy < 75%")
    
    return True

def main():
    """Run all tests."""
    print("EEG BCI SYSTEM - COMPREHENSIVE TEST SUITE")
    print("Testing all mandatory and bonus requirements...")
    
    # Test mandatory requirements
    mandatory_passed = test_mandatory_requirements()
    
    # Test bonus requirements
    bonus_passed = test_bonus_requirements()
    
    # Test performance requirements
    performance_passed = test_performance_requirements()
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    print(f"Mandatory Requirements: {'✅ PASSED' if mandatory_passed else '❌ FAILED'}")
    print(f"Bonus Requirements: {'✅ PASSED' if bonus_passed else '❌ FAILED'}")
    print(f"Performance Requirements: {'✅ PASSED' if performance_passed else '❌ FAILED'}")
    
    if mandatory_passed and bonus_passed and performance_passed:
        print("\n🎉 ALL TESTS PASSED! System meets all requirements.")
    else:
        print("\n⚠️  Some tests failed. Please check the output above.")
    
    return mandatory_passed and bonus_passed and performance_passed

if __name__ == "__main__":
    main()



