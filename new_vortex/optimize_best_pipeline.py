#!/usr/bin/env python3
"""
Optimize the Best Pipeline
After finding the best pipeline, optimize its hyperparameters.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from data_processor import DataProcessor
from pipeline import BCI_Pipeline

def optimize_pipeline_hyperparameters(pipeline_name: str, subject_ids: list = None, 
                                    experiment: str = "imagery_vs_action__feets"):
    """Optimize hyperparameters for the best pipeline."""
    
    if subject_ids is None:
        subject_ids = [1, 2, 3, 4, 5]
    
    print(f"🔧 Optimizing hyperparameters for: {pipeline_name}")
    print(f"Subjects: {subject_ids}")
    print(f"Experiment: {experiment}")
    print("=" * 60)
    
    # Parse pipeline name
    parts = pipeline_name.split('_')
    feature_extractor = parts[0]
    dimensionality_reducer = parts[1]
    classifier = parts[2]
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Load and combine data from multiple subjects
    all_X = []
    all_y = []
    
    for subject_id in subject_ids:
        try:
            data = processor.load_subject(subject_id, experiment)
            all_X.append(data['X'])
            all_y.append(data['y'])
            print(f"Loaded subject {subject_id}: {data['X'].shape}")
        except Exception as e:
            print(f"Error loading subject {subject_id}: {e}")
            continue
    
    if not all_X:
        print("No data loaded!")
        return None
    
    # Combine data
    X = np.vstack(all_X)
    y = np.hstack(all_y)
    print(f"Combined data shape: {X.shape}, Labels: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Define parameter grids based on pipeline components
    param_grids = {
        'bandpower_csp_random_forest': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        },
        'bandpower_csp_svm': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__C': [0.1, 1, 10, 100],
            'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1],
            'classifier__kernel': ['rbf', 'linear', 'poly']
        },
        'bandpower_csp_lda': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__solver': ['svd', 'lsqr', 'eigen'],
            'classifier__shrinkage': [None, 'auto', 0.1, 0.5, 0.9]
        },
        'bandpower_fast_csp_random_forest': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        },
        'bandpower_pca_random_forest': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 15, 20],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        }
    }
    
    # Get parameter grid for this pipeline
    param_grid = param_grids.get(pipeline_name, param_grids['bandpower_csp_random_forest'])
    
    print(f"\nParameter grid: {param_grid}")
    
    # Create base pipeline
    base_pipeline = BCI_Pipeline(
        feature_extractor=feature_extractor,
        dimensionality_reducer=dimensionality_reducer,
        classifier=classifier,
        n_components=4,
        sfreq=160.0
    )
    
    # Use RandomizedSearchCV for faster optimization
    print("\n🔍 Running hyperparameter optimization...")
    start_time = time.time()
    
    search = RandomizedSearchCV(
        base_pipeline,
        param_grid,
        n_iter=50,  # Number of parameter settings sampled
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    search.fit(X_train, y_train)
    
    optimization_time = time.time() - start_time
    
    print(f"\n⏱️  Optimization time: {optimization_time:.2f} seconds")
    
    # Results
    print(f"\n🏆 BEST PARAMETERS:")
    print("-" * 40)
    for param, value in search.best_params_.items():
        print(f"  {param}: {value}")
    
    print(f"\n📊 PERFORMANCE:")
    print(f"  Best CV Score: {search.best_score_:.4f}")
    
    # Test on held-out test set
    test_accuracy = search.score(X_test, y_test)
    print(f"  Test Accuracy: {test_accuracy:.4f}")
    
    # Compare with default parameters
    default_pipeline = BCI_Pipeline(
        feature_extractor=feature_extractor,
        dimensionality_reducer=dimensionality_reducer,
        classifier=classifier,
        n_components=4,
        sfreq=160.0
    )
    default_pipeline.fit(X_train, y_train)
    default_accuracy = default_pipeline.score(X_test, y_test)
    
    print(f"  Default Accuracy: {default_accuracy:.4f}")
    print(f"  Improvement: {test_accuracy - default_accuracy:.4f}")
    
    return {
        'pipeline_name': pipeline_name,
        'best_params': search.best_params_,
        'best_cv_score': search.best_score_,
        'test_accuracy': test_accuracy,
        'default_accuracy': default_accuracy,
        'improvement': test_accuracy - default_accuracy,
        'optimization_time': optimization_time
    }

def main():
    """Main function."""
    print("🚀 Pipeline Hyperparameter Optimization")
    print("=" * 50)
    
    # First, run quick test to find best pipeline
    print("Step 1: Finding best pipeline...")
    from quick_pipeline_test import test_all_pipelines_quick
    
    results_df, best_pipeline, best_score = test_all_pipelines_quick()
    
    print(f"\nStep 2: Optimizing best pipeline: {best_pipeline}")
    
    # Optimize the best pipeline
    optimization_results = optimize_pipeline_hyperparameters(best_pipeline)
    
    if optimization_results:
        print(f"\n✅ Optimization completed!")
        print(f"🏆 Best pipeline: {best_pipeline}")
        print(f"📈 Optimized accuracy: {optimization_results['test_accuracy']:.4f}")
        print(f"📈 Improvement: {optimization_results['improvement']:.4f}")
    
    return optimization_results

if __name__ == "__main__":
    results = main()



