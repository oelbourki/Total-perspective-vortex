#!/usr/bin/env python3
"""
Quick Hyperparameter Tuning
Lightweight version that won't crash WSL.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split, GridSearchCV
from data_processor import DataProcessor
from pipeline import BCI_Pipeline

def quick_tune_best_pipelines(subject_ids: list = None, experiment: str = "imagery_vs_action__feets"):
    """Quick hyperparameter tuning for the best pipelines."""
    
    if subject_ids is None:
        subject_ids = [1, 2]  # Use only 2 subjects to avoid memory issues
    
    print("🚀 Quick Hyperparameter Tuning")
    print("=" * 50)
    print(f"Subjects: {subject_ids}")
    print(f"Experiment: {experiment}")
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Load data from fewer subjects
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
    print(f"Combined data: {X.shape}, Labels: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    # Define best pipelines with smaller parameter grids
    pipelines = [
        {
            'name': 'bandpower_csp_svm',
            'feat': 'bandpower', 'dim': 'csp', 'clf': 'svm',
            'params': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8],
                'classifier__C': [0.1, 1, 10, 100],
                'classifier__gamma': ['scale', 'auto', 0.01, 0.1, 1],
                'classifier__kernel': ['rbf', 'linear']
            }
        },
        {
            'name': 'bandpower_csp_lda',
            'feat': 'bandpower', 'dim': 'csp', 'clf': 'lda',
            'params': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8],
                'classifier__solver': ['svd', 'lsqr', 'eigen'],
                'classifier__shrinkage': [None, 'auto', 0.1, 0.5, 0.9]
            }
        },
        {
            'name': 'bandpower_csp_lr',
            'feat': 'bandpower', 'dim': 'csp', 'clf': 'logistic_regression',
            'params': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8],
                'classifier__C': [0.01, 0.1, 1, 10, 100],
                'classifier__penalty': ['l1', 'l2', 'none'],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        },
        {
            'name': 'bandpower_pca_lda',
            'feat': 'bandpower', 'dim': 'pca', 'clf': 'lda',
            'params': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 15],
                'classifier__solver': ['svd', 'lsqr', 'eigen'],
                'classifier__shrinkage': [None, 'auto', 0.1, 0.5, 0.9]
            }
        }
    ]
    
    results = []
    
    for i, pipeline_config in enumerate(pipelines):
        print(f"\n[{i+1}/{len(pipelines)}] Tuning {pipeline_config['name']}...")
        
        try:
            # Create base pipeline
            base_pipeline = BCI_Pipeline(
                feature_extractor=pipeline_config['feat'],
                dimensionality_reducer=pipeline_config['dim'],
                classifier=pipeline_config['clf'],
                n_components=4,
                sfreq=160.0
            )
            
            # Test default parameters
            print("  Testing default parameters...")
            start_time = time.time()
            base_pipeline.fit(X_train, y_train)
            default_accuracy = base_pipeline.score(X_test, y_test)
            default_time = time.time() - start_time
            print(f"    Default accuracy: {default_accuracy:.4f} (Time: {default_time:.2f}s)")
            
            # Run grid search with smaller grid
            print("  Running GridSearchCV...")
            search_start = time.time()
            
            # Use GridSearchCV with smaller parameter grid
            search = GridSearchCV(
                base_pipeline,
                pipeline_config['params'],
                cv=3,  # Reduced CV folds
                scoring='accuracy',
                n_jobs=1,  # Single job to avoid memory issues
                verbose=0
            )
            
            search.fit(X_train, y_train)
            search_time = time.time() - search_start
            
            # Get results
            optimized_accuracy = search.score(X_test, y_test)
            best_cv_score = search.best_score_
            
            print(f"    Best CV score: {best_cv_score:.4f}")
            print(f"    Test accuracy: {optimized_accuracy:.4f}")
            print(f"    Improvement: {optimized_accuracy - default_accuracy:.4f}")
            print(f"    Optimization time: {search_time:.2f}s")
            
            # Get predictions
            y_pred = search.predict(X_test)
            
            results.append({
                'pipeline_name': pipeline_config['name'],
                'default_accuracy': default_accuracy,
                'optimized_accuracy': optimized_accuracy,
                'improvement': optimized_accuracy - default_accuracy,
                'best_cv_score': best_cv_score,
                'best_params': search.best_params_,
                'optimization_time': search_time,
                'default_time': default_time,
                'predictions': y_pred,
                'true_labels': y_test
            })
            
        except Exception as e:
            print(f"  ERROR: {e}")
            continue
    
    return results

def analyze_quick_results(results):
    """Analyze and display quick tuning results."""
    if not results:
        print("No results to analyze!")
        return
    
    df = pd.DataFrame(results)
    df_sorted = df.sort_values('optimized_accuracy', ascending=False)
    
    print("\n" + "=" * 80)
    print("🏆 QUICK HYPERPARAMETER TUNING RESULTS")
    print("=" * 80)
    
    print(f"\nTop Pipelines by Optimized Accuracy:")
    print("-" * 60)
    top_results = df_sorted[['pipeline_name', 'default_accuracy', 'optimized_accuracy', 
                            'improvement', 'best_cv_score', 'optimization_time']]
    print(top_results.to_string(index=False, float_format='%.4f'))
    
    # Best overall
    best = df_sorted.iloc[0]
    print(f"\n🥇 BEST PIPELINE:")
    print(f"   Pipeline: {best['pipeline_name']}")
    print(f"   Optimized Accuracy: {best['optimized_accuracy']:.4f}")
    print(f"   Improvement: {best['improvement']:.4f}")
    print(f"   Best CV Score: {best['best_cv_score']:.4f}")
    
    # Best parameters
    print(f"\n🔧 BEST PARAMETERS FOR {best['pipeline_name']}:")
    print("-" * 50)
    for param, value in best['best_params'].items():
        print(f"   {param}: {value}")
    
    # Improvement analysis
    print(f"\n📈 IMPROVEMENT ANALYSIS:")
    print(f"   Mean Improvement: {df['improvement'].mean():.4f}")
    print(f"   Max Improvement: {df['improvement'].max():.4f}")
    print(f"   Pipelines with improvement: {(df['improvement'] > 0).sum()}/{len(df)}")
    
    return df_sorted

def main():
    """Main function."""
    print("🚀 Quick Hyperparameter Tuning")
    print("=" * 50)
    
    # Run quick tuning
    results = quick_tune_best_pipelines(
        subject_ids=[1, 2],  # Use only 2 subjects
        experiment="imagery_vs_action__feets"
    )
    
    if results:
        # Analyze results
        df_sorted = analyze_quick_results(results)
        
        print("\n✅ Quick hyperparameter tuning completed!")
        print(f"🏆 Best pipeline: {df_sorted.iloc[0]['pipeline_name']}")
        print(f"📈 Best accuracy: {df_sorted.iloc[0]['optimized_accuracy']:.4f}")
        
        return df_sorted
    else:
        print("❌ No results obtained!")
        return None

if __name__ == "__main__":
    results_df = main()
