#!/usr/bin/env python3
"""
Quick Pipeline Testing Script
Fast testing of all pipeline combinations to find the best one.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from data_processor import DataProcessor
from pipeline import BCI_Pipeline

def test_all_pipelines_quick(subject_id: int = 1, experiment: str = "imagery_vs_action__feets"):
    """Quick test of all pipeline combinations on a single subject."""
    
    # Define all pipeline combinations
    pipelines = [
        {'name': 'bandpower_csp_rf', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'random_forest'},
        {'name': 'bandpower_csp_svm', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'svm'},
        {'name': 'bandpower_csp_lda', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'lda'},
        {'name': 'bandpower_csp_lr', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'logistic_regression'},
        {'name': 'bandpower_csp_mlp', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'mlp'},
        
        {'name': 'bandpower_fast_csp_rf', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'random_forest'},
        {'name': 'bandpower_fast_csp_svm', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'svm'},
        {'name': 'bandpower_fast_csp_lda', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'lda'},
        {'name': 'bandpower_fast_csp_lr', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'logistic_regression'},
        {'name': 'bandpower_fast_csp_mlp', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'mlp'},
        
        {'name': 'bandpower_pca_rf', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'random_forest'},
        {'name': 'bandpower_pca_svm', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'svm'},
        {'name': 'bandpower_pca_lda', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'lda'},
        {'name': 'bandpower_pca_lr', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'logistic_regression'},
        {'name': 'bandpower_pca_mlp', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'mlp'},
        
        {'name': 'advanced_csp_rf', 'feat': 'advanced', 'dim': 'csp', 'clf': 'random_forest'},
        {'name': 'advanced_csp_svm', 'feat': 'advanced', 'dim': 'csp', 'clf': 'svm'},
        {'name': 'advanced_csp_lda', 'feat': 'advanced', 'dim': 'csp', 'clf': 'lda'},
        {'name': 'advanced_csp_lr', 'feat': 'advanced', 'dim': 'csp', 'clf': 'logistic_regression'},
        {'name': 'advanced_csp_mlp', 'feat': 'advanced', 'dim': 'csp', 'clf': 'mlp'},
        
        {'name': 'advanced_fast_csp_rf', 'feat': 'advanced', 'dim': 'fast_csp', 'clf': 'random_forest'},
        {'name': 'advanced_fast_csp_svm', 'feat': 'advanced', 'dim': 'fast_csp', 'clf': 'svm'},
        {'name': 'advanced_fast_csp_lda', 'feat': 'advanced', 'dim': 'fast_csp', 'clf': 'lda'},
        {'name': 'advanced_fast_csp_lr', 'feat': 'advanced', 'dim': 'fast_csp', 'clf': 'logistic_regression'},
        {'name': 'advanced_fast_csp_mlp', 'feat': 'advanced', 'dim': 'fast_csp', 'clf': 'mlp'},
        
        {'name': 'advanced_pca_rf', 'feat': 'advanced', 'dim': 'pca', 'clf': 'random_forest'},
        {'name': 'advanced_pca_svm', 'feat': 'advanced', 'dim': 'pca', 'clf': 'svm'},
        {'name': 'advanced_pca_lda', 'feat': 'advanced', 'dim': 'pca', 'clf': 'lda'},
        {'name': 'advanced_pca_lr', 'feat': 'advanced', 'dim': 'pca', 'clf': 'logistic_regression'},
        {'name': 'advanced_pca_mlp', 'feat': 'advanced', 'dim': 'pca', 'clf': 'mlp'},
    ]
    
    print(f"🧪 Testing {len(pipelines)} pipeline combinations on Subject {subject_id}, Experiment: {experiment}")
    print("=" * 80)
    
    # Initialize data processor
    processor = DataProcessor()
    
    # Load data
    print("Loading data...")
    data = processor.load_subject(subject_id, experiment)
    print(f"Data shape: {data['X'].shape}, Labels: {data['y'].shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
    )
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    
    results = []
    best_score = 0
    best_pipeline = None
    
    print("\nTesting pipelines...")
    print("-" * 80)
    
    for i, pipeline_config in enumerate(pipelines):
        try:
            print(f"[{i+1:2d}/{len(pipelines)}] Testing {pipeline_config['name']}...", end=" ")
            
            # Create pipeline
            pipeline = BCI_Pipeline(
                feature_extractor=pipeline_config['feat'],
                dimensionality_reducer=pipeline_config['dim'],
                classifier=pipeline_config['clf'],
                n_components=4,
                sfreq=160.0
            )
            
            # Train and test
            start_time = time.time()
            pipeline.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            test_accuracy = pipeline.score(X_test, y_test)
            
            # Cross-validation
            cv_scores = pipeline.cross_validate(X_train, y_train, cv=5)
            mean_cv = np.mean(cv_scores)
            std_cv = np.std(cv_scores)
            
            results.append({
                'pipeline': pipeline_config['name'],
                'test_accuracy': test_accuracy,
                'cv_mean': mean_cv,
                'cv_std': std_cv,
                'training_time': training_time
            })
            
            print(f"Accuracy: {test_accuracy:.4f}, CV: {mean_cv:.4f}±{std_cv:.4f}, Time: {training_time:.2f}s")
            
            # Update best
            if test_accuracy > best_score:
                best_score = test_accuracy
                best_pipeline = pipeline_config['name']
                
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'pipeline': pipeline_config['name'],
                'test_accuracy': 0.0,
                'cv_mean': 0.0,
                'cv_std': 0.0,
                'training_time': 0.0,
                'error': str(e)
            })
    
    # Convert to DataFrame and sort
    df = pd.DataFrame(results)
    df_sorted = df.sort_values('test_accuracy', ascending=False)
    
    print("\n" + "=" * 80)
    print("🏆 RESULTS SUMMARY")
    print("=" * 80)
    
    print(f"\nBest Pipeline: {best_pipeline}")
    print(f"Best Accuracy: {best_score:.4f}")
    
    print(f"\nTop 10 Pipelines:")
    print("-" * 60)
    print(df_sorted.head(10)[['pipeline', 'test_accuracy', 'cv_mean', 'cv_std', 'training_time']].to_string(index=False))
    
    print(f"\nBottom 5 Pipelines:")
    print("-" * 60)
    print(df_sorted.tail(5)[['pipeline', 'test_accuracy', 'cv_mean', 'cv_std', 'training_time']].to_string(index=False))
    
    # Performance analysis
    print(f"\n📊 PERFORMANCE ANALYSIS:")
    print(f"   Mean Accuracy: {df['test_accuracy'].mean():.4f}")
    print(f"   Std Accuracy:  {df['test_accuracy'].std():.4f}")
    print(f"   Min Accuracy:  {df['test_accuracy'].min():.4f}")
    print(f"   Max Accuracy:  {df['test_accuracy'].max():.4f}")
    
    # Best by component type
    print(f"\n🔍 BEST BY COMPONENT TYPE:")
    print("-" * 40)
    
    # Best feature extractor
    feat_performance = df.groupby(df['pipeline'].str.split('_').str[0])['test_accuracy'].mean()
    print(f"Best Feature Extractor: {feat_performance.idxmax()} ({feat_performance.max():.4f})")
    
    # Best dimensionality reducer
    dim_performance = df.groupby(df['pipeline'].str.split('_').str[1])['test_accuracy'].mean()
    print(f"Best Dimensionality Reducer: {dim_performance.idxmax()} ({dim_performance.max():.4f})")
    
    # Best classifier
    clf_performance = df.groupby(df['pipeline'].str.split('_').str[2])['test_accuracy'].mean()
    print(f"Best Classifier: {clf_performance.idxmax()} ({clf_performance.max():.4f})")
    
    return df_sorted, best_pipeline, best_score

def main():
    """Main function."""
    print("🚀 Quick Pipeline Testing")
    print("=" * 50)
    
    # Test parameters
    subject_id = 1
    experiment = "imagery_vs_action__feets"
    
    # Run test
    start_time = time.time()
    results_df, best_pipeline, best_score = test_all_pipelines_quick(subject_id, experiment)
    total_time = time.time() - start_time
    
    print(f"\n⏱️  Total testing time: {total_time:.2f} seconds")
    print(f"✅ Testing completed!")
    
    return results_df, best_pipeline, best_score

if __name__ == "__main__":
    results_df, best_pipeline, best_score = main()



