#!/usr/bin/env python3
"""
Hyperparameter Tuning for Best Pipelines
Focuses on the top performing pipelines from the initial test.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split, RandomizedSearchCV, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix
from data_processor import DataProcessor
from pipeline import BCI_Pipeline
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

class BestPipelineTuner:
    """Hyperparameter tuning for the best performing pipelines."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        """Initialize the tuner."""
        self.data_processor = DataProcessor(data_path)
        self.results = []
        
    def get_best_pipelines(self):
        """Get the best performing pipelines from the initial test."""
        return [
            {'name': 'bandpower_csp_svm', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'svm'},
            {'name': 'bandpower_csp_lda', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'lda'},
            {'name': 'bandpower_csp_lr', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'logistic_regression'},
            {'name': 'bandpower_fast_csp_lr', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'logistic_regression'},
            {'name': 'bandpower_fast_csp_lda', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'lda'},
            {'name': 'bandpower_pca_lr', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'logistic_regression'},
            {'name': 'bandpower_pca_lda', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'lda'},
            {'name': 'advanced_pca_svm', 'feat': 'advanced', 'dim': 'pca', 'clf': 'svm'},
        ]
    
    def get_hyperparameter_grids(self):
        """Get hyperparameter grids for each pipeline type."""
        return {
            'svm': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 12, 15, 20],
                'classifier__C': [0.01, 0.1, 1, 10, 100, 1000],
                'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1, 1, 10],
                'classifier__kernel': ['rbf', 'linear', 'poly', 'sigmoid'],
                'classifier__degree': [2, 3, 4, 5],  # for poly kernel
                'classifier__coef0': [0.0, 0.1, 1.0, 10.0]  # for poly/sigmoid
            },
            'lda': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 12, 15, 20],
                'classifier__solver': ['svd', 'lsqr', 'eigen'],
                'classifier__shrinkage': [None, 'auto', 0.1, 0.3, 0.5, 0.7, 0.9],
                'classifier__store_covariance': [True, False]
            },
            'logistic_regression': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 12, 15, 20],
                'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
                'classifier__penalty': ['l1', 'l2', 'elasticnet', 'none'],
                'classifier__solver': ['newton-cg', 'lbfgs', 'liblinear', 'sag', 'saga'],
                'classifier__max_iter': [100, 500, 1000, 2000],
                'classifier__l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9]  # for elasticnet
            }
        }
    
    def load_combined_data(self, subject_ids: list, experiment: str):
        """Load and combine data from multiple subjects."""
        all_X = []
        all_y = []
        
        print(f"Loading data from subjects: {subject_ids}")
        for subject_id in subject_ids:
            try:
                data = self.data_processor.load_subject(subject_id, experiment)
                all_X.append(data['X'])
                all_y.append(data['y'])
                print(f"  Subject {subject_id}: {data['X'].shape}")
            except Exception as e:
                print(f"  Error loading subject {subject_id}: {e}")
                continue
        
        if not all_X:
            raise ValueError("No data loaded!")
        
        X = np.vstack(all_X)
        y = np.hstack(all_y)
        print(f"Combined data: {X.shape}, Labels: {y.shape}")
        return X, y
    
    def tune_pipeline(self, pipeline_config: dict, X_train: np.ndarray, y_train: np.ndarray, 
                     X_test: np.ndarray, y_test: np.ndarray, n_iter: int = 100):
        """Tune hyperparameters for a single pipeline."""
        
        print(f"\n🔧 Tuning {pipeline_config['name']}...")
        print("-" * 50)
        
        # Get hyperparameter grid
        clf_name = pipeline_config['clf']
        param_grid = self.get_hyperparameter_grids().get(clf_name, {})
        
        if not param_grid:
            print(f"  No hyperparameter grid for {clf_name}, using default parameters")
            return self.test_default_pipeline(pipeline_config, X_train, y_train, X_test, y_test)
        
        # Create base pipeline
        base_pipeline = BCI_Pipeline(
            feature_extractor=pipeline_config['feat'],
            dimensionality_reducer=pipeline_config['dim'],
            classifier=pipeline_config['clf'],
            n_components=4,
            sfreq=160.0
        )
        
        # Test default parameters first
        print("  Testing default parameters...")
        default_start = time.time()
        base_pipeline.fit(X_train, y_train)
        default_accuracy = base_pipeline.score(X_test, y_test)
        default_time = time.time() - default_start
        print(f"    Default accuracy: {default_accuracy:.4f} (Time: {default_time:.2f}s)")
        
        # Run hyperparameter optimization
        print(f"  Running RandomizedSearchCV with {n_iter} iterations...")
        search_start = time.time()
        
        search = RandomizedSearchCV(
            base_pipeline,
            param_grid,
            n_iter=n_iter,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            random_state=42,
            verbose=0
        )
        
        search.fit(X_train, y_train)
        search_time = time.time() - search_start
        
        # Get optimized results
        optimized_accuracy = search.score(X_test, y_test)
        cv_scores = search.cv_results_['mean_test_score']
        cv_std = search.cv_results_['std_test_score']
        
        print(f"    Best CV score: {search.best_score_:.4f} ± {cv_std[search.best_index_]:.4f}")
        print(f"    Test accuracy: {optimized_accuracy:.4f}")
        print(f"    Improvement: {optimized_accuracy - default_accuracy:.4f}")
        print(f"    Optimization time: {search_time:.2f}s")
        
        # Get predictions for detailed analysis
        y_pred = search.predict(X_test)
        
        return {
            'pipeline_name': pipeline_config['name'],
            'default_accuracy': default_accuracy,
            'optimized_accuracy': optimized_accuracy,
            'improvement': optimized_accuracy - default_accuracy,
            'best_cv_score': search.best_score_,
            'cv_std': cv_std[search.best_index_],
            'best_params': search.best_params_,
            'optimization_time': search_time,
            'default_time': default_time,
            'predictions': y_pred,
            'true_labels': y_test,
            'n_iterations': n_iter
        }
    
    def test_default_pipeline(self, pipeline_config: dict, X_train: np.ndarray, y_train: np.ndarray, 
                             X_test: np.ndarray, y_test: np.ndarray):
        """Test pipeline with default parameters."""
        pipeline = BCI_Pipeline(
            feature_extractor=pipeline_config['feat'],
            dimensionality_reducer=pipeline_config['dim'],
            classifier=pipeline_config['clf'],
            n_components=4,
            sfreq=160.0
        )
        
        start_time = time.time()
        pipeline.fit(X_train, y_train)
        accuracy = pipeline.score(X_test, y_test)
        training_time = time.time() - start_time
        
        y_pred = pipeline.predict(X_test)
        
        return {
            'pipeline_name': pipeline_config['name'],
            'default_accuracy': accuracy,
            'optimized_accuracy': accuracy,
            'improvement': 0.0,
            'best_cv_score': accuracy,
            'cv_std': 0.0,
            'best_params': {},
            'optimization_time': 0.0,
            'default_time': training_time,
            'predictions': y_pred,
            'true_labels': y_test,
            'n_iterations': 0
        }
    
    def tune_all_best_pipelines(self, subject_ids: list = None, experiment: str = "imagery_vs_action__feets", 
                               n_iter: int = 100):
        """Tune hyperparameters for all best pipelines."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 Hyperparameter Tuning for Best Pipelines")
        print("=" * 60)
        print(f"Subjects: {subject_ids}")
        print(f"Experiment: {experiment}")
        print(f"Iterations per pipeline: {n_iter}")
        
        # Load data
        X, y = self.load_combined_data(subject_ids, experiment)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Get best pipelines
        best_pipelines = self.get_best_pipelines()
        
        print(f"\nTuning {len(best_pipelines)} best pipelines...")
        print("=" * 60)
        
        total_start = time.time()
        
        for i, pipeline_config in enumerate(best_pipelines):
            print(f"\n[{i+1}/{len(best_pipelines)}] {pipeline_config['name']}")
            
            try:
                result = self.tune_pipeline(
                    pipeline_config, X_train, y_train, X_test, y_test, n_iter
                )
                self.results.append(result)
                
            except Exception as e:
                print(f"  ERROR: {e}")
                continue
        
        total_time = time.time() - total_start
        print(f"\n⏱️  Total tuning time: {total_time:.2f} seconds")
        
        return self.results
    
    def analyze_results(self):
        """Analyze and summarize tuning results."""
        if not self.results:
            print("No results to analyze!")
            return
        
        df = pd.DataFrame(self.results)
        
        print("\n" + "=" * 80)
        print("🏆 HYPERPARAMETER TUNING RESULTS")
        print("=" * 80)
        
        # Sort by optimized accuracy
        df_sorted = df.sort_values('optimized_accuracy', ascending=False)
        
        print(f"\nTop 5 Optimized Pipelines:")
        print("-" * 60)
        top_5 = df_sorted.head(5)[['pipeline_name', 'default_accuracy', 'optimized_accuracy', 
                                   'improvement', 'best_cv_score', 'optimization_time']]
        print(top_5.to_string(index=False, float_format='%.4f'))
        
        # Best overall
        best = df_sorted.iloc[0]
        print(f"\n🥇 BEST OVERALL PIPELINE:")
        print(f"   Pipeline: {best['pipeline_name']}")
        print(f"   Optimized Accuracy: {best['optimized_accuracy']:.4f}")
        print(f"   Improvement: {best['improvement']:.4f}")
        print(f"   Best CV Score: {best['best_cv_score']:.4f} ± {best['cv_std']:.4f}")
        
        # Improvement analysis
        print(f"\n📈 IMPROVEMENT ANALYSIS:")
        print(f"   Mean Improvement: {df['improvement'].mean():.4f}")
        print(f"   Max Improvement: {df['improvement'].max():.4f}")
        print(f"   Pipelines with improvement: {(df['improvement'] > 0).sum()}/{len(df)}")
        
        # Best parameters for top pipeline
        print(f"\n🔧 BEST PARAMETERS FOR {best['pipeline_name']}:")
        print("-" * 50)
        for param, value in best['best_params'].items():
            print(f"   {param}: {value}")
        
        return df_sorted
    
    def create_visualizations(self, save_path: str = "tuning_results"):
        """Create visualizations of tuning results."""
        if not self.results:
            print("No results to visualize!")
            return
        
        df = pd.DataFrame(self.results)
        
        # Create output directory
        from pathlib import Path
        Path(save_path).mkdir(exist_ok=True)
        
        # 1. Accuracy comparison
        plt.figure(figsize=(15, 10))
        
        # Default vs Optimized accuracy
        plt.subplot(2, 2, 1)
        x = np.arange(len(df))
        width = 0.35
        
        plt.bar(x - width/2, df['default_accuracy'], width, label='Default', alpha=0.7, color='skyblue')
        plt.bar(x + width/2, df['optimized_accuracy'], width, label='Optimized', alpha=0.7, color='lightcoral')
        
        plt.xlabel('Pipeline')
        plt.ylabel('Accuracy')
        plt.title('Default vs Optimized Accuracy')
        plt.xticks(x, df['pipeline_name'], rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Improvement bar chart
        plt.subplot(2, 2, 2)
        colors = ['green' if x > 0 else 'red' for x in df['improvement']]
        plt.bar(range(len(df)), df['improvement'], color=colors, alpha=0.7)
        plt.xlabel('Pipeline')
        plt.ylabel('Improvement')
        plt.title('Accuracy Improvement')
        plt.xticks(range(len(df)), df['pipeline_name'], rotation=45, ha='right')
        plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        plt.grid(True, alpha=0.3)
        
        # CV scores
        plt.subplot(2, 2, 3)
        plt.errorbar(range(len(df)), df['best_cv_score'], yerr=df['cv_std'], 
                    fmt='o', capsize=5, alpha=0.7, color='purple')
        plt.xlabel('Pipeline')
        plt.ylabel('CV Score')
        plt.title('Cross-Validation Scores')
        plt.xticks(range(len(df)), df['pipeline_name'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # Optimization time
        plt.subplot(2, 2, 4)
        plt.bar(range(len(df)), df['optimization_time'], alpha=0.7, color='orange')
        plt.xlabel('Pipeline')
        plt.ylabel('Time (seconds)')
        plt.title('Optimization Time')
        plt.xticks(range(len(df)), df['pipeline_name'], rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/tuning_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualizations saved to {save_path}/")
    
    def save_results(self, filename: str = None):
        """Save results to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"hyperparameter_tuning_results_{timestamp}.json"
        
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = []
        for result in self.results:
            result_copy = result.copy()
            if 'predictions' in result_copy:
                result_copy['predictions'] = result_copy['predictions'].tolist()
            if 'true_labels' in result_copy:
                result_copy['true_labels'] = result_copy['true_labels'].tolist()
            results_serializable.append(result_copy)
        
        with open(filename, 'w') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'total_pipelines': len(self.results),
                'results': results_serializable
            }, f, indent=2)
        
        print(f"Results saved to {filename}")

def main():
    """Main function."""
    print("🚀 Hyperparameter Tuning for Best Pipelines")
    print("=" * 60)
    
    # Initialize tuner
    tuner = BestPipelineTuner()
    
    # Tune all best pipelines
    results = tuner.tune_all_best_pipelines(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets",
        n_iter=100  # Number of hyperparameter combinations to try
    )
    
    # Analyze results
    df_sorted = tuner.analyze_results()
    
    # Create visualizations
    tuner.create_visualizations()
    
    # Save results
    tuner.save_results()
    
    print("\n✅ Hyperparameter tuning completed!")
    
    return df_sorted

if __name__ == "__main__":
    results_df = main()

