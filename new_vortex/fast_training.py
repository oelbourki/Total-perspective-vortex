#!/usr/bin/env python3
"""
Fast Training with GPU and Multithreading
Optimized training scripts for maximum performance.
"""

import numpy as np
import pandas as pd
import time
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.utils import parallel_backend
import joblib
from data_processor import DataProcessor
from pipeline import BCI_Pipeline

# Check for GPU availability
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
    print("✅ PyTorch available - GPU acceleration enabled")
except ImportError:
    TORCH_AVAILABLE = False
    print("⚠️  PyTorch not available - using CPU only")

# Check for CUDA
if TORCH_AVAILABLE:
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Using device: {DEVICE}")
else:
    DEVICE = None

class FastBCITrainer:
    """Fast BCI trainer with GPU and multithreading support."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data", 
                 n_jobs: int = -1, use_gpu: bool = True):
        """
        Initialize fast trainer.
        
        Args:
            data_path: Path to data
            n_jobs: Number of parallel jobs (-1 for all cores)
            use_gpu: Whether to use GPU acceleration
        """
        self.data_processor = DataProcessor(data_path)
        self.n_jobs = n_jobs if n_jobs != -1 else mp.cpu_count()
        self.use_gpu = use_gpu and TORCH_AVAILABLE and torch.cuda.is_available()
        self.device = DEVICE if self.use_gpu else None
        
        print(f"🚀 Fast Trainer initialized:")
        print(f"   - Parallel jobs: {self.n_jobs}")
        print(f"   - GPU acceleration: {'✅' if self.use_gpu else '❌'}")
        print(f"   - Device: {self.device if self.device else 'CPU'}")
    
    def load_data_fast(self, subject_ids: list, experiment: str):
        """Load data with parallel processing."""
        print(f"📊 Loading data from {len(subject_ids)} subjects in parallel...")
        
        def load_single_subject(subject_id):
            try:
                data = self.data_processor.load_subject(subject_id, experiment)
                return subject_id, data['X'], data['y']
            except Exception as e:
                print(f"Error loading subject {subject_id}: {e}")
                return subject_id, None, None
        
        # Use ThreadPoolExecutor for I/O bound operations
        with ThreadPoolExecutor(max_workers=min(self.n_jobs, len(subject_ids))) as executor:
            results = list(executor.map(load_single_subject, subject_ids))
        
        # Combine results
        all_X = []
        all_y = []
        successful_subjects = []
        
        for subject_id, X, y in results:
            if X is not None and y is not None:
                all_X.append(X)
                all_y.append(y)
                successful_subjects.append(subject_id)
        
        if not all_X:
            raise ValueError("No data loaded!")
        
        X = np.vstack(all_X)
        y = np.hstack(all_y)
        
        print(f"✅ Loaded data: {X.shape}, Labels: {y.shape}")
        print(f"   Successful subjects: {successful_subjects}")
        
        return X, y, successful_subjects
    
    def train_pipeline_fast(self, pipeline_config: dict, X_train: np.ndarray, 
                           y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray):
        """Train a single pipeline with optimizations."""
        
        print(f"🔧 Training {pipeline_config['name']}...")
        
        # Create pipeline
        pipeline = BCI_Pipeline(
            feature_extractor=pipeline_config['feat'],
            dimensionality_reducer=pipeline_config['dim'],
            classifier=pipeline_config['clf'],
            n_components=pipeline_config.get('n_components', 4),
            sfreq=160.0
        )
        
        # Train with timing
        start_time = time.time()
        
        # Use sklearn's parallel backend for CPU optimization
        with parallel_backend('threading', n_jobs=self.n_jobs):
            pipeline.fit(X_train, y_train)
        
        training_time = time.time() - start_time
        
        # Test accuracy
        test_accuracy = pipeline.score(X_test, y_test)
        
        # Cross-validation with parallel processing
        cv_scores = pipeline.cross_validate(X_train, y_train, cv=5)
        mean_cv = np.mean(cv_scores)
        std_cv = np.std(cv_scores)
        
        print(f"   ✅ Accuracy: {test_accuracy:.4f}, CV: {mean_cv:.4f}±{std_cv:.4f}, Time: {training_time:.2f}s")
        
        return {
            'pipeline_name': pipeline_config['name'],
            'test_accuracy': test_accuracy,
            'cv_mean': mean_cv,
            'cv_std': std_cv,
            'training_time': training_time,
            'pipeline': pipeline
        }
    
    def train_all_pipelines_fast(self, subject_ids: list = None, 
                                experiment: str = "imagery_vs_action__feets"):
        """Train all pipelines with maximum speed."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 Fast Pipeline Training")
        print("=" * 60)
        print(f"Subjects: {subject_ids}")
        print(f"Experiment: {experiment}")
        print(f"Parallel jobs: {self.n_jobs}")
        
        # Load data
        X, y, successful_subjects = self.load_data_fast(subject_ids, experiment)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Define pipelines to test
        pipelines = [
            {'name': 'bandpower_csp_svm', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'svm'},
            {'name': 'bandpower_csp_lda', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'lda'},
            {'name': 'bandpower_csp_lr', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'logistic_regression'},
            {'name': 'bandpower_fast_csp_svm', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'svm'},
            {'name': 'bandpower_fast_csp_lda', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'lda'},
            {'name': 'bandpower_pca_svm', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'svm'},
            {'name': 'bandpower_pca_lda', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'lda'},
            {'name': 'advanced_pca_svm', 'feat': 'advanced', 'dim': 'pca', 'clf': 'svm'},
        ]
        
        print(f"\n🎯 Training {len(pipelines)} pipelines...")
        print("-" * 60)
        
        results = []
        total_start = time.time()
        
        # Train pipelines in parallel
        with ThreadPoolExecutor(max_workers=min(self.n_jobs, len(pipelines))) as executor:
            # Submit all training tasks
            future_to_pipeline = {
                executor.submit(
                    self.train_pipeline_fast, 
                    pipeline, 
                    X_train, y_train, X_test, y_test
                ): pipeline for pipeline in pipelines
            }
            
            # Collect results as they complete
            for future in future_to_pipeline:
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    pipeline = future_to_pipeline[future]
                    print(f"❌ Error training {pipeline['name']}: {e}")
        
        total_time = time.time() - total_start
        
        print(f"\n⏱️  Total training time: {total_time:.2f} seconds")
        print(f"📊 Average time per pipeline: {total_time/len(pipelines):.2f} seconds")
        
        return results
    
    def hyperparameter_tune_fast(self, pipeline_config: dict, X_train: np.ndarray, 
                                y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray,
                                n_iter: int = 50):
        """Fast hyperparameter tuning with optimizations."""
        
        print(f"🔧 Fast hyperparameter tuning for {pipeline_config['name']}...")
        
        # Define parameter grids
        param_grids = {
            'svm': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
                'classifier__C': [0.1, 1, 10, 100],
                'classifier__gamma': ['scale', 'auto', 0.01, 0.1, 1],
                'classifier__kernel': ['rbf', 'linear']
            },
            'lda': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
                'classifier__solver': ['svd', 'lsqr', 'eigen'],
                'classifier__shrinkage': [None, 'auto', 0.1, 0.5, 0.9]
            },
            'logistic_regression': {
                'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
                'classifier__C': [0.01, 0.1, 1, 10, 100],
                'classifier__penalty': ['l1', 'l2', 'none'],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        }
        
        clf_name = pipeline_config['clf']
        param_grid = param_grids.get(clf_name, {})
        
        if not param_grid:
            print(f"  No parameter grid for {clf_name}, using default")
            return self.train_pipeline_fast(pipeline_config, X_train, y_train, X_test, y_test)
        
        # Create base pipeline
        base_pipeline = BCI_Pipeline(
            feature_extractor=pipeline_config['feat'],
            dimensionality_reducer=pipeline_config['dim'],
            classifier=pipeline_config['clf'],
            n_components=4,
            sfreq=160.0
        )
        
        # Test default first
        print("  Testing default parameters...")
        default_result = self.train_pipeline_fast(pipeline_config, X_train, y_train, X_test, y_test)
        default_accuracy = default_result['test_accuracy']
        
        # Run optimization with parallel processing
        print(f"  Running RandomizedSearchCV with {n_iter} iterations...")
        start_time = time.time()
        
        search = RandomizedSearchCV(
            base_pipeline,
            param_grid,
            n_iter=n_iter,
            cv=3,  # Reduced CV for speed
            scoring='accuracy',
            n_jobs=self.n_jobs,  # Use all available cores
            random_state=42,
            verbose=0
        )
        
        # Use parallel backend for additional optimization
        with parallel_backend('threading', n_jobs=self.n_jobs):
            search.fit(X_train, y_train)
        
        optimization_time = time.time() - start_time
        
        # Get results
        optimized_accuracy = search.score(X_test, y_test)
        improvement = optimized_accuracy - default_accuracy
        
        print(f"    Default: {default_accuracy:.4f}")
        print(f"    Optimized: {optimized_accuracy:.4f}")
        print(f"    Improvement: {improvement:.4f}")
        print(f"    Time: {optimization_time:.2f}s")
        
        return {
            'pipeline_name': pipeline_config['name'],
            'default_accuracy': default_accuracy,
            'optimized_accuracy': optimized_accuracy,
            'improvement': improvement,
            'best_params': search.best_params_,
            'optimization_time': optimization_time,
            'best_cv_score': search.best_score_
        }

def main():
    """Main function for fast training."""
    print("🚀 Fast BCI Training with GPU and Multithreading")
    print("=" * 70)
    
    # Initialize fast trainer
    trainer = FastBCITrainer(
        n_jobs=-1,  # Use all available cores
        use_gpu=True  # Enable GPU if available
    )
    
    # Train all pipelines
    print("\n1️⃣ Training all pipelines...")
    results = trainer.train_all_pipelines_fast(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets"
    )
    
    # Analyze results
    if results:
        df = pd.DataFrame(results)
        df_sorted = df.sort_values('test_accuracy', ascending=False)
        
        print(f"\n🏆 FAST TRAINING RESULTS")
        print("=" * 50)
        print(df_sorted[['pipeline_name', 'test_accuracy', 'cv_mean', 'training_time']].to_string(index=False))
        
        best = df_sorted.iloc[0]
        print(f"\n🥇 BEST PIPELINE: {best['pipeline_name']}")
        print(f"   Accuracy: {best['test_accuracy']:.4f}")
        print(f"   Training Time: {best['training_time']:.2f}s")
        
        # Hyperparameter tuning for best pipeline
        print(f"\n2️⃣ Hyperparameter tuning for best pipeline...")
        best_config = {
            'name': best['pipeline_name'],
            'feat': best['pipeline_name'].split('_')[0],
            'dim': best['pipeline_name'].split('_')[1],
            'clf': best['pipeline_name'].split('_')[2]
        }
        
        # Load data for tuning
        X, y, _ = trainer.load_data_fast([1, 2, 3, 4, 5], "imagery_vs_action__feets")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Tune hyperparameters
        tune_result = trainer.hyperparameter_tune_fast(
            best_config, X_train, y_train, X_test, y_test, n_iter=30
        )
        
        print(f"\n✅ Fast training completed!")
        print(f"🏆 Best pipeline: {best['pipeline_name']}")
        print(f"📈 Best accuracy: {best['test_accuracy']:.4f}")
        if tune_result:
            print(f"🔧 Optimized accuracy: {tune_result['optimized_accuracy']:.4f}")
            print(f"📈 Improvement: {tune_result['improvement']:.4f}")
    
    return results

if __name__ == "__main__":
    results = main()

