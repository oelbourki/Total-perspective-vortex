#!/usr/bin/env python3
"""
Compare All Models
Comprehensive comparison of traditional ML and deep learning models.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from data_processor import DataProcessor
from pipeline import BCI_Pipeline
from deep_learning_models import DeepLearningTrainer

class ModelComparator:
    """Compare all available models."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        self.data_processor = DataProcessor(data_path)
        self.dl_trainer = DeepLearningTrainer(data_path)
        
    def load_data(self, subject_ids: list, experiment: str):
        """Load data for comparison."""
        print(f"📊 Loading data from subjects: {subject_ids}")
        
        all_X = []
        all_y = []
        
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
        
        print(f"✅ Combined data: {X.shape}, Labels: {y.shape}")
        return X, y
    
    def train_traditional_models(self, X_train, y_train, X_test, y_test):
        """Train traditional ML models."""
        print("\n🔧 Training Traditional ML Models...")
        
        # Define traditional models
        traditional_models = [
            {'name': 'bandpower_csp_svm', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'svm'},
            {'name': 'bandpower_csp_lda', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'lda'},
            {'name': 'bandpower_csp_lr', 'feat': 'bandpower', 'dim': 'csp', 'clf': 'logistic_regression'},
            {'name': 'bandpower_fast_csp_svm', 'feat': 'bandpower', 'dim': 'fast_csp', 'clf': 'svm'},
            {'name': 'bandpower_pca_svm', 'feat': 'bandpower', 'dim': 'pca', 'clf': 'svm'},
            {'name': 'advanced_csp_svm', 'feat': 'advanced', 'dim': 'csp', 'clf': 'svm'},
        ]
        
        results = []
        
        for model_config in traditional_models:
            try:
                print(f"  Training {model_config['name']}...")
                
                # Create pipeline
                pipeline = BCI_Pipeline(
                    feature_extractor=model_config['feat'],
                    dimensionality_reducer=model_config['dim'],
                    classifier=model_config['clf'],
                    n_components=4,
                    sfreq=160.0
                )
                
                # Train and test
                start_time = time.time()
                pipeline.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                test_accuracy = pipeline.score(X_test, y_test)
                cv_scores = pipeline.cross_validate(X_train, y_train, cv=5)
                mean_cv = np.mean(cv_scores)
                std_cv = np.std(cv_scores)
                
                results.append({
                    'model_name': model_config['name'],
                    'model_type': 'Traditional ML',
                    'test_accuracy': test_accuracy,
                    'cv_mean': mean_cv,
                    'cv_std': std_cv,
                    'training_time': training_time
                })
                
                print(f"    ✅ Accuracy: {test_accuracy:.4f}, Time: {training_time:.2f}s")
                
            except Exception as e:
                print(f"    ❌ Error: {e}")
                continue
        
        return results
    
    def train_deep_learning_models(self, X_train, y_train, X_test, y_test):
        """Train deep learning models."""
        print("\n🧠 Training Deep Learning Models...")
        
        # Preprocess data for deep learning
        X_train_proc, y_train_proc = self.dl_trainer.preprocess_data(X_train, y_train)
        X_test_proc, y_test_proc = self.dl_trainer.preprocess_data(X_test, y_test)
        
        # Convert to PyTorch tensors
        import torch
        X_train_tensor = torch.tensor(X_train_proc, dtype=torch.float32)
        y_train_tensor = torch.tensor(y_train_proc, dtype=torch.long)
        X_test_tensor = torch.tensor(X_test_proc, dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test_proc, dtype=torch.long)
        
        # Train deep learning models
        dl_results = self.dl_trainer.train_all_models(
            subject_ids=[1, 2, 3, 4, 5],  # Will be overridden by data
            experiment="imagery_vs_action__feets"
        )
        
        # Convert to standard format
        results = []
        for result in dl_results:
            results.append({
                'model_name': result['model_name'],
                'model_type': 'Deep Learning',
                'test_accuracy': result['final_test_accuracy'] / 100.0,  # Convert to 0-1 scale
                'cv_mean': result['final_test_accuracy'] / 100.0,
                'cv_std': 0.0,  # Not available for DL models
                'training_time': result['training_time']
            })
        
        return results
    
    def compare_all_models(self, subject_ids: list = None, experiment: str = "imagery_vs_action__feets"):
        """Compare all models."""
        
        if subject_ids is None:
            subject_ids = [1, 2, 3, 4, 5]
        
        print("🚀 Comprehensive Model Comparison")
        print("=" * 70)
        print(f"Subjects: {subject_ids}")
        print(f"Experiment: {experiment}")
        
        # Load data
        X, y = self.load_data(subject_ids, experiment)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Train traditional models
        traditional_results = self.train_traditional_models(X_train, y_train, X_test, y_test)
        
        # Train deep learning models
        dl_results = self.train_deep_learning_models(X_train, y_train, X_test, y_test)
        
        # Combine results
        all_results = traditional_results + dl_results
        
        return all_results
    
    def analyze_results(self, results):
        """Analyze and display results."""
        if not results:
            print("No results to analyze!")
            return
        
        df = pd.DataFrame(results)
        
        print(f"\n🏆 COMPREHENSIVE MODEL COMPARISON")
        print("=" * 80)
        
        # Sort by test accuracy
        df_sorted = df.sort_values('test_accuracy', ascending=False)
        
        print(f"\n📊 ALL MODELS RANKED BY ACCURACY:")
        print("-" * 80)
        print(f"{'Rank':<4} {'Model Name':<20} {'Type':<15} {'Accuracy':<8} {'CV Mean':<8} {'Time (s)':<8}")
        print("-" * 80)
        
        for i, (_, row) in enumerate(df_sorted.iterrows(), 1):
            print(f"{i:<4} {row['model_name']:<20} {row['model_type']:<15} "
                  f"{row['test_accuracy']:<8.4f} {row['cv_mean']:<8.4f} {row['training_time']:<8.2f}")
        
        # Best models by type
        print(f"\n🥇 BEST MODELS BY TYPE:")
        print("-" * 40)
        
        for model_type in df['model_type'].unique():
            type_df = df[df['model_type'] == model_type]
            best_model = type_df.loc[type_df['test_accuracy'].idxmax()]
            print(f"{model_type:15s}: {best_model['model_name']:20s} "
                  f"({best_model['test_accuracy']:.4f})")
        
        # Overall best
        best_overall = df_sorted.iloc[0]
        print(f"\n🏆 BEST OVERALL MODEL:")
        print(f"   Model: {best_overall['model_name']}")
        print(f"   Type: {best_overall['model_type']}")
        print(f"   Accuracy: {best_overall['test_accuracy']:.4f}")
        print(f"   Training Time: {best_overall['training_time']:.2f}s")
        
        # Performance analysis
        print(f"\n📈 PERFORMANCE ANALYSIS:")
        print(f"   Mean Accuracy: {df['test_accuracy'].mean():.4f}")
        print(f"   Std Accuracy: {df['test_accuracy'].std():.4f}")
        print(f"   Min Accuracy: {df['test_accuracy'].min():.4f}")
        print(f"   Max Accuracy: {df['test_accuracy'].max():.4f}")
        
        # Speed analysis
        print(f"\n⏱️  SPEED ANALYSIS:")
        print(f"   Mean Training Time: {df['training_time'].mean():.2f}s")
        print(f"   Fastest Model: {df.loc[df['training_time'].idxmin(), 'model_name']}")
        print(f"   Slowest Model: {df.loc[df['training_time'].idxmax(), 'model_name']}")
        
        # Model type comparison
        print(f"\n🔍 MODEL TYPE COMPARISON:")
        type_stats = df.groupby('model_type').agg({
            'test_accuracy': ['mean', 'std', 'max'],
            'training_time': ['mean', 'std']
        }).round(4)
        
        print(type_stats)
        
        return df_sorted

def main():
    """Main function."""
    print("🚀 Comprehensive Model Comparison")
    print("=" * 50)
    
    # Initialize comparator
    comparator = ModelComparator()
    
    # Compare all models
    results = comparator.compare_all_models(
        subject_ids=[1, 2, 3, 4, 5],
        experiment="imagery_vs_action__feets"
    )
    
    # Analyze results
    if results:
        df_sorted = comparator.analyze_results(results)
        
        print(f"\n✅ Model comparison completed!")
        print(f"🏆 Best model: {df_sorted.iloc[0]['model_name']}")
        print(f"📈 Best accuracy: {df_sorted.iloc[0]['test_accuracy']:.4f}")
        
        return df_sorted
    else:
        print("❌ No results obtained!")
        return None

if __name__ == "__main__":
    results_df = main()

