#!/usr/bin/env python3
"""
Comprehensive Pipeline Testing Script
Tests all available pipeline combinations to find the best performing one.
"""

import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from datetime import datetime

from data_processor import DataProcessor
from pipeline import BCI_Pipeline
from feature_extractor import BandpowerExtractor, AdvancedFeatureExtractor
from dimensionality_reducer import CustomCSP, CustomPCA, FastCSP
from classifier import get_classifier

class PipelineTester:
    """Comprehensive pipeline testing and comparison."""
    
    def __init__(self, data_path: str = "/home/agi/Total-perspective-vortex/data"):
        """Initialize the pipeline tester."""
        self.data_processor = DataProcessor(data_path)
        self.results = []
        self.best_pipeline = None
        self.best_score = 0
        
    def get_all_pipeline_combinations(self):
        """Get all possible pipeline combinations."""
        feature_extractors = ['bandpower', 'advanced']
        dimensionality_reducers = ['csp', 'fast_csp', 'pca']
        classifiers = ['random_forest', 'svm', 'lda', 'logistic_regression', 'mlp']
        
        combinations = []
        for feat in feature_extractors:
            for dim in dimensionality_reducers:
                for clf in classifiers:
                    combinations.append({
                        'name': f"{feat}_{dim}_{clf}",
                        'feature_extractor': feat,
                        'dimensionality_reducer': dim,
                        'classifier': clf
                    })
        
        return combinations
    
    def create_pipeline(self, config: dict, n_components: int = 4):
        """Create a pipeline from configuration."""
        return BCI_Pipeline(
            feature_extractor=config['feature_extractor'],
            dimensionality_reducer=config['dimensionality_reducer'],
            classifier=config['classifier'],
            n_components=n_components,
            sfreq=160.0
        )
    
    def test_pipeline_on_subject(self, pipeline_config: dict, subject_id: int, 
                                experiment: str, n_components: int = 4):
        """Test a single pipeline on a single subject."""
        try:
            # Load data
            data = self.data_processor.load_subject(subject_id, experiment)
            
            # Create pipeline
            pipeline = self.create_pipeline(pipeline_config, n_components)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                data['X'], data['y'], test_size=0.3, random_state=42, stratify=data['y']
            )
            
            # Train pipeline
            start_time = time.time()
            pipeline.fit(X_train, y_train)
            training_time = time.time() - start_time
            
            # Test accuracy
            test_accuracy = pipeline.score(X_test, y_test)
            
            # Cross-validation on training data
            cv_scores = pipeline.cross_validate(X_train, y_train, cv=5)
            mean_cv_score = np.mean(cv_scores)
            std_cv_score = np.std(cv_scores)
            
            # Predictions for detailed analysis
            y_pred = pipeline.predict(X_test)
            
            return {
                'pipeline_name': pipeline_config['name'],
                'subject_id': subject_id,
                'experiment': experiment,
                'test_accuracy': test_accuracy,
                'mean_cv_score': mean_cv_score,
                'std_cv_score': std_cv_score,
                'training_time': training_time,
                'n_train_samples': len(X_train),
                'n_test_samples': len(X_test),
                'n_classes': len(np.unique(y_test)),
                'predictions': y_pred,
                'true_labels': y_test
            }
            
        except Exception as e:
            print(f"Error testing {pipeline_config['name']} on subject {subject_id}: {e}")
            return None
    
    def test_all_pipelines(self, subject_ids: list = None, experiments: list = None, 
                          n_components: int = 4, max_subjects: int = 5):
        """Test all pipeline combinations."""
        if subject_ids is None:
            subject_ids = list(range(1, max_subjects + 1))
        if experiments is None:
            experiments = [
                "hands_vs_feet__action",
                "hands_vs_feet__imagery", 
                "imagery_vs_action__hands",
                "imagery_vs_action__feets"
            ]
        
        # Get all pipeline combinations
        pipeline_configs = self.get_all_pipeline_combinations()
        
        print(f"Testing {len(pipeline_configs)} pipeline combinations...")
        print(f"Subjects: {subject_ids}")
        print(f"Experiments: {experiments}")
        print("=" * 80)
        
        total_tests = len(pipeline_configs) * len(subject_ids) * len(experiments)
        current_test = 0
        
        for pipeline_config in pipeline_configs:
            print(f"\nTesting pipeline: {pipeline_config['name']}")
            print("-" * 50)
            
            pipeline_results = []
            
            for subject_id in subject_ids:
                for experiment in experiments:
                    current_test += 1
                    print(f"Progress: {current_test}/{total_tests} - Subject {subject_id}, {experiment}")
                    
                    result = self.test_pipeline_on_subject(
                        pipeline_config, subject_id, experiment, n_components
                    )
                    
                    if result is not None:
                        pipeline_results.append(result)
                        self.results.append(result)
            
            if pipeline_results:
                # Calculate average performance for this pipeline
                avg_accuracy = np.mean([r['test_accuracy'] for r in pipeline_results])
                avg_cv_score = np.mean([r['mean_cv_score'] for r in pipeline_results])
                avg_training_time = np.mean([r['training_time'] for r in pipeline_results])
                
                print(f"Pipeline {pipeline_config['name']} - Avg Accuracy: {avg_accuracy:.4f}, "
                      f"Avg CV Score: {avg_cv_score:.4f}, Avg Training Time: {avg_training_time:.2f}s")
                
                # Update best pipeline
                if avg_accuracy > self.best_score:
                    self.best_score = avg_accuracy
                    self.best_pipeline = pipeline_config['name']
    
    def analyze_results(self):
        """Analyze and summarize results."""
        if not self.results:
            print("No results to analyze!")
            return
        
        # Convert to DataFrame for easier analysis
        df = pd.DataFrame(self.results)
        
        print("\n" + "=" * 80)
        print("COMPREHENSIVE PIPELINE ANALYSIS")
        print("=" * 80)
        
        # Overall statistics
        print(f"\nTotal tests performed: {len(df)}")
        print(f"Unique pipelines tested: {df['pipeline_name'].nunique()}")
        print(f"Subjects tested: {df['subject_id'].nunique()}")
        print(f"Experiments tested: {df['experiment'].nunique()}")
        
        # Best performing pipelines
        pipeline_stats = df.groupby('pipeline_name').agg({
            'test_accuracy': ['mean', 'std', 'min', 'max'],
            'mean_cv_score': ['mean', 'std'],
            'training_time': ['mean', 'std']
        }).round(4)
        
        pipeline_stats.columns = ['_'.join(col).strip() for col in pipeline_stats.columns]
        pipeline_stats = pipeline_stats.sort_values('test_accuracy_mean', ascending=False)
        
        print("\nTOP 10 PIPELINES BY AVERAGE ACCURACY:")
        print("-" * 60)
        print(pipeline_stats.head(10))
        
        # Best pipeline overall
        print(f"\n🏆 BEST OVERALL PIPELINE: {self.best_pipeline}")
        print(f"   Average Accuracy: {self.best_score:.4f}")
        
        # Performance by experiment
        print("\nPERFORMANCE BY EXPERIMENT:")
        print("-" * 40)
        exp_stats = df.groupby('experiment')['test_accuracy'].agg(['mean', 'std', 'count'])
        print(exp_stats)
        
        # Performance by subject
        print("\nPERFORMANCE BY SUBJECT:")
        print("-" * 30)
        subj_stats = df.groupby('subject_id')['test_accuracy'].agg(['mean', 'std', 'count'])
        print(subj_stats)
        
        return pipeline_stats
    
    def create_visualizations(self, save_path: str = "pipeline_analysis"):
        """Create comprehensive visualizations."""
        if not self.results:
            print("No results to visualize!")
            return
        
        df = pd.DataFrame(self.results)
        
        # Create output directory
        Path(save_path).mkdir(exist_ok=True)
        
        # 1. Pipeline performance comparison
        plt.figure(figsize=(15, 8))
        pipeline_means = df.groupby('pipeline_name')['test_accuracy'].mean().sort_values(ascending=False)
        
        plt.subplot(2, 2, 1)
        pipeline_means.plot(kind='bar', color='skyblue', alpha=0.7)
        plt.title('Pipeline Performance Comparison')
        plt.xlabel('Pipeline')
        plt.ylabel('Average Accuracy')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # 2. Accuracy distribution
        plt.subplot(2, 2, 2)
        plt.hist(df['test_accuracy'], bins=20, alpha=0.7, color='lightcoral', edgecolor='black')
        plt.title('Accuracy Distribution')
        plt.xlabel('Accuracy')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # 3. Performance by experiment
        plt.subplot(2, 2, 3)
        exp_means = df.groupby('experiment')['test_accuracy'].mean()
        exp_means.plot(kind='bar', color='lightgreen', alpha=0.7)
        plt.title('Performance by Experiment')
        plt.xlabel('Experiment')
        plt.ylabel('Average Accuracy')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # 4. Training time vs Accuracy
        plt.subplot(2, 2, 4)
        plt.scatter(df['training_time'], df['test_accuracy'], alpha=0.6, color='purple')
        plt.title('Training Time vs Accuracy')
        plt.xlabel('Training Time (seconds)')
        plt.ylabel('Test Accuracy')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_path}/pipeline_analysis.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        # 5. Detailed pipeline comparison heatmap
        plt.figure(figsize=(12, 8))
        pipeline_exp_matrix = df.pivot_table(
            values='test_accuracy', 
            index='pipeline_name', 
            columns='experiment', 
            aggfunc='mean'
        )
        
        sns.heatmap(pipeline_exp_matrix, annot=True, fmt='.3f', cmap='YlOrRd', 
                   cbar_kws={'label': 'Accuracy'})
        plt.title('Pipeline Performance Heatmap by Experiment')
        plt.xlabel('Experiment')
        plt.ylabel('Pipeline')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f"{save_path}/pipeline_heatmap.png", dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"Visualizations saved to {save_path}/")
    
    def save_results(self, filename: str = None):
        """Save results to JSON file."""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"pipeline_test_results_{timestamp}.json"
        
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
                'best_pipeline': self.best_pipeline,
                'best_score': self.best_score,
                'total_tests': len(self.results),
                'results': results_serializable
            }, f, indent=2)
        
        print(f"Results saved to {filename}")

def main():
    """Main function to run comprehensive pipeline testing."""
    print("🚀 Starting Comprehensive Pipeline Testing")
    print("=" * 80)
    
    # Initialize tester
    tester = PipelineTester()
    
    # Test parameters
    subject_ids = [1, 2, 3, 4, 5]  # Test on first 5 subjects
    experiments = ["imagery_vs_action__feets"]  # Focus on one experiment for speed
    n_components = 4
    
    print(f"Testing on subjects: {subject_ids}")
    print(f"Testing on experiments: {experiments}")
    print(f"Number of components: {n_components}")
    
    # Run tests
    start_time = time.time()
    tester.test_all_pipelines(subject_ids, experiments, n_components)
    total_time = time.time() - start_time
    
    print(f"\n⏱️  Total testing time: {total_time:.2f} seconds")
    
    # Analyze results
    pipeline_stats = tester.analyze_results()
    
    # Create visualizations
    tester.create_visualizations()
    
    # Save results
    tester.save_results()
    
    print("\n✅ Pipeline testing completed!")
    print(f"🏆 Best pipeline: {tester.best_pipeline}")
    print(f"📊 Best score: {tester.best_score:.4f}")

if __name__ == "__main__":
    main()



