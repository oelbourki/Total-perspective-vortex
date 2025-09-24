#!/usr/bin/env python3
"""
Hyperparameter Tuning for EEG BCI System
Implements bonus requirement for hyperparameter optimization.
"""

import numpy as np
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ShuffleSplit
from sklearn.metrics import accuracy_score, make_scorer
from typing import Dict, Any, List, Optional, Union
import warnings
warnings.filterwarnings('ignore')

from pipeline import BCI_Pipeline, create_pipeline

class HyperparameterTuner:
    """
    Hyperparameter tuning for BCI pipelines.
    Implements bonus requirement for hyperparameter optimization.
    """
    
    def __init__(self, cv: int = 5, scoring: str = 'accuracy', n_jobs: int = -1):
        """
        Initialize hyperparameter tuner.
        
        Args:
            cv: Number of cross-validation folds
            scoring: Scoring metric
            n_jobs: Number of parallel jobs
        """
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.results_ = {}
    
    def tune_pipeline(self, X: np.ndarray, y: np.ndarray, 
                     pipeline_config: Dict[str, Any],
                     param_grid: Dict[str, List],
                     search_type: str = 'grid',
                     n_iter: int = 50) -> Dict[str, Any]:
        """
        Tune hyperparameters for a single pipeline.
        
        Args:
            X: Input data
            y: Labels
            pipeline_config: Pipeline configuration
            param_grid: Parameter grid for tuning
            search_type: Type of search ('grid' or 'random')
            n_iter: Number of iterations for random search
            
        Returns:
            Tuning results
        """
        print(f"Tuning pipeline: {pipeline_config}")
        print(f"Parameter grid: {param_grid}")
        
        # Create base pipeline
        pipeline = create_pipeline(pipeline_config)
        
        # Create cross-validation splitter
        cv_splitter = ShuffleSplit(n_splits=self.cv, test_size=0.2, random_state=42)
        
        # Choose search method
        if search_type == 'grid':
            search = GridSearchCV(
                pipeline, param_grid, cv=cv_splitter, 
                scoring=self.scoring, n_jobs=self.n_jobs, verbose=1
            )
        elif search_type == 'random':
            search = RandomizedSearchCV(
                pipeline, param_grid, n_iter=n_iter, cv=cv_splitter,
                scoring=self.scoring, n_jobs=self.n_jobs, verbose=1, random_state=42
            )
        else:
            raise ValueError(f"Unknown search type: {search_type}")
        
        # Perform search
        print("Starting hyperparameter search...")
        search.fit(X, y)
        
        # Store results
        results = {
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_estimator': search.best_estimator_,
            'cv_results': search.cv_results_,
            'search_type': search_type
        }
        
        print(f"Best parameters: {search.best_params_}")
        print(f"Best score: {search.best_score_:.4f}")
        
        return results
    
    def tune_pipelines(self, X: np.ndarray, y: np.ndarray, 
                      pipeline_configs: Dict[str, Dict[str, Any]],
                      param_grids: Dict[str, Dict[str, List]],
                      search_type: str = 'grid',
                      n_iter: int = 50) -> Dict[str, Dict[str, Any]]:
        """
        Tune hyperparameters for multiple pipelines.
        
        Args:
            X: Input data
            y: Labels
            pipeline_configs: Dictionary of pipeline configurations
            param_grids: Dictionary of parameter grids
            search_type: Type of search ('grid' or 'random')
            n_iter: Number of iterations for random search
            
        Returns:
            Dictionary of tuning results for each pipeline
        """
        results = {}
        
        for pipeline_name, pipeline_config in pipeline_configs.items():
            print(f"\n{'='*60}")
            print(f"TUNING PIPELINE: {pipeline_name}")
            print(f"{'='*60}")
            
            if pipeline_name not in param_grids:
                print(f"Warning: No parameter grid found for {pipeline_name}")
                continue
            
            param_grid = param_grids[pipeline_name]
            
            try:
                result = self.tune_pipeline(
                    X, y, pipeline_config, param_grid, search_type, n_iter
                )
                results[pipeline_name] = result
                
            except Exception as e:
                print(f"Error tuning {pipeline_name}: {e}")
                results[pipeline_name] = {'error': str(e)}
        
        self.results_ = results
        return results
    
    def get_best_pipeline(self, pipeline_name: Optional[str] = None) -> Optional[BCI_Pipeline]:
        """
        Get the best pipeline from tuning results.
        
        Args:
            pipeline_name: Specific pipeline name, or None for overall best
            
        Returns:
            Best pipeline or None
        """
        if not self.results_:
            print("No tuning results available")
            return None
        
        if pipeline_name:
            if pipeline_name in self.results_ and 'best_estimator' in self.results_[pipeline_name]:
                return self.results_[pipeline_name]['best_estimator']
            else:
                print(f"Pipeline {pipeline_name} not found or has no best estimator")
                return None
        
        # Find overall best pipeline
        best_score = -1
        best_pipeline = None
        best_name = None
        
        for name, result in self.results_.items():
            if 'best_score' in result and result['best_score'] > best_score:
                best_score = result['best_score']
                best_pipeline = result.get('best_estimator')
                best_name = name
        
        if best_pipeline:
            print(f"Best pipeline: {best_name} with score {best_score:.4f}")
        
        return best_pipeline
    
    def compare_pipelines(self) -> None:
        """
        Compare tuned pipelines and print results.
        """
        if not self.results_:
            print("No tuning results available")
            return
        
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING RESULTS COMPARISON")
        print("="*80)
        
        # Sort pipelines by best score
        sorted_results = sorted(
            [(name, result) for name, result in self.results_.items() 
             if 'best_score' in result],
            key=lambda x: x[1]['best_score'],
            reverse=True
        )
        
        print(f"{'Pipeline':<20} {'Best Score':<12} {'Search Type':<12} {'Status':<10}")
        print("-" * 80)
        
        for name, result in sorted_results:
            score = result['best_score']
            search_type = result.get('search_type', 'unknown')
            status = 'Success' if 'best_estimator' in result else 'Failed'
            print(f"{name:<20} {score:<12.4f} {search_type:<12} {status:<10}")
        
        print("\nBest Parameters:")
        print("-" * 40)
        
        for name, result in sorted_results:
            if 'best_params' in result:
                print(f"\n{name}:")
                for param, value in result['best_params'].items():
                    print(f"  {param}: {value}")
    
    def save_results(self, filepath: str) -> None:
        """
        Save tuning results to file.
        
        Args:
            filepath: Path to save results
        """
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.results_, f)
        
        print(f"Results saved to {filepath}")
    
    def load_results(self, filepath: str) -> None:
        """
        Load tuning results from file.
        
        Args:
            filepath: Path to load results from
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            self.results_ = pickle.load(f)
        
        print(f"Results loaded from {filepath}")

def get_default_param_grids() -> Dict[str, Dict[str, List]]:
    """
    Get default parameter grids for common pipelines.
    
    Returns:
        Dictionary of parameter grids
    """
    return {
        'csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        },
        'fast_csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4]
        },
        'csp_svm': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__C': [0.1, 1.0, 10.0, 100.0],
            'classifier__kernel': ['linear', 'rbf', 'poly'],
            'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
        },
        'pca_lda': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 15, 20],
            'classifier__solver': ['lsqr', 'eigen'],
            'classifier__shrinkage': ['auto', None, 0.1, 0.5, 0.9]
        },
        'ensemble': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8],
            'classifier__classifiers': [
                [('rf', RandomForestClassifier(n_estimators=100)),
                 ('svm', SVC(probability=True)),
                 ('lda', LinearDiscriminantAnalysis())],
                [('rf', RandomForestClassifier(n_estimators=200)),
                 ('svm', SVC(probability=True, C=10.0)),
                 ('lda', LinearDiscriminantAnalysis(solver='lsqr'))]
            ]
        }
    }

def get_default_pipeline_configs() -> Dict[str, Dict[str, Any]]:
    """
    Get default pipeline configurations.
    
    Returns:
        Dictionary of pipeline configurations
    """
    return {
        'csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        },
        'fast_csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        },
        'csp_svm': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'svm',
            'n_components': 4,
            'sfreq': 160.0
        },
        'pca_lda': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'pca',
            'classifier': 'lda',
            'n_components': 4,
            'sfreq': 160.0
        },
        'ensemble': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'ensemble',
            'n_components': 4,
            'sfreq': 160.0
        }
    }
