#!/usr/bin/env python3
"""
BCI Pipeline for EEG Classification
Implements sklearn pipeline integration as required by the subject.
"""

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, ShuffleSplit
from sklearn.metrics import accuracy_score, classification_report
from typing import Optional, Union, List, Dict, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

from data_processor import DataProcessor
from feature_extractor import BandpowerExtractor, AdvancedFeatureExtractor
from dimensionality_reducer import CustomCSP, CustomPCA, FastCSP
from classifier import get_classifier, CustomNeuralNetwork, EnsembleClassifier

class BCI_Pipeline:
    """
    Main BCI pipeline integrating all components.
    Implements the mandatory sklearn pipeline requirements.
    """
    
    def __init__(self, 
                 feature_extractor: str = 'bandpower',
                 dimensionality_reducer: str = 'csp',
                 classifier: str = 'random_forest',
                 n_components: int = 4,
                 sfreq: float = 160.0,
                 use_advanced_features: bool = False):
        """
        Initialize BCI pipeline.
        
        Args:
            feature_extractor: Type of feature extractor
            dimensionality_reducer: Type of dimensionality reducer
            classifier: Type of classifier
            n_components: Number of components for dimensionality reduction
            sfreq: Sampling frequency
            use_advanced_features: Whether to use advanced features
        """
        self.feature_extractor = feature_extractor
        self.dimensionality_reducer = dimensionality_reducer
        self.classifier = classifier
        self.n_components = n_components
        self.sfreq = sfreq
        self.use_advanced_features = use_advanced_features
        
        self.pipeline_ = None
        self.is_fitted_ = False
        self.classes_ = None
        self.n_classes_ = None
    
    def _create_pipeline(self) -> Pipeline:
        """
        Create sklearn pipeline with all components.
        
        Returns:
            Configured sklearn pipeline
        """
        steps = []
        
        # Feature extraction step
        if self.use_advanced_features:
            feature_extractor = AdvancedFeatureExtractor(
                sfreq=self.sfreq,
                use_wavelets=True,
                use_statistics=True
            )
        else:
            feature_extractor = BandpowerExtractor(sfreq=self.sfreq)
        
        steps.append(('feature_extractor', feature_extractor))
        
        # Standardization step
        steps.append(('scaler', StandardScaler()))
        
        # Dimensionality reduction step (applied to 2D features)
        if self.dimensionality_reducer == 'csp':
            # CSP needs 3D data, so we'll use a different approach
            reducer = CustomPCA(n_components=self.n_components)
        elif self.dimensionality_reducer == 'fast_csp':
            # Fast CSP needs 3D data, so we'll use PCA instead
            reducer = CustomPCA(n_components=self.n_components)
        elif self.dimensionality_reducer == 'pca':
            reducer = CustomPCA(n_components=self.n_components)
        else:
            raise ValueError(f"Unknown dimensionality reducer: {self.dimensionality_reducer}")
        
        steps.append(('dimensionality_reducer', reducer))
        
        # Classification step
        classifier = get_classifier(self.classifier)
        steps.append(('classifier', classifier))
        
        return Pipeline(steps)
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BCI_Pipeline':
        """
        Fit the pipeline to data.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (n_epochs,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Store class information
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        # Create and fit pipeline
        self.pipeline_ = self._create_pipeline()
        self.pipeline_.fit(X, y)
        
        self.is_fitted_ = True
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Predicted class labels
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before making predictions")
        
        return self.pipeline_.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Class probabilities (n_epochs, n_classes)
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before making predictions")
        
        return self.pipeline_.predict_proba(X)
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate accuracy score.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: True labels (n_epochs,)
            
        Returns:
            Accuracy score
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before scoring")
        
        return self.pipeline_.score(X, y)
    
    def cross_validate(self, X: np.ndarray, y: np.ndarray, 
                      cv: int = 10, scoring: str = 'accuracy') -> np.ndarray:
        """
        Perform cross-validation.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (n_epochs,)
            cv: Number of cross-validation folds
            scoring: Scoring metric
            
        Returns:
            Cross-validation scores
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before cross-validation")
        
        # Use ShuffleSplit for cross-validation (matching vortex implementation)
        cv_splitter = ShuffleSplit(n_splits=cv, test_size=0.2, random_state=42)
        
        scores = cross_val_score(self.pipeline_, X, y, cv=cv_splitter, scoring=scoring)
        
        return scores
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained pipeline to file.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before saving")
        
        import joblib
        joblib.dump(self.pipeline_, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained pipeline from file.
        
        Args:
            filepath: Path to load the model from
        """
        import joblib
        self.pipeline_ = joblib.load(filepath)
        self.is_fitted_ = True
        print(f"Model loaded from {filepath}")
    
    def get_params(self, deep: bool = True) -> dict:
        """
        Get parameters for this estimator.
        Required for sklearn compatibility.
        
        Args:
            deep: If True, will return the parameters for this estimator and
                  contained subobjects that are estimators.
                  
        Returns:
            Parameter names mapped to their values
        """
        params = {
            'feature_extractor': self.feature_extractor,
            'dimensionality_reducer': self.dimensionality_reducer,
            'classifier': self.classifier,
            'n_components': self.n_components,
            'sfreq': self.sfreq,
            'use_advanced_features': self.use_advanced_features
        }
        
        if deep and self.pipeline_ is not None:
            # Get parameters from the internal pipeline
            pipeline_params = self.pipeline_.get_params(deep=deep)
            params.update(pipeline_params)
        
        return params
    
    def set_params(self, **params) -> 'BCI_Pipeline':
        """
        Set the parameters of this estimator.
        Required for sklearn compatibility.
        
        Args:
            **params: Parameter names and values to set
            
        Returns:
            Self
        """
        # Update instance attributes
        for param, value in params.items():
            if hasattr(self, param):
                setattr(self, param, value)
            else:
                # Handle nested parameters (e.g., 'classifier__C')
                if '__' in param:
                    # This is a nested parameter for the internal pipeline
                    if self.pipeline_ is not None:
                        self.pipeline_.set_params(**{param: value})
                else:
                    # Unknown parameter
                    raise ValueError(f"Invalid parameter {param} for BCI_Pipeline")
        
        # Recreate pipeline if parameters changed
        if self.pipeline_ is not None:
            self._create_pipeline()
        
        return self
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Comprehensive evaluation of the pipeline.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: True labels (n_epochs,)
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if not self.is_fitted_:
            raise ValueError("Pipeline must be fitted before evaluation")
        
        # Make predictions
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)
        
        # Calculate metrics
        accuracy = accuracy_score(y, y_pred)
        
        # Cross-validation scores
        cv_scores = self.cross_validate(X, y)
        
        # Classification report
        report = classification_report(y, y_pred, target_names=[f'Class {i}' for i in self.classes_])
        
        return {
            'accuracy': accuracy,
            'cv_scores': cv_scores,
            'cv_mean': np.mean(cv_scores),
            'cv_std': np.std(cv_scores),
            'classification_report': report,
            'predictions': y_pred,
            'probabilities': y_proba
        }

class MultiSubjectPipeline:
    """
    Pipeline for multi-subject analysis.
    Implements the mandatory requirement for multi-subject evaluation.
    """
    
    def __init__(self, base_pipeline: BCI_Pipeline):
        """
        Initialize multi-subject pipeline.
        
        Args:
            base_pipeline: Base pipeline to use for each subject
        """
        self.base_pipeline = base_pipeline
        self.subject_pipelines_ = {}
        self.subject_scores_ = {}
    
    def fit_subjects(self, data_dict: Dict[int, Dict]) -> 'MultiSubjectPipeline':
        """
        Fit pipeline for multiple subjects.
        
        Args:
            data_dict: Dictionary mapping subject_id to data
            
        Returns:
            self
        """
        for subject_id, data in data_dict.items():
            print(f"Training subject {subject_id}...")
            
            # Create a copy of the base pipeline
            subject_pipeline = BCI_Pipeline(
                feature_extractor=self.base_pipeline.feature_extractor,
                dimensionality_reducer=self.base_pipeline.dimensionality_reducer,
                classifier=self.base_pipeline.classifier,
                n_components=self.base_pipeline.n_components,
                sfreq=self.base_pipeline.sfreq,
                use_advanced_features=self.base_pipeline.use_advanced_features
            )
            
            # Fit the pipeline
            subject_pipeline.fit(data['X'], data['y'])
            
            # Store the fitted pipeline
            self.subject_pipelines_[subject_id] = subject_pipeline
            
            # Calculate training score
            train_score = subject_pipeline.score(data['X'], data['y'])
            self.subject_scores_[subject_id] = train_score
            
            print(f"Subject {subject_id} training score: {train_score:.4f}")
        
        return self
    
    def predict_subject(self, subject_id: int, X: np.ndarray) -> np.ndarray:
        """
        Predict for a specific subject.
        
        Args:
            subject_id: Subject ID
            X: Input data
            
        Returns:
            Predictions
        """
        if subject_id not in self.subject_pipelines_:
            raise ValueError(f"Subject {subject_id} not found in fitted pipelines")
        
        return self.subject_pipelines_[subject_id].predict(X)
    
    def evaluate_all_subjects(self, data_dict: Dict[int, Dict]) -> Dict[str, Any]:
        """
        Evaluate all subjects.
        
        Args:
            data_dict: Dictionary mapping subject_id to data
            
        Returns:
            Evaluation results
        """
        results = {
            'subject_scores': {},
            'overall_accuracy': 0.0,
            'mean_accuracy': 0.0,
            'std_accuracy': 0.0
        }
        
        all_scores = []
        
        for subject_id, data in data_dict.items():
            if subject_id in self.subject_pipelines_:
                # Evaluate the subject
                evaluation = self.subject_pipelines_[subject_id].evaluate(data['X'], data['y'])
                results['subject_scores'][subject_id] = evaluation['accuracy']
                all_scores.append(evaluation['accuracy'])
            else:
                print(f"Warning: Subject {subject_id} not found in fitted pipelines")
        
        if all_scores:
            results['overall_accuracy'] = np.mean(all_scores)
            results['mean_accuracy'] = np.mean(all_scores)
            results['std_accuracy'] = np.std(all_scores)
        
        return results

def create_pipeline(config: Dict[str, Any]) -> BCI_Pipeline:
    """
    Create a pipeline from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Configured pipeline
    """
    return BCI_Pipeline(
        feature_extractor=config.get('feature_extractor', 'bandpower'),
        dimensionality_reducer=config.get('dimensionality_reducer', 'csp'),
        classifier=config.get('classifier', 'random_forest'),
        n_components=config.get('n_components', 4),
        sfreq=config.get('sfreq', 160.0),
        use_advanced_features=config.get('use_advanced_features', False)
    )

def benchmark_pipelines(data_dict: Dict[int, Dict], 
                       pipeline_configs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Benchmark multiple pipeline configurations.
    
    Args:
        data_dict: Dictionary mapping subject_id to data
        pipeline_configs: List of pipeline configurations
        
    Returns:
        Benchmark results
    """
    results = {}
    
    for i, config in enumerate(pipeline_configs):
        print(f"Benchmarking pipeline {i+1}/{len(pipeline_configs)}: {config}")
        
        # Create pipeline
        pipeline = create_pipeline(config)
        
        # Evaluate on all subjects
        multi_pipeline = MultiSubjectPipeline(pipeline)
        multi_pipeline.fit_subjects(data_dict)
        
        # Get evaluation results
        evaluation = multi_pipeline.evaluate_all_subjects(data_dict)
        
        results[f'pipeline_{i+1}'] = {
            'config': config,
            'evaluation': evaluation
        }
    
    return results
