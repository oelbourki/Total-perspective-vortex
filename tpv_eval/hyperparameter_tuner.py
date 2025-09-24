#!/usr/bin/env python3
"""
Hyperparameter Tuning for EEG BCI System
Implements bonus requirement for hyperparameter optimization.
"""

import numpy as np
from typing import Dict, Any, List, Optional
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, ShuffleSplit
# Note: imports kept minimal; remove unused metrics to satisfy linters
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from pipeline import BCI_Pipeline, create_pipeline


class HyperparameterTuner:
    """
    Hyperparameter tuning for BCI pipelines.
    Implements bonus requirement for hyperparameter optimization.
    """

    def __init__(self, cv: int = 5, scoring: str = 'accuracy', n_jobs: int = -1):
        self.cv = cv
        self.scoring = scoring
        self.n_jobs = n_jobs
        self.results_: Dict[str, Dict[str, Any]] = {}

    def tune_pipeline(
        self,
        X: np.ndarray,
        y: np.ndarray,
        pipeline_config: Dict[str, Any],
        param_grid: Dict[str, List],
        search_type: str = 'grid',
        n_iter: int = 50,
    ) -> Dict[str, Any]:
        """
        Tune hyperparameters for a single pipeline.
        """
        print(f"Tuning pipeline: {pipeline_config}")
        print(f"Parameter grid: {param_grid}")

        pipeline = create_pipeline(pipeline_config)
        cv_splitter = ShuffleSplit(n_splits=self.cv, test_size=0.2, random_state=42)

        if search_type == 'grid':
            search = GridSearchCV(
                pipeline,
                param_grid,
                cv=cv_splitter,
                scoring=self.scoring,
                n_jobs=self.n_jobs,
                verbose=1,
            )
        elif search_type == 'random':
            search = RandomizedSearchCV(
                pipeline,
                param_grid,
                n_iter=n_iter,
                cv=cv_splitter,
                scoring=self.scoring,
                n_jobs=self.n_jobs,
                verbose=1,
                random_state=42,
            )
        else:
            raise ValueError(f"Unknown search type: {search_type}")

        print("Starting hyperparameter search...")
        search.fit(X, y)

        results = {
            'best_params': search.best_params_,
            'best_score': search.best_score_,
            'best_estimator': search.best_estimator_,
            'cv_results': search.cv_results_,
            'search_type': search_type,
        }

        print(f"Best parameters: {search.best_params_}")
        print(f"Best score: {search.best_score_:.4f}")
        return results

    def tune_pipelines(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grids: Dict[str, Dict[str, List]],
        pipeline_configs: Optional[Dict[str, Dict[str, Any]]] = None,
        search_type: str = 'grid',
        n_iter: int = 50,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Tune hyperparameters for multiple pipelines.
        """
        if pipeline_configs is None:
            pipeline_configs = get_default_pipeline_configs()

        results: Dict[str, Dict[str, Any]] = {}
        for name, config in pipeline_configs.items():
            if name not in param_grids:
                print(f"Warning: No parameter grid found for {name}")
                continue
            print(f"\n{'='*60}\nTUNING PIPELINE: {name}\n{'='*60}")
            try:
                result = self.tune_pipeline(
                    X, y, config, param_grids[name], search_type, n_iter
                )
                results[name] = result
            except Exception as e:
                print(f"Error tuning {name}: {e}")
                results[name] = {'error': str(e)}

        self.results_ = results
        return results

    def get_best_pipeline(self, pipeline_name: Optional[str] = None) -> Optional[BCI_Pipeline]:
        if not self.results_:
            print("No tuning results available")
            return None
        if pipeline_name:
            res = self.results_.get(pipeline_name)
            return res.get('best_estimator') if res else None
        best = None
        best_score = -1.0
        for name, res in self.results_.items():
            if 'best_score' in res and res['best_score'] > best_score:
                best_score = res['best_score']
                best = res.get('best_estimator')
        return best

    def compare_pipelines(self) -> None:
        if not self.results_:
            print("No tuning results available")
            return
        print("\n" + "="*80)
        print("HYPERPARAMETER TUNING RESULTS COMPARISON")
        print("="*80)
        sorted_items = sorted(
            [(n, r) for n, r in self.results_.items() if 'best_score' in r],
            key=lambda x: x[1]['best_score'],
            reverse=True,
        )
        print(f"{'Pipeline':<20} {'Best Score':<12} {'Search Type':<12} {'Status':<10}")
        print("-" * 80)
        for name, res in sorted_items:
            status = 'Success' if 'best_estimator' in res else 'Failed'
            print(f"{name:<20} {res['best_score']:<12.4f} {res.get('search_type','?'):<12} {status:<10}")


def get_default_param_grids() -> Dict[str, Dict[str, List]]:
    return {
        'csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4],
        },
        'fast_csp_rf': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [50, 100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30],
            'classifier__min_samples_split': [2, 5, 10],
            'classifier__min_samples_leaf': [1, 2, 4],
        },
        'csp_svm': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__C': [0.1, 1.0, 10.0, 100.0],
            'classifier__kernel': ['linear', 'rbf', 'poly'],
            'classifier__gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
        },
        'pca_lda': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10, 15, 20],
            'classifier__solver': ['lsqr', 'eigen'],
            'classifier__shrinkage': ['auto', None, 0.1, 0.5, 0.9],
        },
        'ensemble': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8],
            'classifier__classifiers': [
                [
                    RandomForestClassifier(n_estimators=100),
                    SVC(probability=True),
                    LinearDiscriminantAnalysis(),
                ],
                [
                    RandomForestClassifier(n_estimators=200),
                    SVC(probability=True, C=10.0),
                    LinearDiscriminantAnalysis(solver='lsqr'),
                ],
            ],
        },
    }


def get_default_pipeline_configs() -> Dict[str, Dict[str, Any]]:
    return {
        'csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0,
        },
        'fast_csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0,
        },
        'csp_svm': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'svm',
            'n_components': 4,
            'sfreq': 160.0,
        },
        'pca_lda': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'pca',
            'classifier': 'lda',
            'n_components': 4,
            'sfreq': 160.0,
        },
        'ensemble': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'ensemble',
            'n_components': 4,
            'sfreq': 160.0,
        },
    }


