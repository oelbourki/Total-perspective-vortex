from __future__ import annotations

import numpy as np
from typing import Dict, Any, List, Optional

from sklearn.model_selection import GridSearchCV, ShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupKFold

from .features import BandpowerExtractor
from .reducers import CustomPCA


def create_sklearn_pipeline(n_components: int = 4, classifier: str = 'svm') -> Pipeline:
    steps = [
        ('feature_extractor', BandpowerExtractor()),
        ('scaler', StandardScaler()),
        ('dimensionality_reducer', CustomPCA(n_components=n_components)),
    ]
    if classifier == 'svm':
        clf = SVC(probability=True)
    elif classifier == 'random_forest':
        clf = RandomForestClassifier(n_estimators=100, random_state=42)
    elif classifier == 'lda':
        clf = LinearDiscriminantAnalysis()
    else:
        raise ValueError(f"Unknown classifier: {classifier}")
    steps.append(('classifier', clf))
    return Pipeline(steps)


def get_default_param_grids() -> Dict[str, Dict[str, List[Any]]]:
    return {
        'svm': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__C': [0.1, 1.0, 10.0, 100.0],
            'classifier__kernel': ['linear', 'rbf'],
            'classifier__gamma': ['scale', 'auto']
        },
        'random_forest': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10],
            'classifier__n_estimators': [100, 200, 300],
            'classifier__max_depth': [None, 10, 20, 30]
        },
        'lda': {
            'dimensionality_reducer__n_components': [2, 4, 6, 8, 10]
        }
    }


def tune(X: np.ndarray, y: np.ndarray, classifier: str = 'svm', cv_folds: int = 5) -> Dict[str, Any]:
    pipeline = create_sklearn_pipeline(classifier=classifier)
    param_grid = get_default_param_grids()[classifier]
    # Use GroupKFold with each epoch as its own group, as in pipeline.py
    groups = np.arange(len(X))
    splitter = GroupKFold(n_splits=cv_folds)
    search = GridSearchCV(pipeline, param_grid, cv=splitter.split(X, y, groups=groups), scoring='accuracy', n_jobs=-1, verbose=1)
    search.fit(X, y, groups=groups)
    return {
        'best_params': search.best_params_,
        'best_score': float(search.best_score_),
        'best_estimator': search.best_estimator_,
    }


