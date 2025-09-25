#!/usr/bin/env python3
"""
Sklearn pipeline wrapper for vortexm
Implements estimator with feature extraction, DR, classifier; CV; save/load.
"""

from __future__ import annotations

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, ShuffleSplit
from sklearn.metrics import accuracy_score
from typing import Any, Dict, Optional

from vortexm.features import BandpowerExtractor, AdvancedFeatureExtractor
from vortexm.reducers import CustomPCA, CustomCSP
from vortexm.classifiers import get_classifier


class BCIPipeline:
	def __init__(self,
				 feature_extractor: str = 'bandpower',
				 reducer: str = 'pca',
				 classifier: str = 'svm',
				 n_components: int = 4,
				 sfreq: float = 160.0,
				 use_advanced_features: bool = False):
		self.feature_extractor = feature_extractor
		self.reducer = reducer
		self.classifier = classifier
		self.n_components = n_components
		self.sfreq = sfreq
		self.use_advanced_features = use_advanced_features
		self._pipeline: Optional[Pipeline] = None
		self._fitted: bool = False

	def _build(self) -> Pipeline:
		steps = []
		if self.use_advanced_features:
			feat = AdvancedFeatureExtractor(sfreq=self.sfreq, use_wavelets=True, use_statistics=True)
		else:
			feat = BandpowerExtractor(sfreq=self.sfreq)
		steps.append(("feature_extractor", feat))
		steps.append(("scaler", StandardScaler()))
		if self.reducer == 'pca':
			reducer = CustomPCA(n_components=self.n_components)
		elif self.reducer == 'csp':
			# For simplicity, apply PCA on 2D features, CSP reserved for 3D inputs pipelines
			reducer = CustomPCA(n_components=self.n_components)
		else:
			raise ValueError(f"Unknown reducer: {self.reducer}")
		steps.append(("dimensionality_reducer", reducer))
		steps.append(("classifier", get_classifier(self.classifier)))
		return Pipeline(steps)

	def fit(self, X: np.ndarray, y: np.ndarray) -> 'BCIPipeline':
		self._pipeline = self._build()
		self._pipeline.fit(X, y)
		self._fitted = True
		return self

	def predict(self, X: np.ndarray) -> np.ndarray:
		if not self._fitted:
			raise ValueError("Pipeline must be fitted before prediction")
		return self._pipeline.predict(X)

	def predict_proba(self, X: np.ndarray) -> np.ndarray:
		if not self._fitted:
			raise ValueError("Pipeline must be fitted before prediction")
		return self._pipeline.predict_proba(X)

	def score(self, X: np.ndarray, y: np.ndarray) -> float:
		if not self._fitted:
			raise ValueError("Pipeline must be fitted before scoring")
		return float(self._pipeline.score(X, y))

	def cross_validate(self, X: np.ndarray, y: np.ndarray, cv: int = 5, n_jobs: int = None) -> np.ndarray:
		"""
		Perform cross-validation on a fresh (unfitted) clone of this configuration.
		Ignores any fitted state to avoid leakage.
		"""
		estimator = self._build()
		splitter = ShuffleSplit(n_splits=cv, test_size=0.2, random_state=42)
		return cross_val_score(estimator, X, y, cv=splitter, scoring='accuracy', n_jobs=n_jobs)

	def save(self, path: str) -> None:
		if not self._fitted:
			raise ValueError("Pipeline must be fitted before saving")
		import joblib
		joblib.dump(self._pipeline, path)

	def load(self, path: str) -> None:
		import joblib
		self._pipeline = joblib.load(path)
		self._fitted = True



