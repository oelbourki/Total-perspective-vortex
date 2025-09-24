#!/usr/bin/env python3
"""
Classifiers for vortexm
Utility to get sklearn classifiers; optional Torch placeholder.
"""

from __future__ import annotations

from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator


def get_classifier(name: str) -> BaseEstimator:
	name = name.lower()
	if name in ("svm", "svc"):
		return SVC(probability=True, kernel='rbf', C=1.0, gamma='scale')
	if name in ("lda",):
		return LinearDiscriminantAnalysis()
	if name in ("logistic", "logistic_regression", "lr"):
		return LogisticRegression(max_iter=200)
	if name in ("rf", "random_forest"):
		return RandomForestClassifier(n_estimators=200, n_jobs=-1)
	raise ValueError(f"Unknown classifier: {name}")



