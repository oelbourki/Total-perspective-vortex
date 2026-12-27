from __future__ import annotations

import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Optional, Tuple


class CustomPCA(BaseEstimator, TransformerMixin):
	def __init__(self, n_components: Optional[int] = None, whiten: bool = False):
		self.n_components = n_components
		self.whiten = whiten
		self.components_: Optional[np.ndarray] = None
		self.explained_variance_: Optional[np.ndarray] = None
		self.explained_variance_ratio_: Optional[np.ndarray] = None
		self.mean_: Optional[np.ndarray] = None
		self.n_features_in_: Optional[int] = None

	def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'CustomPCA':
		X = np.asarray(X)
		self.n_features_in_ = X.shape[1]
		self.mean_ = np.mean(X, axis=0)
		Xc = X - self.mean_
		cov = _covariance_matrix(Xc, samples_in_rows=True)
		vals, vecs = linalg.eigh(cov)
		order = np.argsort(vals)[::-1]
		vals = vals[order]
		vecs = vecs[:, order]
		k = self.n_components or min(X.shape[0], X.shape[1])
		k = min(k, min(X.shape[0], X.shape[1]))
		self.components_ = vecs[:, :k].T
		self.explained_variance_ = vals[:k]
		self.explained_variance_ratio_ = self.explained_variance_ / np.sum(vals)
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		X = np.asarray(X)
		Xc = X - self.mean_
		Z = np.dot(Xc, self.components_.T)
		if self.whiten:
			Z = Z / np.sqrt(self.explained_variance_ + 1e-12)
		return Z


class CustomCSP(BaseEstimator, TransformerMixin):
	def __init__(self, n_components: int = 4):
		self.n_components = n_components
		self.filters_: Optional[np.ndarray] = None
		self.mean_: Optional[np.ndarray] = None
		self.std_: Optional[np.ndarray] = None
		self.classes_: Optional[np.ndarray] = None

	def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomCSP':
		X = np.asarray(X)
		y = np.asarray(y)
		classes = np.unique(y)
		if len(classes) < 2:
			raise ValueError("CSP requires at least 2 classes")
		covs = self._class_covariances(X, y, classes)
		self.filters_ = self._csp_filters(covs)
		Z = self._apply_filters(X)
		self.mean_ = np.mean(Z, axis=0)
		self.std_ = np.std(Z, axis=0); self.std_[self.std_ == 0] = 1
		self.classes_ = classes
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		Z = self._apply_filters(np.asarray(X))
		return (Z - self.mean_) / self.std_

	def _class_covariances(self, X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> np.ndarray:
		covs = []
		for c in classes:
			class_data = X[y == c]
			epoch_covs = []
			for epoch in class_data:
				# Samples are time points (columns), features are channels (rows)
				epoch_covs.append(_covariance_matrix(epoch, samples_in_rows=False))
			covs.append(np.mean(epoch_covs, axis=0))
		return np.array(covs)

	def _csp_filters(self, covs: np.ndarray) -> np.ndarray:
		n_classes, n_channels, _ = covs.shape
		composite = np.sum(covs, axis=0)
		vals, vecs = linalg.eigh(composite)
		order = np.argsort(vals)[::-1]
		vals = vals[order]; vecs = vecs[:, order]
		W = np.dot(np.diag(1.0 / np.sqrt(vals + 1e-12)), vecs.T)
		transformed = [np.dot(W, np.dot(c, W.T)) for c in covs]
		filters = []
		for i in range(n_classes):
			for j in range(i + 1, n_classes):
				# Both matrices are symmetric, so eigh gives real, sorted eigenvalues
				vals_ij, vecs_ij = linalg.eigh(transformed[i], transformed[i] + transformed[j])
				# The most discriminative filters are at both ends of the spectrum
				order = np.argsort(np.abs(vals_ij - 0.5))[::-1]
				k = max(1, self.n_components // (n_classes * (n_classes - 1) // 2))
				Fij = np.dot(W.T, vecs_ij[:, order[:k]])
				filters.append(Fij)
		if not filters:
			return np.eye(n_channels, min(self.n_components, n_channels))
		F = np.hstack(filters)
		return F[:, : min(self.n_components, F.shape[1])]

	def _apply_filters(self, X: np.ndarray) -> np.ndarray:
		n_epochs, _, _ = X.shape
		n_components = self.filters_.shape[1]
		Z = np.zeros((n_epochs, n_components))
		for e in range(n_epochs):
			Y = np.dot(self.filters_.T, X[e])
			var = np.var(Y, axis=1)
			Z[e] = np.log(var + 1e-10)
		return Z


def _covariance_matrix(X: np.ndarray, samples_in_rows: bool = True) -> np.ndarray:
	"""Compute sample covariance matrix from scratch, unbiased.

	Parameters
	----------
	X : array-like
		Data matrix with either samples in rows and features in columns, or vice versa.
	samples_in_rows : bool
		If True, interpret rows as samples. If False, interpret columns as samples.
	"""
	X = np.asarray(X)
	Xw = X if samples_in_rows else X.T
	n_samples, n_features = Xw.shape
	if n_samples <= 1:
		return np.zeros((n_features, n_features), dtype=float)
	mean = np.mean(Xw, axis=0)
	Xc = Xw - mean
	cov = (Xc.T @ Xc) / float(n_samples - 1)
	return cov



