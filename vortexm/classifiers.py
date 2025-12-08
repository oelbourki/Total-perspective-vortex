from __future__ import annotations

from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
import numpy as np


def get_classifier(name: str) -> BaseEstimator:
	name = name.lower()
	if name in ("custom_lda",):
		return CustomLDAClassifier()
	if name in ("svm", "svc"):
		return SVC(probability=True, kernel='rbf', C=1.0, gamma='scale')
	if name in ("lda",):
		return LinearDiscriminantAnalysis()
	if name in ("logistic", "logistic_regression", "lr"):
		return LogisticRegression(max_iter=200)
	if name in ("rf", "random_forest"):
		return RandomForestClassifier(n_estimators=200, n_jobs=-1)
	raise ValueError(f"Unknown classifier: {name}")


class CustomLDAClassifier(BaseEstimator, ClassifierMixin):

	def __init__(self, shrinkage: float = 0.1, use_pinv: bool = True, priors: np.ndarray | None = None):
		self.shrinkage = float(max(0.0, min(1.0, shrinkage)))
		self.use_pinv = bool(use_pinv)
		self.priors = priors  # Store as 'priors' for sklearn compatibility
		self.user_priors = priors  # Keep for internal use
		self.classes_: np.ndarray | None = None
		self.means_: np.ndarray | None = None
		self.priors_: np.ndarray | None = None
		self.covariance_: np.ndarray | None = None
		self.inv_covariance_: np.ndarray | None = None
		self.coef_: np.ndarray | None = None
		self.intercept_: np.ndarray | None = None

	def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomLDAClassifier':
		X = np.asarray(X)
		y = np.asarray(y)
		classes = np.unique(y)
		if classes.size < 2:
			raise ValueError("CustomLDAClassifier requires at least two classes")
		n_classes = classes.size
		n_samples, n_features = X.shape
		means = []
		priors = []
		# Pooled covariance accumulator
		Sw = np.zeros((n_features, n_features), dtype=float)
		for c in classes:
			Xc = X[y == c]
			if Xc.shape[0] == 0:
				raise ValueError(f"Class {c} has no samples")
			mu = Xc.mean(axis=0)
			means.append(mu)
			priors.append(Xc.shape[0] / n_samples)
			Xc_centered = Xc - mu
			Sw += Xc_centered.T @ Xc_centered
		# Normalize pooled covariance by DoF (N - K)
		Sw /= max(1, (n_samples - n_classes))
		# Simple shrinkage towards diagonal
		diag = np.diag(np.diag(Sw))
		cov = (1.0 - self.shrinkage) * Sw + self.shrinkage * diag
		# Invert covariance robustly
		inv_cov = np.linalg.pinv(cov) if self.use_pinv else np.linalg.inv(cov)
		means = np.vstack(means)
		priors = self.user_priors if self.user_priors is not None else np.asarray(priors, dtype=float)
		# Linear terms and intercepts for each class
		# w_c = inv_cov @ mu_c, b_c = -0.5 * mu_c^T inv_cov mu_c + log(pi_c)
		W = (inv_cov @ means.T).T  # (C, F)
		quad = np.einsum('cf,fg,cg->c', means, inv_cov, means)
		intercept = -0.5 * quad + np.log(priors + 1e-12)
		# Save
		self.classes_ = classes
		self.means_ = means
		self.priors_ = priors
		self.covariance_ = cov
		self.inv_covariance_ = inv_cov
		self.coef_ = W
		self.intercept_ = intercept
		return self

	def _decision_function(self, X: np.ndarray) -> np.ndarray:
		X = np.asarray(X)
		if self.coef_ is None or self.intercept_ is None:
			raise RuntimeError("CustomLDAClassifier is not fitted")
		# scores[i, c] = X_i dot w_c + b_c
		return X @ self.coef_.T + self.intercept_

	def predict(self, X: np.ndarray) -> np.ndarray:
		scores = self._decision_function(X)
		idx = np.argmax(scores, axis=1)
		return self.classes_[idx]

	def predict_proba(self, X: np.ndarray) -> np.ndarray:
		scores = self._decision_function(X)
		# softmax for calibrated-like probabilities
		scores = scores - np.max(scores, axis=1, keepdims=True)
		exp = np.exp(scores)
		proba = exp / np.sum(exp, axis=1, keepdims=True)
		return proba



