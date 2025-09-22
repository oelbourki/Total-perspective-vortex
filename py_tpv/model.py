from __future__ import annotations

from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from scipy import linalg


class EnsureFloat32Tensor(BaseEstimator, TransformerMixin):
	def fit(self, X: np.ndarray, y: np.ndarray | None = None):
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		if not isinstance(X, np.ndarray):
			X = np.asarray(X)
		if X.dtype != np.float32 or not X.flags.c_contiguous:
			X = np.ascontiguousarray(X, dtype=np.float32)
		return X


class PerEpochStandardizer(BaseEstimator, TransformerMixin):
	def fit(self, X: np.ndarray, y: np.ndarray | None = None):
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		X = np.asarray(X, dtype=np.float32)
		mean = X.mean(axis=2, keepdims=True)
		std = X.std(axis=2, keepdims=True)
		std[std == 0] = 1.0
		return (X - mean) / std


class CustomCSP(BaseEstimator, TransformerMixin):
	def __init__(self, n_components: Optional[int] = 6, reg: Optional[float] = 1e-3, log: bool = True, cov_estimator: str = "empirical", shrinkage_alpha: Optional[float] = None) -> None:
		self.n_components = n_components
		self.reg = reg
		self.log = log
		# Do not mutate parameters here; store as provided for sklearn cloning
		self.cov_estimator = cov_estimator
		self.shrinkage_alpha = shrinkage_alpha
		self.filters_: Optional[np.ndarray] = None

	def fit(self, X: np.ndarray, y: np.ndarray | None = None):
		if y is None:
			raise ValueError("CustomCSP requires labels y with two classes {0,1}.")
		X = np.asarray(X, dtype=np.float64)
		y = np.asarray(y).astype(int)
		classes = np.unique(y)
		if classes.shape[0] != 2:
			raise ValueError(f"CustomCSP supports exactly 2 classes, got {classes}.")
		def cov_epoch(epoch: np.ndarray) -> np.ndarray:
			c = np.cov(epoch)
			tr = np.trace(c)
			if tr <= 0:
				return c
			return c / tr

		# Normalize estimator choice locally to avoid mutating init param
		cov_estimator = (self.cov_estimator or "empirical")
		if isinstance(cov_estimator, str):
			cov_estimator = cov_estimator.lower()
		def estimate_covariance(Xc: np.ndarray) -> np.ndarray:
			# Xc: (n_epochs, n_channels, n_times) normalized per-epoch covariances averaged
			C_emp = np.mean([cov_epoch(e) for e in Xc], axis=0)
			if cov_estimator == "empirical":
				C = C_emp
			elif cov_estimator in ("ledoit_wolf", "lw"):
				try:
					from sklearn.covariance import LedoitWolf
					# LedoitWolf expects (n_samples, n_features)
					# Flatten per-epoch across time to features per channel via covariance vectorization is non-trivial;
					# We approximate by sampling along time: stack epochs x time as samples, channels as features.
					E, C, T = Xc.shape
					X_2d = Xc.transpose(0, 2, 1).reshape(E * T, C)
					C = LedoitWolf().fit(X_2d).covariance_
				except Exception:
					C = C_emp
			elif cov_estimator in ("oas",):
				try:
					from sklearn.covariance import OAS
					E, C, T = Xc.shape
					X_2d = Xc.transpose(0, 2, 1).reshape(E * T, C)
					C = OAS().fit(X_2d).covariance_
				except Exception:
					C = C_emp
			elif cov_estimator in ("diag_shrinkage", "diag"):
				alpha = float(self.shrinkage_alpha) if self.shrinkage_alpha is not None else 0.1
				alpha = max(0.0, min(1.0, alpha))
				D = np.diag(np.diag(C_emp))
				C = (1.0 - alpha) * C_emp + alpha * D
			else:
				C = C_emp
			return C
		X0 = X[y == classes[0]]
		X1 = X[y == classes[1]]
		C0 = estimate_covariance(X0)
		C1 = estimate_covariance(X1)
		if self.reg is not None and self.reg > 0:
			C0 = C0 + self.reg * np.eye(C0.shape[0])
			C1 = C1 + self.reg * np.eye(C1.shape[0])
		C = C0 + C1
		evals, evecs = np.linalg.eigh(C)
		evals = np.clip(evals, a_min=1e-12, a_max=None)
		White = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
		S0 = White @ C0 @ White.T
		evals_s, evecs_s = np.linalg.eigh(S0)
		order = np.argsort(evals_s)[::-1]
		evecs_s = evecs_s[:, order]
		self.filters_ = (evecs_s.T @ White).astype(np.float64, copy=False)
		if self.n_components is not None and self.n_components < self.filters_.shape[0]:
			k = int(self.n_components)
			k2 = k // 2
			if k2 > 0:
				idx = np.r_[0:k2, -k + k2:0]
			else:
				idx = np.r_[:k]
			self.filters_ = self.filters_[idx]
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		if self.filters_ is None:
			raise RuntimeError("CustomCSP is not fitted. Call fit first.")
		X = np.asarray(X, dtype=np.float64)
		n_epochs = X.shape[0]
		n_comp = self.filters_.shape[0]
		features = np.empty((n_epochs, n_comp), dtype=np.float64)
		for i in range(n_epochs):
			epoch = X[i]
			projected = self.filters_ @ epoch
			var = np.var(projected, axis=1)
			if self.log:
				var = np.log(var + 1e-12)
			features[i] = var
		return features


class FastCSP(BaseEstimator, TransformerMixin):
	"""
	FAST_CSP implementation based on the vortex folder implementation.
	This is a simplified CSP that directly computes variance features.
	"""

	def __init__(self, n_components: int = 4):
		self.n_components = n_components
		self.filters = None
		self.n_classes = None
		self.mean = None
		self.std = None

	def calculate_cov_(self, X, y):
		"""
		Calculate the covariance matrices for each class.
		"""
		_, n_channels, _ = X.shape
		covs = []

		# Iterate over each class
		for l in self.n_classes:
			# Select epochs corresponding to the current class
			lX = X[np.where(y == l)]
			# Transpose to have shape (n_channels, n_epochs, n_times)
			lX = lX.transpose([1, 0, 2])
			# Reshape to (n_channels, -1)
			lX = lX.reshape(n_channels, -1)
			# Calculate covariance matrix for the class
			covs.append(np.cov(lX))

		return np.asarray(covs)

	def calculate_eig_(self, covs):
		"""
		Calculate eigenvalues and eigenvectors for pairwise combinations of covariance matrices.
		"""
		eigenvalues, eigenvectors = [], []

		# Iterate over each covariance matrix
		for idx, cov in enumerate(covs):
			# Iterate over remaining covariance matrices to create pairwise combinations
			for iidx, compCov in enumerate(covs):
				if idx < iidx:  # Consider each pair only once
					# Solve the generalized eigenvalue problem
					eigVals, eigVects = linalg.eig(cov, cov + compCov)
					# Sort eigenvalues in descending order
					sorted_indices = np.argsort(np.abs(eigVals - 0.5))[::-1]
					# Store sorted eigenvalues and corresponding eigenvectors
					eigenvalues.append(eigVals[sorted_indices])
					eigenvectors.append(eigVects[:, sorted_indices])

		return eigenvalues, eigenvectors

	def pick_filters(self, eigenvectors):
		"""
		Select CSP filters based on the sorted eigenvectors.
		"""
		filters = []

		# Iterate over each set of eigenvectors
		for EigVects in eigenvectors:
			# If filters is empty, directly assign the first set of eigenvectors
			if filters == []:
				filters = EigVects[:, :self.n_components]
			else:
				# Concatenate the current set of eigenvectors to the existing filters
				filters = np.concatenate([filters, EigVects[:, :self.n_components]], axis=1)

		# Transpose the filters matrix and store it in the `filters` attribute
		self.filters = filters.T

	def fit(self, X, y):
		self.n_classes = np.unique(y)

		if len(self.n_classes) < 2:
			raise ValueError("n_classes must be >= 2")

		# Calculate the covariance matrices for each class
		covs = self.calculate_cov_(X, y)

		# Calculate the eigenvalues and eigenvectors for the covariances
		eigenvalues, eigenvectors = self.calculate_eig_(covs)

		# Pick the CSP filters based on eigenvalues and eigenvectors
		self.pick_filters(eigenvectors)

		# Transform the input data using the selected CSP filters
		X = np.asarray([np.dot(self.filters, epoch) for epoch in X])
		X = (X ** 2).mean(axis=2)

		# Standardize features
		self.mean = X.mean(axis=0)
		self.std = X.std(axis=0)

	def transform(self, X):
		# Transform the input data using the selected CSP filters
		X = np.asarray([np.dot(self.filters, epoch) for epoch in X])

		# Square and average along the time axis
		X = (X ** 2).mean(axis=2)

		# Standardize features
		X -= self.mean
		X /= self.std

		return X

	def fit_transform(self, X, y):
		self.fit(X, y)
		return self.transform(X)


def build_classifier(name: str):
	name = (name or "lda").lower()
	if name == "lda":
		return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
	if name == "svm":
		return SVC(C=1.0, kernel="linear", probability=False, class_weight="balanced")
	if name in ("logreg", "lr"):
		return LogisticRegression(max_iter=200, class_weight="balanced")
	if name in ("rf", "random_forest"):
		return RandomForestClassifier(n_estimators=100, random_state=42, class_weight="balanced")
	raise ValueError(f"Unknown classifier: {name}")


def build_csp_pipeline(n_components: int = 6, reg: float | None = None, classifier: str = "lda") -> Pipeline:
	csp = CustomCSP(n_components=n_components, reg=reg if reg is not None else 1e-3, log=True)
	clf = build_classifier(classifier)
	steps = [
		("ensure32", EnsureFloat32Tensor()),
		("epoch_std", PerEpochStandardizer()),
		("csp", csp),
	]
	if classifier != "lda":
		steps.append(("scale", StandardScaler()))
		steps.append(("clf", clf))
	else:
		steps.append(("lda", clf))
	return Pipeline(steps)


class BandpowerTransformer(BaseEstimator, TransformerMixin):
	"""Compute log bandpower features per epoch and channel via Welch PSD.

	Returns features with shape (n_epochs, n_channels * n_bands).
	"""

	def __init__(self, sfreq: float, bands: Optional[List[Tuple[float, float]]] = None, nperseg: Optional[int] = None, noverlap: Optional[int] = None) -> None:
		self.sfreq = float(sfreq)
		self.bands = bands if bands is not None else [(8.0, 12.0), (12.0, 30.0)]
		self.nperseg = int(nperseg) if nperseg is not None else None
		self.noverlap = int(noverlap) if noverlap is not None else None

	def fit(self, X: np.ndarray, y: np.ndarray | None = None):
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		from scipy.signal import welch
		X = np.asarray(X, dtype=np.float64)
		n_epochs, n_channels, n_times = X.shape
		# Choose defaults based on epoch length if not provided
		nperseg = self.nperseg or max(64, min(256, n_times // 2))
		noverlap = self.noverlap or nperseg // 2
		features = np.empty((n_epochs, n_channels * len(self.bands)), dtype=np.float64)
		for i in range(n_epochs):
			f_idx = 0
			for ch in range(n_channels):
				f, Pxx = welch(X[i, ch], fs=self.sfreq, nperseg=nperseg, noverlap=noverlap)
				for (f_lo, f_hi) in self.bands:
					mask = (f >= f_lo) & (f <= f_hi)
					band_power = np.trapz(Pxx[mask], f[mask]) if np.any(mask) else 0.0
					# Log-power with small epsilon for stability
					features[i, ch * len(self.bands) + f_idx] = np.log(band_power + 1e-12)
					f_idx = (f_idx + 1) % len(self.bands)
		return features


def build_bandpower_pipeline(sfreq: float, classifier: str = "svm", bands: Optional[List[Tuple[float, float]]] = None) -> Pipeline:
	"""Build a simple bandpower + classifier pipeline.

	Defaults to two bands: mu (8–12 Hz) and beta (12–30 Hz), with a linear SVM.
	"""
	from sklearn.preprocessing import StandardScaler
	bandpow = BandpowerTransformer(sfreq=float(sfreq), bands=bands)
	clf = build_classifier(classifier)
	steps = [
		("ensure32", EnsureFloat32Tensor()),
		("epoch_std", PerEpochStandardizer()),
		("bandpower", bandpow),
		("scale", StandardScaler()),
		("clf", clf),
	]
	return Pipeline(steps)


class EEGNetLight(nn.Module):
	"""A small CNN for EEG inspired by EEGNet."""
	def __init__(self, n_channels: int, n_times: int, n_classes: int):
		super().__init__()
		self.conv1 = nn.Conv2d(1, 8, kernel_size=(1, 16), stride=(1, 2), padding=(0, 8))
		self.depthwise = nn.Conv2d(8, 16, kernel_size=(n_channels, 1), groups=8)
		self.pointwise = nn.Conv2d(16, 16, kernel_size=1)
		self.bn1 = nn.BatchNorm2d(16)
		self.pool = nn.AdaptiveAvgPool2d((1, None))
		# Use LazyLinear to infer correct flattened feature dim at runtime
		self.classifier = nn.LazyLinear(n_classes)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# x: (B, C, T) -> (B, 1, C, T)
		x = x.unsqueeze(1)
		x = F.elu(self.conv1(x))
		x = F.elu(self.pointwise(self.depthwise(x)))
		x = self.bn1(x)
		x = self.pool(x)
		x = torch.flatten(x, 1)
		return self.classifier(x)



class FilterBankCSP(BaseEstimator, TransformerMixin):
	"""Apply multiple band-pass filters, run CSP per band, and concatenate features.

	Parameters
	----------
	bands : list of (low, high) in Hz
	n_components : CSP components per band
	reg : CSP regularization
	log : log-variance features
	cov_estimator : covariance type for CSP (empirical, ledoit_wolf, oas, diag_shrinkage)
	shrinkage_alpha : alpha for diag_shrinkage
	"""

	def __init__(self, sfreq: Optional[float] = None, bands: Optional[List[Tuple[float, float]]] = None, n_components: int = 4, reg: Optional[float] = 1e-3, log: bool = True, cov_estimator: str = "empirical", shrinkage_alpha: Optional[float] = None) -> None:
		self.sfreq = float(sfreq) if sfreq is not None else None
		self.bands = bands if bands is not None else [(8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)]
		self.n_components = int(n_components)
		self.reg = reg
		self.log = log
		self.cov_estimator = cov_estimator
		self.shrinkage_alpha = shrinkage_alpha
		self.csps_: list[CustomCSP] = []

	def fit(self, X: np.ndarray, y: np.ndarray | None = None):
		# X: (n_epochs, n_channels, n_times)
		if y is None:
			raise ValueError("FilterBankCSP requires labels y with two classes {0,1}.")
		X = np.asarray(X, dtype=np.float64)
		self.csps_ = []
		for _ in self.bands:
			csp = CustomCSP(n_components=self.n_components, reg=self.reg, log=self.log, cov_estimator=self.cov_estimator, shrinkage_alpha=self.shrinkage_alpha)
			self.csps_.append(csp)
		# Fit CSPs on band-pass filtered signals per band
		for idx, (lo, hi) in enumerate(self.bands):
			Xb = self._bandpass_batch(X, float(lo), float(hi), self.sfreq)
			self.csps_[idx].fit(Xb, y)
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		X = np.asarray(X, dtype=np.float64)
		features_per_band = []
		for idx, (lo, hi) in enumerate(self.bands):
			Xb = self._bandpass_batch(X, float(lo), float(hi), self.sfreq)
			Fb = self.csps_[idx].transform(Xb)
			features_per_band.append(Fb)
		return np.concatenate(features_per_band, axis=1)

	@staticmethod
	def _bandpass_batch(X: np.ndarray, l_freq: float, h_freq: float, sfreq: Optional[float]) -> np.ndarray:
		# Use scipy.signal to design a zero-phase IIR/FIR band-pass, apply per-epoch/channel
		from scipy.signal import butter, filtfilt
		Xe = np.asarray(X, dtype=np.float64)
		if sfreq is None:
			# Fallback: infer sfreq from time length assuming 160 Hz if unknown
			sfreq_eff = 160.0
		else:
			sfreq_eff = float(sfreq)
		b, a = butter(N=4, Wn=[l_freq/(sfreq_eff/2.0), h_freq/(sfreq_eff/2.0)], btype='band')
		Y = np.empty_like(Xe)
		for i in range(Xe.shape[0]):
			for ch in range(Xe.shape[1]):
				Y[i, ch] = filtfilt(b, a, Xe[i, ch])
		return Y


def build_fbcsp_pipeline(sfreq: float, bands: Optional[List[Tuple[float, float]]] = None, n_components: int = 4, reg: float | None = 1e-3, classifier: str = "lda", cov_estimator: str = "empirical", shrinkage_alpha: Optional[float] = None) -> Pipeline:
	fb = FilterBankCSP(sfreq=float(sfreq), bands=bands, n_components=int(n_components), reg=reg, log=True, cov_estimator=cov_estimator, shrinkage_alpha=shrinkage_alpha)
	clf = build_classifier(classifier)
	steps = [
		("ensure32", EnsureFloat32Tensor()),
		("epoch_std", PerEpochStandardizer()),
		("fbcsp", fb),
	]
	if classifier != "lda":
		steps.append(("scale", StandardScaler()))
		steps.append(("clf", clf))
	else:
		steps.append(("lda", clf))
	return Pipeline(steps)


def build_fast_csp_pipeline(n_components: int = 4, classifier: str = "random_forest") -> Pipeline:
	"""Build a FAST_CSP + classifier pipeline.
	
	This uses the simplified CSP implementation from the vortex folder.
	Defaults to Random Forest classifier as used in the vortex baseline.
	"""
	fast_csp = FastCSP(n_components=n_components)
	clf = build_classifier(classifier)
	steps = [
		("ensure32", EnsureFloat32Tensor()),
		("epoch_std", PerEpochStandardizer()),
		("fast_csp", fast_csp),
	]
	if classifier != "lda":
		steps.append(("scale", StandardScaler()))
		steps.append(("clf", clf))
	else:
		steps.append(("lda", clf))
	return Pipeline(steps)

