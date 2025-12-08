from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.signal import welch
from typing import Optional

try:
	import pywt
	PYWT_AVAILABLE = True
except Exception:
	PYWT_AVAILABLE = False


class BandpowerExtractor(BaseEstimator, TransformerMixin):
	"""Compute log-bandpower features per channel in 8–40 Hz band."""

	def __init__(self, sfreq: float = 160.0, fmin: float = 8.0, fmax: float = 40.0):
		self.sfreq = sfreq
		self.fmin = fmin
		self.fmax = fmax

	def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'BandpowerExtractor':
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		# X: (n_epochs, n_channels, n_times)
		X = np.asarray(X)
		n_epochs, n_channels, n_times = X.shape
		freqs = np.fft.rfftfreq(n_times, 1.0 / self.sfreq)
		band_mask = (freqs >= self.fmin) & (freqs <= self.fmax)
		features = np.zeros((n_epochs, n_channels))
		for e in range(n_epochs):
			fft_vals = np.fft.rfft(X[e], axis=1)
			psd = (np.abs(fft_vals) ** 2) / n_times
			band_power = psd[:, band_mask].mean(axis=1)
			features[e] = np.log(band_power + 1e-12)
		return features


class WaveletFeatureExtractor(BaseEstimator, TransformerMixin):

	def __init__(self, sfreq: float = 160.0, use_wavelets: bool = True, use_statistics: bool = True):
		self.sfreq = sfreq
		self.use_wavelets = use_wavelets and PYWT_AVAILABLE
		self.use_statistics = use_statistics

	def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'WaveletFeatureExtractor':
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		X = np.asarray(X)
		n_epochs, n_channels, n_times = X.shape
		feature_list = []
		for e in range(n_epochs):
			per_epoch_feats = []
			for c in range(n_channels):
				sig = X[e, c]
				channel_feats = []
				if self.use_statistics:
					channel_feats.extend([
						sig.mean(), sig.std(), sig.min(), sig.max(), np.median(sig)
					])
				if self.use_wavelets:
					coeffs = pywt.wavedec(sig, 'db4', level=3)
					channel_feats.extend([float(np.log(np.var(coef) + 1e-12)) for coef in coeffs])
				per_epoch_feats.extend(channel_feats)
			feature_list.append(per_epoch_feats)
		return np.asarray(feature_list)


class WelchBandpowerExtractor(BaseEstimator, TransformerMixin):
	"""Compute log-bandpower per channel using Welch's PSD with robust averaging."""

	def __init__(self, sfreq: float = 160.0, fmin: float = 8.0, fmax: float = 40.0, nperseg: Optional[int] = None, noverlap: Optional[int] = None):
		self.sfreq = sfreq
		self.fmin = fmin
		self.fmax = fmax
		self.nperseg = nperseg
		self.noverlap = noverlap

	def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'WelchBandpowerExtractor':
		return self

	def transform(self, X: np.ndarray) -> np.ndarray:
		# X: (n_epochs, n_channels, n_times)
		X = np.asarray(X)
		n_epochs, n_channels, _ = X.shape
		features = np.zeros((n_epochs, n_channels))
		for e in range(n_epochs):
			for c in range(n_channels):
				f, Pxx = welch(X[e, c], fs=self.sfreq, nperseg=self.nperseg, noverlap=self.noverlap)
				mask = (f >= self.fmin) & (f <= self.fmax)
				band_power = float(np.mean(Pxx[mask])) if np.any(mask) else 0.0
				features[e, c] = np.log(band_power + 1e-12)
		return features



