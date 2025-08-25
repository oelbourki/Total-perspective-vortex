from __future__ import annotations

from typing import Tuple, Optional, List

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
import mne


class EnsureFloat64Transformer(BaseEstimator, TransformerMixin):
    """
    Ensure input X is float64 and C-contiguous for downstream MNE operations.
    Works with 3D EEG data shaped (n_epochs, n_channels, n_times).
    """

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not isinstance(X, np.ndarray):
            X = np.asarray(X)
        if X.dtype != np.float64 or not X.flags.c_contiguous:
            X = np.ascontiguousarray(X, dtype=np.float64)
        return X


class CustomCSP(BaseEstimator, TransformerMixin):
    """
    Simple two-class CSP implementation compatible with scikit-learn.

    Parameters
    - n_components: number of spatial filters (features) to select. If None, use all.
    - reg: optional Tikhonov regularization added to class-wise covariances.
    - log: whether to return log-variance features.

    Notes
    - Expects X with shape (n_epochs, n_channels, n_times), y in {0, 1}.
    - Returns features with shape (n_epochs, n_components).
    """

    def __init__(
        self,
        n_components: Optional[int] = 6,
        reg: Optional[float] = None,
        log: bool = True,
    ) -> None:
        self.n_components = n_components
        self.reg = reg
        self.log = log
        self.filters_: Optional[np.ndarray] = None  # shape (n_channels, n_channels)

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        if y is None:
            raise ValueError("CustomCSP requires labels y with two classes {0,1}.")
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(int)

        classes = np.unique(y)
        if classes.shape[0] != 2:
            raise ValueError(f"CustomCSP supports exactly 2 classes, got {classes}.")

        # Compute normalized covariance per epoch, then average per class
        def cov_epoch(epoch: np.ndarray) -> np.ndarray:
            # epoch: (n_channels, n_times)
            # Normalize by trace for scale invariance
            c = np.cov(epoch)
            tr = np.trace(c)
            if tr <= 0:
                return c
            return c / tr

        X0 = X[y == classes[0]]
        X1 = X[y == classes[1]]

        C0 = np.mean([cov_epoch(e) for e in X0], axis=0)
        C1 = np.mean([cov_epoch(e) for e in X1], axis=0)

        if self.reg is not None and self.reg > 0:
            # Tikhonov regularization
            C0 = C0 + self.reg * np.eye(C0.shape[0])
            C1 = C1 + self.reg * np.eye(C1.shape[0])

        C = C0 + C1

        # Whitening transform of composite covariance C
        evals, evecs = np.linalg.eigh(C)
        # Numerical safety
        evals = np.clip(evals, a_min=1e-12, a_max=None)
        White = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T

        S0 = White @ C0 @ White.T
        # Solve generalized eigenproblem by eigen-decomposition of S0 in whitened space
        evals_s, evecs_s = np.linalg.eigh(S0)
        # Sort descending by eigenvalues (variance for class 0)
        order = np.argsort(evals_s)[::-1]
        evecs_s = evecs_s[:, order]

        # Projection matrix: rows are spatial filters
        self.filters_ = (evecs_s.T @ White).astype(np.float64, copy=False)

        # Select components: typically take k/2 from top and k/2 from bottom
        if self.n_components is not None and self.n_components < self.filters_.shape[0]:
            k = int(self.n_components)
            k2 = k // 2
            if k2 > 0:
                idx = np.r_[0:k2, -k + k2:0]  # first k/2 and last k - k/2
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
            projected = self.filters_ @ epoch  # (n_comp, n_times)
            var = np.var(projected, axis=1)
            if self.log:
                var = np.log(var + 1e-12)
            features[i] = var
        return features


def build_csp_lda_pipeline(
    n_components: int = 6,
    reg: float | None = None,
) -> Pipeline:
    """
    Build a sklearn Pipeline: CustomCSP feature extractor + LDA classifier.
    """
    csp = CustomCSP(n_components=n_components, reg=reg, log=True)
    # csp = CSP(n_components=n_components, reg=reg, log=True, norm_trace=False)
    lda = LinearDiscriminantAnalysis()
    pipeline = Pipeline([
        ("ensure64", EnsureFloat64Transformer()),
        ("csp", csp),
        ("lda", lda),
    ])
    return pipeline


class WaveletBandpowerTransformer(BaseEstimator, TransformerMixin):
    """
    Compute per-channel bandpower using Morlet wavelets.

    Parameters
    - sfreq: sampling frequency (Hz)
    - bands: list of (fmin, fmax) tuples defining bands
    - n_cycles: float or array for Morlet; defaults to 7.
    - log: whether to log-transform bandpower features.

    Input X shape: (n_epochs, n_channels, n_times)
    Output shape: (n_epochs, n_channels * n_bands)
    """

    def __init__(
        self,
        sfreq: float,
        bands: Optional[List[Tuple[float, float]]] = None,
        n_cycles: float = 7.0,
        log: bool = True,
    ) -> None:
        self.sfreq = float(sfreq)
        self.bands = bands or [(8.0, 12.0), (12.0, 30.0)]
        self.n_cycles = n_cycles
        self.log = log

    def fit(self, X: np.ndarray, y: np.ndarray | None = None):
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        # Build frequency grid per band and average power within band
        band_features = []
        for (fmin, fmax) in self.bands:
            # Use a small freq grid within the band
            freqs = np.linspace(fmin, fmax, num=5)
            power = mne.time_frequency.tfr_array_morlet(
                X,
                sfreq=self.sfreq,
                freqs=freqs,
                n_cycles=self.n_cycles,
                output="power",
                n_jobs=1,
            )  # shape: (n_epochs, n_channels, n_freqs, n_times)
            # Average over time then over freqs within band
            band_pow = power.mean(axis=-1).mean(axis=-1)  # (n_epochs, n_channels)
            if self.log:
                band_pow = np.log(band_pow + 1e-12)
            band_features.append(band_pow)
        feats = np.concatenate(band_features, axis=1)  # (n_epochs, n_channels * n_bands)
        return feats


def build_classifier(name: str):
    name = (name or "lda").lower()
    if name == "lda":
        return LinearDiscriminantAnalysis()
    if name == "svm":
        return SVC(C=1.0, kernel="linear", probability=False, class_weight="balanced")
    if name in ("logreg", "lr"):
        return LogisticRegression(max_iter=200, class_weight="balanced")
    raise ValueError(f"Unknown classifier: {name}")


def build_wavelet_pipeline(
    sfreq: float,
    bands: Optional[List[Tuple[float, float]]] = None,
    classifier: str = "lda",
) -> Pipeline:
    wbt = WaveletBandpowerTransformer(sfreq=sfreq, bands=bands)
    clf = build_classifier(classifier)
    pipeline = Pipeline([
        ("ensure64", EnsureFloat64Transformer()),
        ("wavelet", wbt),
        ("scale", StandardScaler()),
        ("clf", clf),
    ])
    return pipeline


def epochs_to_Xy(epochs) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert MNE Epochs to (X, y) suitable for sklearn.
    X shape: (n_epochs, n_channels, n_times)
    y shape: (n_epochs,)
    """
    # Ensure float64 to avoid MNE RawArray precision error when CSP computes rank
    X = epochs.get_data(copy=True).astype(np.float64, copy=False)
    y = epochs.events[:, -1].astype(int)
    return X, y


