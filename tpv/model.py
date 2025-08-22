from __future__ import annotations

from typing import Tuple

import numpy as np
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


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


def build_csp_lda_pipeline(
    n_components: int = 6,
    reg: float | str | None = None,
) -> Pipeline:
    """
    Build a sklearn Pipeline: CSP feature extractor + LDA classifier.
    """
    csp = CSP(n_components=n_components, reg=reg, log=True, norm_trace=False)
    lda = LinearDiscriminantAnalysis()
    pipeline = Pipeline([
        ("ensure64", EnsureFloat64Transformer()),
        ("csp", csp),
        ("lda", lda),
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


