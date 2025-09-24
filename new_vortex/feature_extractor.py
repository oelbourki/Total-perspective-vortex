#!/usr/bin/env python3
"""
Feature Extractor for EEG BCI System
Implements advanced feature extraction and engineering for motor imagery classification.
"""

import numpy as np
from scipy import signal
from scipy.stats import skew, kurtosis
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Union, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class BandpowerExtractor(BaseEstimator, TransformerMixin):
    """
    Extract bandpower features from EEG data.
    Implements the mandatory feature extraction requirements.
    """
    
    def __init__(self, sfreq: float, bands: Optional[List[Tuple[float, float]]] = None):
        """
        Initialize bandpower extractor.
        
        Args:
            sfreq: Sampling frequency
            bands: List of (low, high) frequency bands
        """
        self.sfreq = sfreq
        if bands is None:
            # Motor imagery relevant bands
            self.bands = [
                (8, 12),   # Alpha
                (12, 16),  # Low beta
                (16, 20),  # Mid beta
                (20, 24),  # High beta
                (24, 30),  # Gamma
                (30, 40)   # High gamma
            ]
        else:
            self.bands = bands
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'BandpowerExtractor':
        """
        Fit the extractor (no fitting needed for bandpower).
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (optional)
            
        Returns:
            self
        """
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract bandpower features.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Bandpower features (n_epochs, n_channels * n_bands)
        """
        n_epochs, n_channels, n_times = X.shape
        n_bands = len(self.bands)
        
        features = np.zeros((n_epochs, n_channels * n_bands))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                signal_data = X[epoch_idx, ch_idx, :]
                
                for band_idx, (low, high) in enumerate(self.bands):
                    # Calculate power in frequency band
                    power = self._calculate_bandpower(signal_data, low, high)
                    features[epoch_idx, ch_idx * n_bands + band_idx] = power
        
        return features
    
    def _calculate_bandpower(self, signal_data: np.ndarray, low: float, high: float) -> float:
        """
        Calculate power in a specific frequency band.
        
        Args:
            signal_data: 1D signal data
            low: Low frequency cutoff
            high: High frequency cutoff
            
        Returns:
            Band power
        """
        # Compute power spectral density
        freqs, psd = signal.welch(signal_data, fs=self.sfreq, nperseg=min(256, len(signal_data)))
        
        # Find frequency indices
        freq_mask = (freqs >= low) & (freqs <= high)
        
        # Calculate band power
        band_power = np.trapz(psd[freq_mask], freqs[freq_mask])
        
        return band_power

class WaveletExtractor(BaseEstimator, TransformerMixin):
    """
    Extract features using wavelet transform (bonus feature).
    """
    
    def __init__(self, wavelet: str = 'db4', scales: Optional[List[int]] = None):
        """
        Initialize wavelet extractor.
        
        Args:
            wavelet: Wavelet type
            scales: List of scales to use
        """
        self.wavelet = wavelet
        if scales is None:
            self.scales = list(range(1, 9))  # 8 scales
        else:
            self.scales = scales
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'WaveletExtractor':
        """Fit the extractor."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract wavelet features.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Wavelet features
        """
        try:
            import pywt
        except ImportError:
            print("Warning: pywt not available, using FFT-based approximation")
            return self._fft_approximation(X)
        
        n_epochs, n_channels, n_times = X.shape
        n_scales = len(self.scales)
        
        features = np.zeros((n_epochs, n_channels * n_scales))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                signal_data = X[epoch_idx, ch_idx, :]
                
                for scale_idx, scale in enumerate(self.scales):
                    # Continuous wavelet transform
                    coeffs, _ = pywt.cwt(signal_data, np.arange(1, scale + 1), self.wavelet)
                    
                    # Extract energy as feature
                    energy = np.sum(np.abs(coeffs) ** 2)
                    features[epoch_idx, ch_idx * n_scales + scale_idx] = energy
        
        return features
    
    def _fft_approximation(self, X: np.ndarray) -> np.ndarray:
        """FFT-based approximation when pywt is not available."""
        n_epochs, n_channels, n_times = X.shape
        n_scales = len(self.scales)
        
        features = np.zeros((n_epochs, n_channels * n_scales))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                signal_data = X[epoch_idx, ch_idx, :]
                
                # FFT-based frequency analysis
                fft_data = np.abs(np.fft.fft(signal_data))
                freqs = np.fft.fftfreq(len(signal_data))
                
                for scale_idx, scale in enumerate(self.scales):
                    # Approximate wavelet energy using FFT
                    freq_mask = (np.abs(freqs) >= 1/scale) & (np.abs(freqs) <= 2/scale)
                    energy = np.sum(fft_data[freq_mask] ** 2)
                    features[epoch_idx, ch_idx * n_scales + scale_idx] = energy
        
        return features

class StatisticalExtractor(BaseEstimator, TransformerMixin):
    """
    Extract statistical features from EEG data.
    """
    
    def __init__(self, features: Optional[List[str]] = None):
        """
        Initialize statistical extractor.
        
        Args:
            features: List of statistical features to extract
        """
        if features is None:
            self.features = ['mean', 'std', 'var', 'skew', 'kurt', 'energy']
        else:
            self.features = features
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'StatisticalExtractor':
        """Fit the extractor."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract statistical features.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Statistical features
        """
        n_epochs, n_channels, n_times = X.shape
        n_features = len(self.features)
        
        features = np.zeros((n_epochs, n_channels * n_features))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                signal_data = X[epoch_idx, ch_idx, :]
                
                for feat_idx, feature in enumerate(self.features):
                    if feature == 'mean':
                        value = np.mean(signal_data)
                    elif feature == 'std':
                        value = np.std(signal_data)
                    elif feature == 'var':
                        value = np.var(signal_data)
                    elif feature == 'skew':
                        value = skew(signal_data)
                    elif feature == 'kurt':
                        value = kurtosis(signal_data)
                    elif feature == 'energy':
                        value = np.sum(signal_data ** 2)
                    else:
                        value = 0
                    
                    features[epoch_idx, ch_idx * n_features + feat_idx] = value
        
        return features

class AdvancedFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Advanced feature extractor combining multiple methods.
    Implements bonus feature engineering requirements.
    """
    
    def __init__(self, sfreq: float, use_wavelets: bool = True, use_statistics: bool = True):
        """
        Initialize advanced feature extractor.
        
        Args:
            sfreq: Sampling frequency
            use_wavelets: Whether to use wavelet features
            use_statistics: Whether to use statistical features
        """
        self.sfreq = sfreq
        self.use_wavelets = use_wavelets
        self.use_statistics = use_statistics
        
        # Initialize sub-extractors
        self.bandpower_extractor = BandpowerExtractor(sfreq)
        
        if use_wavelets:
            self.wavelet_extractor = WaveletExtractor()
        
        if use_statistics:
            self.statistical_extractor = StatisticalExtractor()
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'AdvancedFeatureExtractor':
        """Fit all sub-extractors."""
        self.bandpower_extractor.fit(X, y)
        
        if self.use_wavelets:
            self.wavelet_extractor.fit(X, y)
        
        if self.use_statistics:
            self.statistical_extractor.fit(X, y)
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract all features.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Combined features
        """
        features_list = []
        
        # Bandpower features (mandatory)
        bandpower_features = self.bandpower_extractor.transform(X)
        features_list.append(bandpower_features)
        
        # Wavelet features (bonus)
        if self.use_wavelets:
            try:
                wavelet_features = self.wavelet_extractor.transform(X)
                features_list.append(wavelet_features)
            except Exception as e:
                print(f"Warning: Wavelet extraction failed: {e}")
        
        # Statistical features (bonus)
        if self.use_statistics:
            statistical_features = self.statistical_extractor.transform(X)
            features_list.append(statistical_features)
        
        # Combine all features
        combined_features = np.hstack(features_list)
        
        return combined_features

class FrequencyBandExtractor(BaseEstimator, TransformerMixin):
    """
    Extract features from specific frequency bands relevant to motor imagery.
    Implements the mandatory requirement to keep significant frequencies (~8-40Hz).
    """
    
    def __init__(self, sfreq: float, bands: Optional[List[Tuple[float, float]]] = None):
        """
        Initialize frequency band extractor.
        
        Args:
            sfreq: Sampling frequency
            bands: List of (low, high) frequency bands
        """
        self.sfreq = sfreq
        if bands is None:
            # Motor imagery relevant bands (8-40Hz as required)
            self.bands = [
                (8, 12),   # Alpha (relaxation)
                (12, 16),  # Low beta (motor preparation)
                (16, 20),  # Mid beta (motor execution)
                (20, 24),  # High beta (motor control)
                (24, 30),  # Gamma (attention)
                (30, 40)   # High gamma (consciousness)
            ]
        else:
            self.bands = bands
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'FrequencyBandExtractor':
        """Fit the extractor."""
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Extract frequency band features.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Frequency band features
        """
        n_epochs, n_channels, n_times = X.shape
        n_bands = len(self.bands)
        
        features = np.zeros((n_epochs, n_channels * n_bands))
        
        for epoch_idx in range(n_epochs):
            for ch_idx in range(n_channels):
                signal_data = X[epoch_idx, ch_idx, :]
                
                for band_idx, (low, high) in enumerate(self.bands):
                    # Filter signal to frequency band
                    filtered_signal = self._bandpass_filter(signal_data, low, high)
                    
                    # Extract features from filtered signal
                    power = np.sum(filtered_signal ** 2)
                    features[epoch_idx, ch_idx * n_bands + band_idx] = power
        
        return features
    
    def _bandpass_filter(self, signal_data: np.ndarray, low: float, high: float) -> np.ndarray:
        """
        Apply bandpass filter to signal.
        
        Args:
            signal_data: Input signal
            low: Low frequency cutoff
            high: High frequency cutoff
            
        Returns:
            Filtered signal
        """
        # Design Butterworth filter
        nyquist = self.sfreq / 2
        low_norm = low / nyquist
        high_norm = high / nyquist
        
        b, a = signal.butter(4, [low_norm, high_norm], btype='band')
        
        # Apply filter
        filtered_signal = signal.filtfilt(b, a, signal_data)
        
        return filtered_signal
