#!/usr/bin/env python3
"""
Dimensionality Reduction Algorithms for EEG BCI System
Implements custom PCA and CSP algorithms as required by the subject.
"""

import numpy as np
from scipy import linalg
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA as SklearnPCA
from typing import Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')

class CustomPCA(BaseEstimator, TransformerMixin):
    """
    Custom PCA implementation with manual eigenvalue decomposition.
    Implements the mandatory dimensionality reduction requirement.
    """
    
    def __init__(self, n_components: Optional[int] = None, whiten: bool = False):
        """
        Initialize custom PCA.
        
        Args:
            n_components: Number of components to keep
            whiten: Whether to whiten the data
        """
        self.n_components = n_components
        self.whiten = whiten
        self.components_ = None
        self.explained_variance_ = None
        self.explained_variance_ratio_ = None
        self.mean_ = None
        self.n_features_in_ = None
    
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'CustomPCA':
        """
        Fit PCA to data.
        
        Args:
            X: Input data (n_samples, n_features)
            y: Labels (ignored)
            
        Returns:
            self
        """
        X = np.asarray(X)
        self.n_features_in_ = X.shape[1]
        
        # Center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_
        
        # Compute covariance matrix
        cov_matrix = np.cov(X_centered.T)
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = linalg.eigh(cov_matrix)
        
        # Sort eigenvalues and eigenvectors in descending order
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Determine number of components
        if self.n_components is None:
            self.n_components = min(X.shape[0], X.shape[1])
        else:
            self.n_components = min(self.n_components, min(X.shape[0], X.shape[1]))
        
        # Store components and explained variance
        self.components_ = eigenvectors[:, :self.n_components].T
        self.explained_variance_ = eigenvalues[:self.n_components]
        self.explained_variance_ratio_ = self.explained_variance_ / np.sum(eigenvalues)
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted PCA.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Transformed data (n_samples, n_components)
        """
        X = np.asarray(X)
        X_centered = X - self.mean_
        
        # Project data onto principal components
        X_transformed = np.dot(X_centered, self.components_.T)
        
        if self.whiten:
            X_transformed = X_transformed / np.sqrt(self.explained_variance_)
        
        return X_transformed
    
    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)

class CustomCSP(BaseEstimator, TransformerMixin):
    """
    Custom CSP (Common Spatial Patterns) implementation.
    Implements the mandatory dimensionality reduction requirement for EEG BCI.
    """
    
    def __init__(self, n_components: int = 4):
        """
        Initialize custom CSP.
        
        Args:
            n_components: Number of CSP components to keep
        """
        self.n_components = n_components
        self.filters_ = None
        self.patterns_ = None
        self.mean_ = None
        self.std_ = None
        self.n_classes_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomCSP':
        """
        Fit CSP to data.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (n_epochs,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        # Get unique classes
        self.n_classes_ = np.unique(y)
        if len(self.n_classes_) < 2:
            raise ValueError("CSP requires at least 2 classes")
        
        # Calculate covariance matrices for each class
        covs = self._calculate_covariances(X, y)
        
        # Calculate CSP filters
        self.filters_, self.patterns_ = self._calculate_csp_filters(covs)
        
        # Transform data to get mean and std for normalization
        X_transformed = self._transform_data(X)
        
        # Calculate normalization parameters
        self.mean_ = np.mean(X_transformed, axis=0)
        self.std_ = np.std(X_transformed, axis=0)
        self.std_[self.std_ == 0] = 1  # Avoid division by zero
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted CSP.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Transformed data (n_epochs, n_components)
        """
        X = np.asarray(X)
        X_transformed = self._transform_data(X)
        
        # Normalize
        X_normalized = (X_transformed - self.mean_) / self.std_
        
        return X_normalized
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def _calculate_covariances(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Calculate covariance matrices for each class.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (n_epochs,)
            
        Returns:
            Covariance matrices (n_classes, n_channels, n_channels)
        """
        n_epochs, n_channels, n_times = X.shape
        covs = []
        
        for class_label in self.n_classes_:
            # Get epochs for this class
            class_mask = (y == class_label)
            class_data = X[class_mask]
            
            if len(class_data) == 0:
                continue
            
            # Calculate covariance for each epoch
            class_covs = []
            for epoch in class_data:
                # Reshape to (n_channels, n_times)
                epoch_2d = epoch.reshape(n_channels, n_times)
                # Calculate covariance matrix
                cov = np.cov(epoch_2d)
                class_covs.append(cov)
            
            # Average covariance across epochs
            avg_cov = np.mean(class_covs, axis=0)
            covs.append(avg_cov)
        
        return np.array(covs)
    
    def _calculate_csp_filters(self, covs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate CSP filters and patterns.
        
        Args:
            covs: Covariance matrices (n_classes, n_channels, n_channels)
            
        Returns:
            Filters and patterns matrices
        """
        n_classes, n_channels, _ = covs.shape
        
        if n_classes < 2:
            raise ValueError("CSP requires at least 2 classes")
        
        # Calculate composite covariance matrix
        composite_cov = np.sum(covs, axis=0)
        
        # Eigenvalue decomposition of composite covariance
        eigenvalues, eigenvectors = linalg.eigh(composite_cov)
        
        # Sort eigenvalues and eigenvectors
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Whitening matrix
        whitening_matrix = np.dot(np.diag(1.0 / np.sqrt(eigenvalues)), eigenvectors.T)
        
        # Transform covariance matrices
        transformed_covs = []
        for cov in covs:
            transformed_cov = np.dot(whitening_matrix, np.dot(cov, whitening_matrix.T))
            transformed_covs.append(transformed_cov)
        
        # Calculate CSP filters for each class pair
        all_filters = []
        all_patterns = []
        
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                # Generalized eigenvalue problem
                eigenvalues, eigenvectors = linalg.eig(transformed_covs[i], 
                                                     transformed_covs[i] + transformed_covs[j])
                
                # Sort by eigenvalues
                idx = np.argsort(eigenvalues)[::-1]
                eigenvalues = eigenvalues[idx]
                eigenvectors = eigenvectors[:, idx]
                
                # Select components
                n_comp = min(self.n_components // (n_classes * (n_classes - 1) // 2), 
                           len(eigenvalues))
                
                # Transform back to original space
                filters = np.dot(whitening_matrix.T, eigenvectors[:, :n_comp])
                patterns = np.linalg.pinv(filters.T)
                
                all_filters.append(filters)
                all_patterns.append(patterns)
        
        # Combine all filters and patterns
        if all_filters:
            combined_filters = np.hstack(all_filters)
            combined_patterns = np.vstack(all_patterns)
            
            # Select top components
            n_total_components = min(self.n_components, combined_filters.shape[1])
            combined_filters = combined_filters[:, :n_total_components]
            combined_patterns = combined_patterns[:n_total_components, :]
        else:
            # Fallback to identity
            combined_filters = np.eye(n_channels, min(self.n_components, n_channels))
            combined_patterns = np.eye(min(self.n_components, n_channels), n_channels)
        
        return combined_filters, combined_patterns
    
    def _transform_data(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using CSP filters.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Transformed data (n_epochs, n_components)
        """
        n_epochs, n_channels, n_times = X.shape
        n_components = self.filters_.shape[1]
        
        X_transformed = np.zeros((n_epochs, n_components))
        
        for epoch_idx in range(n_epochs):
            epoch_data = X[epoch_idx]  # (n_channels, n_times)
            
            # Apply CSP filters
            filtered_data = np.dot(self.filters_.T, epoch_data)  # (n_components, n_times)
            
            # Calculate variance (power) for each component
            variances = np.var(filtered_data, axis=1)
            
            # Log transform
            X_transformed[epoch_idx] = np.log(variances + 1e-10)
        
        return X_transformed

class FastCSP(BaseEstimator, TransformerMixin):
    """
    Fast CSP implementation optimized for real-time processing.
    Based on the high-performance vortex implementation.
    """
    
    def __init__(self, n_components: int = 4):
        """
        Initialize Fast CSP.
        
        Args:
            n_components: Number of CSP components to keep
        """
        self.n_components = n_components
        self.filters_ = None
        self.mean_ = None
        self.std_ = None
        self.n_classes_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'FastCSP':
        """
        Fit Fast CSP to data.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            y: Labels (n_epochs,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.n_classes_ = np.unique(y)
        if len(self.n_classes_) < 2:
            raise ValueError("CSP requires at least 2 classes")
        
        # Calculate covariance matrices
        covs = self._calculate_covariances(X, y)
        
        # Calculate CSP filters
        self.filters_ = self._calculate_csp_filters(covs)
        
        # Transform data for normalization
        X_transformed = self._transform_data(X)
        
        # Calculate normalization parameters
        self.mean_ = np.mean(X_transformed, axis=0)
        self.std_ = np.std(X_transformed, axis=0)
        self.std_[self.std_ == 0] = 1
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using fitted Fast CSP.
        
        Args:
            X: Input data (n_epochs, n_channels, n_times)
            
        Returns:
            Transformed data (n_epochs, n_components)
        """
        X = np.asarray(X)
        X_transformed = self._transform_data(X)
        
        # Normalize
        X_normalized = (X_transformed - self.mean_) / self.std_
        
        return X_normalized
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Fit and transform data."""
        return self.fit(X, y).transform(X)
    
    def _calculate_covariances(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Calculate covariance matrices for each class."""
        n_epochs, n_channels, n_times = X.shape
        covs = []
        
        for class_label in self.n_classes_:
            class_mask = (y == class_label)
            class_data = X[class_mask]
            
            if len(class_data) == 0:
                continue
            
            # Calculate average covariance
            class_covs = []
            for epoch in class_data:
                epoch_2d = epoch.reshape(n_channels, n_times)
                cov = np.cov(epoch_2d)
                class_covs.append(cov)
            
            avg_cov = np.mean(class_covs, axis=0)
            covs.append(avg_cov)
        
        return np.array(covs)
    
    def _calculate_csp_filters(self, covs: np.ndarray) -> np.ndarray:
        """Calculate CSP filters using generalized eigenvalue decomposition."""
        n_classes, n_channels, _ = covs.shape
        
        if n_classes < 2:
            return np.eye(n_channels, min(self.n_components, n_channels))
        
        # Calculate composite covariance
        composite_cov = np.sum(covs, axis=0)
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = linalg.eigh(composite_cov)
        
        # Sort eigenvalues
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Whitening matrix
        whitening_matrix = np.dot(np.diag(1.0 / np.sqrt(eigenvalues)), eigenvectors.T)
        
        # Transform covariance matrices
        transformed_covs = []
        for cov in covs:
            transformed_cov = np.dot(whitening_matrix, np.dot(cov, whitening_matrix.T))
            transformed_covs.append(transformed_cov)
        
        # Calculate CSP filters
        all_filters = []
        
        for i in range(n_classes):
            for j in range(i + 1, n_classes):
                # Generalized eigenvalue problem
                eigenvalues, eigenvectors = linalg.eig(transformed_covs[i], 
                                                     transformed_covs[i] + transformed_covs[j])
                
                # Sort by eigenvalues
                idx = np.argsort(eigenvalues)[::-1]
                eigenvectors = eigenvectors[:, idx]
                
                # Select components
                n_comp = min(self.n_components // (n_classes * (n_classes - 1) // 2), 
                           len(eigenvalues))
                
                # Transform back to original space
                filters = np.dot(whitening_matrix.T, eigenvectors[:, :n_comp])
                all_filters.append(filters)
        
        # Combine all filters
        if all_filters:
            combined_filters = np.hstack(all_filters)
            n_total_components = min(self.n_components, combined_filters.shape[1])
            return combined_filters[:, :n_total_components]
        else:
            return np.eye(n_channels, min(self.n_components, n_channels))
    
    def _transform_data(self, X: np.ndarray) -> np.ndarray:
        """Transform data using CSP filters."""
        n_epochs, n_channels, n_times = X.shape
        n_components = self.filters_.shape[1]
        
        X_transformed = np.zeros((n_epochs, n_components))
        
        for epoch_idx in range(n_epochs):
            epoch_data = X[epoch_idx]  # (n_channels, n_times)
            
            # Apply CSP filters
            filtered_data = np.dot(self.filters_.T, epoch_data)  # (n_components, n_times)
            
            # Calculate variance (power) for each component
            variances = np.var(filtered_data, axis=1)
            
            # Log transform
            X_transformed[epoch_idx] = np.log(variances + 1e-10)
        
        return X_transformed



