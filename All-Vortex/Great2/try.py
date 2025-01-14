import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from scipy.signal import butter, lfilter

# CSP Implementation
class CSP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=4):
        self.n_components = n_components

    def fit(self, X, y):
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("CSP requires exactly two classes.")

        covs = []
        for cls in classes:
            class_data = X[y == cls]
            cov = np.mean([np.cov(epoch, rowvar=False) for epoch in class_data], axis=0)
            covs.append(cov)

        # Solve the generalized eigenvalue problem
        composite_cov = covs[0] + covs[1]
        eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(composite_cov).dot(covs[0]))

        # Sort eigenvalues and eigenvectors
        idx = np.argsort(eigvals)[::-1]
        self.filters_ = eigvecs[:, idx[:self.n_components]]
        return self

    def transform(self, X):
        return np.array([epoch.dot(self.filters_) for epoch in X])

# PCA Implementation
class PCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y=None):
        # Center the data
        self.mean_ = np.mean(X, axis=0)
        X_centered = X - self.mean_

        # Compute covariance matrix
        cov_matrix = np.cov(X_centered, rowvar=False)

        # Eigen decomposition
        eigvals, eigvecs = np.linalg.eigh(cov_matrix)

        # Sort eigenvalues and eigenvectors
        idx = np.argsort(eigvals)[::-1]
        self.components_ = eigvecs[:, idx[:self.n_components]]
        return self

    def transform(self, X):
        X_centered = X - self.mean_
        return np.dot(X_centered, self.components_)

# Bandpass filter
def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    return lfilter(b, a, data, axis=1)

# Simulated EEG Dataset (for demonstration)
def generate_eeg_data(samples=200, channels=8, time_points=250, classes=2):
    np.random.seed(42)
    X = np.random.randn(samples, time_points, channels)  # Simulate EEG data
    y = np.random.choice(classes, size=samples)  # Random binary labels
    return X, y

# Train-Test Split
def split_data(data, labels):
    return train_test_split(data, labels, test_size=0.2, random_state=42)

# Main BCI Pipeline
def create_pipeline():
    return Pipeline([
        ('csp', CSP(n_components=4)),
        ('pca', PCA(n_components=2)),
        ('clf', LogisticRegression(max_iter=1000))
    ])

# Train and Evaluate
def train_and_evaluate(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2f}")
    return accuracy

# Cross-validation
def cross_validate_pipeline(pipeline, data, labels):
    scores = cross_val_score(pipeline, data, labels, cv=5)
    print(f"Cross-validation scores: {scores}")
    print(f"Mean cross-validation accuracy: {scores.mean():.2f}")
    return scores.mean()

# Main
if __name__ == "__main__":
    # Simulate data
    X, y = generate_eeg_data()
    X_filtered = bandpass_filter(X, lowcut=1, highcut=40, fs=250)

    # Flatten spatial and temporal dimensions for PCA
    X_flat = X_filtered.reshape(X_filtered.shape[0], -1)

    # Split data
    X_train, X_test, y_train, y_test = split_data(X_flat, y)

    # Create pipeline
    pipeline = create_pipeline()

    # Train and evaluate
    train_and_evaluate(pipeline, X_train, X_test, y_train, y_test)
    cross_validate_pipeline(pipeline, X_flat, y)
