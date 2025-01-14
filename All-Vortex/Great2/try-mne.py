import numpy as np
import mne
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import accuracy_score

# Dimensionality reduction class (CSP Example)
class CSP(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=4):
        self.n_components = n_components

    def fit(self, X, y):
        # Compute covariance matrices for each class
        self.classes_ = np.unique(y)
        covs = [np.cov(X[y == c].T) for c in self.classes_]
        composite_cov = sum(covs)

        # Eigen decomposition
        eigvals, eigvecs = np.linalg.eigh(covs[0] - covs[1])
        eigvecs = eigvecs[:, np.argsort(eigvals)[::-1]]
        self.filters_ = eigvecs[:, :self.n_components]
        return self

    def transform(self, X):
        return np.dot(X, self.filters_)

# Load EEG Data
def load_data(file_path):
    # Load EEG data using MNE (adapt for your dataset)
    raw = mne.io.read_raw_edf(file_path, preload=True)
    events = mne.find_events(raw)
    epochs = mne.Epochs(raw, events, event_id=None, preload=True)
    labels = epochs.events[:, -1]
    data = epochs.get_data().reshape(len(epochs), -1)  # Flatten each epoch
    return data, labels

# Preprocessing
def preprocess(data):
    # Bandpass filter (e.g., 1-40 Hz)
    return mne.filter.filter_data(data, sfreq=100, l_freq=1, h_freq=40)

# Train-Test Split
def split_data(data, labels):
    return train_test_split(data, labels, test_size=0.2, random_state=42)

# Main BCI pipeline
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
    print(f"Accuracy: {accuracy}")
    return accuracy

# Cross-validation
def cross_validate_pipeline(pipeline, data, labels):
    scores = cross_val_score(pipeline, data, labels, cv=5)
    print(f"Cross-validation scores: {scores}")
    print(f"Mean cross-validation accuracy: {scores.mean()}")
    return scores.mean()

# Main
if __name__ == "__main__":
    file_path = 'S001R01.edf'  # Replace with your dataset path
    data, labels = load_data(file_path)
    data = preprocess(data)
    X_train, X_test, y_train, y_test = split_data(data, labels)

    pipeline = create_pipeline()
    train_and_evaluate(pipeline, X_train, X_test, y_train, y_test)
    cross_validate_pipeline(pipeline, data, labels)
