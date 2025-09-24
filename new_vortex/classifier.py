#!/usr/bin/env python3
"""
Classification Algorithms for EEG BCI System
Implements custom classifiers and integrates with sklearn.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from typing import Optional, Union, List, Dict, Any
import warnings
warnings.filterwarnings('ignore')

class CustomNeuralNetwork(BaseEstimator, ClassifierMixin):
    """
    Custom neural network classifier implemented from scratch.
    Implements bonus requirement for custom classifier.
    """
    
    def __init__(self, hidden_sizes: List[int] = [64, 32], 
                 learning_rate: float = 0.001, 
                 max_epochs: int = 1000,
                 batch_size: int = 32,
                 random_state: Optional[int] = None):
        """
        Initialize custom neural network.
        
        Args:
            hidden_sizes: List of hidden layer sizes
            learning_rate: Learning rate for optimization
            max_epochs: Maximum number of training epochs
            batch_size: Batch size for training
            random_state: Random state for reproducibility
        """
        self.hidden_sizes = hidden_sizes
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.random_state = random_state
        
        self.weights_ = None
        self.biases_ = None
        self.n_features_in_ = None
        self.classes_ = None
        self.n_classes_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'CustomNeuralNetwork':
        """
        Fit the neural network to data.
        
        Args:
            X: Input data (n_samples, n_features)
            y: Labels (n_samples,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.n_features_in_ = X.shape[1]
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        # Initialize weights and biases
        self._initialize_weights()
        
        # Convert labels to one-hot encoding
        y_onehot = self._to_onehot(y)
        
        # Train the network
        self._train(X, y_onehot)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Predicted class labels
        """
        X = np.asarray(X)
        probabilities = self.predict_proba(X)
        predictions = np.argmax(probabilities, axis=1)
        return self.classes_[predictions]
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        X = np.asarray(X)
        n_samples = X.shape[0]
        
        # Forward pass
        activations = self._forward_pass(X)
        
        # Softmax for output layer
        output = self._softmax(activations[-1])
        
        return output
    
    def _initialize_weights(self) -> None:
        """Initialize weights and biases."""
        if self.random_state is not None:
            np.random.seed(self.random_state)
        
        # Create layer sizes
        layer_sizes = [self.n_features_in_] + self.hidden_sizes + [self.n_classes_]
        
        self.weights_ = []
        self.biases_ = []
        
        for i in range(len(layer_sizes) - 1):
            # Xavier initialization
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            
            weight = np.random.uniform(-limit, limit, (fan_in, fan_out))
            bias = np.zeros(fan_out)
            
            self.weights_.append(weight)
            self.biases_.append(bias)
    
    def _to_onehot(self, y: np.ndarray) -> np.ndarray:
        """Convert labels to one-hot encoding."""
        y_onehot = np.zeros((len(y), self.n_classes_))
        for i, label in enumerate(y):
            class_idx = np.where(self.classes_ == label)[0][0]
            y_onehot[i, class_idx] = 1
        return y_onehot
    
    def _forward_pass(self, X: np.ndarray) -> List[np.ndarray]:
        """Forward pass through the network."""
        activations = [X]
        
        for i in range(len(self.weights_)):
            # Linear transformation
            z = np.dot(activations[-1], self.weights_[i]) + self.biases_[i]
            
            # Activation function
            if i < len(self.weights_) - 1:  # Hidden layers
                a = self._relu(z)
            else:  # Output layer
                a = z  # No activation for output layer (softmax applied later)
            
            activations.append(a)
        
        return activations
    
    def _backward_pass(self, X: np.ndarray, y: np.ndarray, activations: List[np.ndarray]) -> List[np.ndarray]:
        """Backward pass to calculate gradients."""
        n_samples = X.shape[0]
        
        # Calculate output layer gradients
        output = activations[-1]
        output_grad = (output - y) / n_samples
        
        gradients_w = []
        gradients_b = []
        
        # Backpropagate through layers
        current_grad = output_grad
        
        for i in range(len(self.weights_) - 1, -1, -1):
            # Calculate weight gradients
            grad_w = np.dot(activations[i].T, current_grad)
            gradients_w.insert(0, grad_w)
            
            # Calculate bias gradients
            grad_b = np.sum(current_grad, axis=0)
            gradients_b.insert(0, grad_b)
            
            # Calculate activation gradients for previous layer
            if i > 0:
                current_grad = np.dot(current_grad, self.weights_[i].T)
                # Apply ReLU derivative
                current_grad = current_grad * (activations[i] > 0)
        
        return gradients_w, gradients_b
    
    def _train(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train the neural network."""
        n_samples = X.shape[0]
        
        for epoch in range(self.max_epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            for i in range(0, n_samples, self.batch_size):
                batch_X = X_shuffled[i:i + self.batch_size]
                batch_y = y_shuffled[i:i + self.batch_size]
                
                # Forward pass
                activations = self._forward_pass(batch_X)
                
                # Calculate loss
                loss = self._calculate_loss(activations[-1], batch_y)
                
                # Backward pass
                gradients_w, gradients_b = self._backward_pass(batch_X, batch_y, activations)
                
                # Update weights and biases
                for i in range(len(self.weights_)):
                    self.weights_[i] -= self.learning_rate * gradients_w[i]
                    self.biases_[i] -= self.learning_rate * gradients_b[i]
    
    def _calculate_loss(self, output: np.ndarray, y: np.ndarray) -> float:
        """Calculate cross-entropy loss."""
        # Apply softmax
        output_softmax = self._softmax(output)
        
        # Calculate cross-entropy loss
        loss = -np.mean(np.sum(y * np.log(output_softmax + 1e-10), axis=1))
        return loss
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Apply softmax function."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        """Apply ReLU activation function."""
        return np.maximum(0, x)

class EnsembleClassifier(BaseEstimator, ClassifierMixin):
    """
    Ensemble classifier combining multiple algorithms.
    Implements bonus requirement for advanced classification.
    """
    
    def __init__(self, classifiers: Optional[List[BaseEstimator]] = None, 
                 voting: str = 'soft'):
        """
        Initialize ensemble classifier.
        
        Args:
            classifiers: List of classifiers to ensemble
            voting: Voting strategy ('soft' or 'hard')
        """
        self.classifiers = classifiers
        self.voting = voting
        self.classes_ = None
        self.n_classes_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'EnsembleClassifier':
        """
        Fit all classifiers in the ensemble.
        
        Args:
            X: Input data (n_samples, n_features)
            y: Labels (n_samples,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        if self.classifiers is None:
            # Default ensemble
            self.classifiers = [
                RandomForestClassifier(n_estimators=100, random_state=42),
                SVC(probability=True, random_state=42),
                LogisticRegression(random_state=42),
                LinearDiscriminantAnalysis(),
                CustomNeuralNetwork(random_state=42)
            ]
        
        # Fit all classifiers
        for classifier in self.classifiers:
            classifier.fit(X, y)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels using ensemble voting.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Predicted class labels
        """
        X = np.asarray(X)
        probabilities = self.predict_proba(X)
        predictions = np.argmax(probabilities, axis=1)
        return self.classes_[predictions]
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities using ensemble voting.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        X = np.asarray(X)
        n_samples = X.shape[0]
        
        # Get predictions from all classifiers
        all_probabilities = []
        
        for classifier in self.classifiers:
            if hasattr(classifier, 'predict_proba'):
                proba = classifier.predict_proba(X)
            else:
                # Convert predictions to probabilities
                predictions = classifier.predict(X)
                proba = np.zeros((n_samples, self.n_classes_))
                for i, pred in enumerate(predictions):
                    class_idx = np.where(self.classes_ == pred)[0][0]
                    proba[i, class_idx] = 1.0
            
            all_probabilities.append(proba)
        
        # Average probabilities
        ensemble_proba = np.mean(all_probabilities, axis=0)
        
        return ensemble_proba

class AdaptiveClassifier(BaseEstimator, ClassifierMixin):
    """
    Adaptive classifier that adjusts to data characteristics.
    Implements bonus requirement for advanced classification.
    """
    
    def __init__(self, base_classifiers: Optional[List[BaseEstimator]] = None):
        """
        Initialize adaptive classifier.
        
        Args:
            base_classifiers: List of base classifiers
        """
        self.base_classifiers = base_classifiers
        self.classes_ = None
        self.n_classes_ = None
        self.best_classifier_ = None
        self.classifier_scores_ = None
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'AdaptiveClassifier':
        """
        Fit the adaptive classifier.
        
        Args:
            X: Input data (n_samples, n_features)
            y: Labels (n_samples,)
            
        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y)
        
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        
        if self.base_classifiers is None:
            # Default classifiers
            self.base_classifiers = [
                RandomForestClassifier(n_estimators=100, random_state=42),
                SVC(probability=True, random_state=42),
                LogisticRegression(random_state=42),
                LinearDiscriminantAnalysis(),
                CustomNeuralNetwork(random_state=42)
            ]
        
        # Evaluate each classifier using cross-validation
        from sklearn.model_selection import cross_val_score
        
        self.classifier_scores_ = []
        for classifier in self.base_classifiers:
            scores = cross_val_score(classifier, X, y, cv=5, scoring='accuracy')
            self.classifier_scores_.append(np.mean(scores))
        
        # Select best classifier
        best_idx = np.argmax(self.classifier_scores_)
        self.best_classifier_ = self.base_classifiers[best_idx]
        
        # Fit the best classifier
        self.best_classifier_.fit(X, y)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the best classifier.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Predicted class labels
        """
        return self.best_classifier_.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities using the best classifier.
        
        Args:
            X: Input data (n_samples, n_features)
            
        Returns:
            Class probabilities (n_samples, n_classes)
        """
        if hasattr(self.best_classifier_, 'predict_proba'):
            return self.best_classifier_.predict_proba(X)
        else:
            # Convert predictions to probabilities
            predictions = self.best_classifier_.predict(X)
            n_samples = X.shape[0]
            proba = np.zeros((n_samples, self.n_classes_))
            for i, pred in enumerate(predictions):
                class_idx = np.where(self.classes_ == pred)[0][0]
                proba[i, class_idx] = 1.0
            return proba

def get_classifier(classifier_name: str, **kwargs) -> BaseEstimator:
    """
    Get a classifier by name.
    
    Args:
        classifier_name: Name of the classifier
        **kwargs: Additional arguments for the classifier
        
    Returns:
        Classifier instance
    """
    classifiers = {
        'random_forest': RandomForestClassifier,
        'svm': SVC,
        'logistic_regression': LogisticRegression,
        'lda': LinearDiscriminantAnalysis,
        'mlp': MLPClassifier,
        'custom_nn': CustomNeuralNetwork,
        'ensemble': EnsembleClassifier,
        'adaptive': AdaptiveClassifier
    }
    
    if classifier_name not in classifiers:
        raise ValueError(f"Unknown classifier: {classifier_name}")
    
    return classifiers[classifier_name](**kwargs)



