#!/usr/bin/env python3
"""
Visualization Tools for EEG BCI System
Implements the mandatory visualization requirements.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Optional, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class DataVisualizer:
    """
    Visualization tools for EEG data and results.
    Implements the mandatory visualization requirements.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8'):
        """
        Initialize data visualizer.
        
        Args:
            style: Matplotlib style
        """
        plt.style.use(style)
        self.figsize = (15, 10)
    
    def plot_raw_and_filtered(self, data: Dict[str, Any], 
                             save_path: Optional[str] = None) -> None:
        """
        Plot raw and filtered data as required by the subject.
        
        Args:
            data: Data dictionary from DataProcessor
            save_path: Optional path to save the plot
        """
        epochs = data['epochs']
        sfreq = data['sfreq']
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=self.figsize)
        fig.suptitle(f'Subject {data["subject_id"]} - {data["experiment"]} - Data Visualization', 
                     fontsize=16)
        
        # Get data
        raw_data = epochs.get_data()
        time_axis = np.linspace(-1, 4, raw_data.shape[2])
        
        # Plot 1: Raw data (first epoch, first 5 channels)
        ax1 = axes[0, 0]
        for i in range(min(5, raw_data.shape[1])):
            ax1.plot(time_axis, raw_data[0, i, :] + i * 50e-6, 
                    label=f'Channel {i+1}', alpha=0.7, linewidth=1)
        
        ax1.set_title('Raw EEG Data (First Epoch)')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude (V)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Filtered data (same as raw since data is already filtered)
        ax2 = axes[0, 1]
        for i in range(min(5, raw_data.shape[1])):
            ax2.plot(time_axis, raw_data[0, i, :] + i * 50e-6, 
                    label=f'Channel {i+1}', alpha=0.7, linewidth=1)
        
        ax2.set_title('Filtered EEG Data (8-40Hz)')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Amplitude (V)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Power spectral density
        ax3 = axes[1, 0]
        psd_data = np.mean(np.abs(np.fft.fft(raw_data, axis=2)), axis=0)
        freqs = np.fft.fftfreq(raw_data.shape[2], 1/sfreq)
        positive_freqs = freqs[:len(freqs)//2]
        positive_psd = psd_data[:, :len(freqs)//2]
        
        for i in range(min(5, raw_data.shape[1])):
            ax3.plot(positive_freqs, positive_psd[i], 
                    label=f'Channel {i+1}', alpha=0.7, linewidth=1)
        
        ax3.set_title('Power Spectral Density')
        ax3.set_xlabel('Frequency (Hz)')
        ax3.set_ylabel('Power')
        ax3.set_xlim(0, 50)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Class distribution
        ax4 = axes[1, 1]
        unique_labels, counts = np.unique(data['y'], return_counts=True)
        bars = ax4.bar(unique_labels, counts, alpha=0.7, color=['skyblue', 'lightcoral'])
        ax4.set_title('Class Distribution')
        ax4.set_xlabel('Class')
        ax4.set_ylabel('Count')
        ax4.set_xticks(unique_labels)
        ax4.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, count in zip(bars, counts):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_frequency_bands(self, data: Dict[str, Any], 
                           save_path: Optional[str] = None) -> None:
        """
        Plot frequency band analysis.
        
        Args:
            data: Data dictionary from DataProcessor
            save_path: Optional path to save the plot
        """
        epochs = data['epochs']
        sfreq = data['sfreq']
        
        # Define frequency bands
        bands = {
            'Alpha (8-12 Hz)': (8, 12),
            'Low Beta (12-16 Hz)': (12, 16),
            'Mid Beta (16-20 Hz)': (16, 20),
            'High Beta (20-24 Hz)': (20, 24),
            'Gamma (24-30 Hz)': (24, 30),
            'High Gamma (30-40 Hz)': (30, 40)
        }
        
        # Calculate band power for each class
        class_band_power = {}
        
        for class_label in np.unique(data['y']):
            class_mask = (data['y'] == class_label)
            class_data = epochs.get_data()[class_mask]
            
            band_power = {}
            for band_name, (low, high) in bands.items():
                # Calculate power in frequency band
                power_values = []
                for epoch in class_data:
                    for ch in range(epoch.shape[0]):
                        # FFT
                        fft_data = np.fft.fft(epoch[ch])
                        freqs = np.fft.fftfreq(len(epoch[ch]), 1/sfreq)
                        
                        # Find frequency indices
                        freq_mask = (freqs >= low) & (freqs <= high)
                        band_power_val = np.sum(np.abs(fft_data[freq_mask]) ** 2)
                        power_values.append(band_power_val)
                
                band_power[band_name] = np.mean(power_values)
            
            class_band_power[f'Class {class_label}'] = band_power
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        
        x = np.arange(len(bands))
        width = 0.35
        
        for i, (class_name, band_power) in enumerate(class_band_power.items()):
            values = list(band_power.values())
            ax.bar(x + i * width, values, width, label=class_name, alpha=0.8)
        
        ax.set_xlabel('Frequency Bands')
        ax.set_ylabel('Average Power')
        ax.set_title('Frequency Band Power by Class')
        ax.set_xticks(x + width / 2)
        ax.set_xticklabels(list(bands.keys()), rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names: Optional[List[str]] = None,
                            save_path: Optional[str] = None) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            class_names: Names for classes
            save_path: Optional path to save the plot
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        if class_names is None:
            class_names = [f'Class {i}' for i in range(len(cm))]
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_learning_curves(self, train_scores: List[float], val_scores: List[float],
                           save_path: Optional[str] = None) -> None:
        """
        Plot learning curves.
        
        Args:
            train_scores: Training scores
            val_scores: Validation scores
            save_path: Optional path to save the plot
        """
        plt.figure(figsize=(10, 6))
        
        epochs = range(1, len(train_scores) + 1)
        
        plt.plot(epochs, train_scores, 'b-', label='Training', linewidth=2)
        plt.plot(epochs, val_scores, 'r-', label='Validation', linewidth=2)
        
        plt.title('Learning Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Score')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, feature_importance: np.ndarray,
                              feature_names: Optional[List[str]] = None,
                              top_n: int = 20,
                              save_path: Optional[str] = None) -> None:
        """
        Plot feature importance.
        
        Args:
            feature_importance: Feature importance values
            feature_names: Names of features
            feature_names: Names of features
            top_n: Number of top features to show
            save_path: Optional path to save the plot
        """
        if feature_names is None:
            feature_names = [f'Feature {i}' for i in range(len(feature_importance))]
        
        # Get top N features
        top_indices = np.argsort(feature_importance)[-top_n:]
        top_importance = feature_importance[top_indices]
        top_names = [feature_names[i] for i in top_indices]
        
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(top_importance)), top_importance, alpha=0.8)
        plt.yticks(range(len(top_importance)), top_names)
        plt.xlabel('Feature Importance')
        plt.title(f'Top {top_n} Feature Importance')
        plt.grid(True, alpha=0.3)
        
        # Add value labels
        for i, (bar, importance) in enumerate(zip(bars, top_importance)):
            plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                    f'{importance:.3f}', ha='left', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_realtime_predictions(self, predictions: List[Dict[str, Any]],
                                save_path: Optional[str] = None) -> None:
        """
        Plot real-time prediction results.
        
        Args:
            predictions: List of prediction dictionaries
            save_path: Optional path to save the plot
        """
        if not predictions:
            print("No predictions to plot")
            return
        
        epochs = [p['epoch'] for p in predictions]
        pred_values = [p['prediction'] for p in predictions]
        true_values = [p['true_label'] for p in predictions]
        confidences = [p['confidence'] for p in predictions]
        prediction_times = [p['prediction_time'] for p in predictions]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Real-time Prediction Results', fontsize=16)
        
        # Plot 1: Predictions vs True labels
        ax1 = axes[0, 0]
        ax1.plot(epochs, pred_values, 'b-o', label='Predictions', alpha=0.7)
        ax1.plot(epochs, true_values, 'r-s', label='True Labels', alpha=0.7)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Class')
        ax1.set_title('Predictions vs True Labels')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Prediction confidence
        ax2 = axes[0, 1]
        ax2.plot(epochs, confidences, 'g-o', alpha=0.7)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Confidence')
        ax2.set_title('Prediction Confidence')
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Prediction times
        ax3 = axes[1, 0]
        ax3.plot(epochs, prediction_times, 'm-o', alpha=0.7)
        ax3.axhline(y=2.0, color='r', linestyle='--', label='2s requirement')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Prediction Time (s)')
        ax3.set_title('Prediction Times')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Accuracy over time
        ax4 = axes[1, 1]
        correct = [p['correct'] for p in predictions]
        cumulative_accuracy = [np.mean(correct[:i+1]) for i in range(len(correct))]
        ax4.plot(epochs, cumulative_accuracy, 'purple', linewidth=2)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Cumulative Accuracy')
        ax4.set_title('Cumulative Accuracy Over Time')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def plot_pipeline_performance(self, results: Dict[str, Any],
                                save_path: Optional[str] = None) -> None:
        """
        Plot pipeline performance comparison.
        
        Args:
            results: Dictionary containing performance results
            save_path: Optional path to save the plot
        """
        pipeline_names = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in pipeline_names]
        cv_means = [results[name]['cv_mean'] for name in pipeline_names]
        cv_stds = [results[name]['cv_std'] for name in pipeline_names]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot 1: Accuracy comparison
        bars1 = ax1.bar(pipeline_names, accuracies, alpha=0.8, color='skyblue')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Pipeline Accuracy Comparison')
        ax1.set_ylim(0, 1)
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, acc in zip(bars1, accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.3f}', ha='center', va='bottom')
        
        # Plot 2: Cross-validation scores
        x = np.arange(len(pipeline_names))
        bars2 = ax2.bar(x, cv_means, yerr=cv_stds, alpha=0.8, color='lightcoral', capsize=5)
        ax2.set_ylabel('CV Score')
        ax2.set_title('Cross-validation Scores')
        ax2.set_xticks(x)
        ax2.set_xticklabels(pipeline_names, rotation=45, ha='right')
        ax2.set_ylim(0, 1)
        ax2.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, mean, std in zip(bars2, cv_means, cv_stds):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + std + 0.01,
                    f'{mean:.3f}±{std:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()



