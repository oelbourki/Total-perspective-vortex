#!/usr/bin/env python3
"""
Multi-Dataset Support for EEG BCI System
Implements bonus requirement for processing multiple datasets.
"""

import numpy as np
import mne
from mne.datasets import eegbci, sample
from mne.io import read_raw_fif
from typing import Dict, List, Optional, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

from data_processor import DataProcessor
from pipeline import BCI_Pipeline

class MultiDatasetProcessor:
    """
    Processor for multiple EEG datasets.
    Implements bonus requirement for multi-dataset support.
    """
    
    def __init__(self):
        """Initialize multi-dataset processor."""
        self.datasets = {}
        self.processed_data = {}
    
    def load_eegbci_dataset(self, subject_ids: List[int], 
                           experiment: str = "imagery_vs_action__feets") -> Dict[int, Dict]:
        """
        Load EEGBCI dataset.
        
        Args:
            subject_ids: List of subject IDs
            experiment: Experiment type
            
        Returns:
            Dictionary mapping subject_id to data
        """
        print("Loading EEGBCI dataset...")
        
        processor = DataProcessor()
        data_dict = {}
        
        for subject_id in subject_ids:
            try:
                data = processor.load_subject(subject_id, experiment)
                data_dict[subject_id] = data
                print(f"Loaded subject {subject_id}")
            except Exception as e:
                print(f"Error loading subject {subject_id}: {e}")
                continue
        
        self.datasets['eegbci'] = data_dict
        return data_dict
    
    def load_sample_dataset(self) -> Dict[str, Any]:
        """
        Load MNE sample dataset.
        
        Returns:
            Sample dataset data
        """
        print("Loading MNE sample dataset...")
        
        try:
            # Load sample data
            data_path = sample.data_path()
            raw_fname = data_path + '/MEG/sample/sample_audvis_raw.fif'
            raw = read_raw_fif(raw_fname, preload=True)
            
            # Create mock motor imagery task
            # This is a simplified example - in practice, you'd need proper task data
            events = mne.find_events(raw, stim_channel='STI 014')
            
            # Create epochs
            event_id = {'left': 1, 'right': 2}
            epochs = mne.Epochs(raw, events, event_id, tmin=-0.2, tmax=0.5, 
                              preload=True, baseline=(None, 0))
            
            # Convert to numpy arrays
            X = epochs.get_data()
            y = epochs.events[:, -1] - 1  # Convert to 0-based indexing
            
            data = {
                'X': X,
                'y': y,
                'sfreq': raw.info['sfreq'],
                'ch_names': raw.ch_names,
                'epochs': epochs,
                'experiment': 'sample_auditory_visual',
                'subject_id': 'sample'
            }
            
            self.datasets['sample'] = {'sample': data}
            print("Loaded sample dataset")
            
            return {'sample': data}
            
        except Exception as e:
            print(f"Error loading sample dataset: {e}")
            return {}
    
    def load_synthetic_dataset(self, n_subjects: int = 5, 
                              n_epochs_per_subject: int = 100,
                              n_channels: int = 64,
                              n_times: int = 801) -> Dict[int, Dict]:
        """
        Load synthetic dataset for testing.
        
        Args:
            n_subjects: Number of subjects
            n_epochs_per_subject: Number of epochs per subject
            n_channels: Number of channels
            n_times: Number of time points
            
        Returns:
            Dictionary mapping subject_id to data
        """
        print(f"Generating synthetic dataset with {n_subjects} subjects...")
        
        data_dict = {}
        
        for subject_id in range(1, n_subjects + 1):
            # Generate synthetic EEG data
            X = np.random.randn(n_epochs_per_subject, n_channels, n_times)
            
            # Add some structure to make it more realistic
            # Add class-specific patterns
            n_classes = 2
            y = np.random.randint(0, n_classes, n_epochs_per_subject)
            
            # Add class-specific patterns
            for i, class_label in enumerate(y):
                if class_label == 0:
                    # Add alpha rhythm (8-12 Hz) to some channels
                    alpha_channels = np.random.choice(n_channels, size=10, replace=False)
                    for ch in alpha_channels:
                        t = np.linspace(0, 4, n_times)
                        alpha_signal = 0.5 * np.sin(2 * np.pi * 10 * t)
                        X[i, ch, :] += alpha_signal
                else:
                    # Add beta rhythm (13-30 Hz) to some channels
                    beta_channels = np.random.choice(n_channels, size=10, replace=False)
                    for ch in beta_channels:
                        t = np.linspace(0, 4, n_times)
                        beta_signal = 0.3 * np.sin(2 * np.pi * 20 * t)
                        X[i, ch, :] += beta_signal
            
            # Add noise
            X += 0.1 * np.random.randn(*X.shape)
            
            data = {
                'X': X,
                'y': y,
                'sfreq': 160.0,
                'ch_names': [f'EEG{i:03d}' for i in range(n_channels)],
                'experiment': 'synthetic_motor_imagery',
                'subject_id': subject_id
            }
            
            data_dict[subject_id] = data
            print(f"Generated synthetic data for subject {subject_id}")
        
        self.datasets['synthetic'] = data_dict
        return data_dict
    
    def evaluate_on_dataset(self, dataset_name: str, 
                           pipeline_config: Dict[str, Any],
                           subject_ids: Optional[List[int]] = None) -> Dict[str, Any]:
        """
        Evaluate pipeline on a specific dataset.
        
        Args:
            dataset_name: Name of the dataset
            pipeline_config: Pipeline configuration
            subject_ids: List of subject IDs to evaluate
            
        Returns:
            Evaluation results
        """
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset {dataset_name} not found")
        
        dataset = self.datasets[dataset_name]
        
        if subject_ids is None:
            subject_ids = list(dataset.keys())
        
        results = {
            'dataset_name': dataset_name,
            'pipeline_config': pipeline_config,
            'subject_results': {},
            'overall_accuracy': 0.0,
            'mean_accuracy': 0.0,
            'std_accuracy': 0.0
        }
        
        all_scores = []
        
        for subject_id in subject_ids:
            if subject_id not in dataset:
                print(f"Subject {subject_id} not found in dataset {dataset_name}")
                continue
            
            try:
                print(f"Evaluating subject {subject_id} on dataset {dataset_name}...")
                
                data = dataset[subject_id]
                
                # Create pipeline
                pipeline = BCI_Pipeline(**pipeline_config)
                
                # Train and evaluate
                pipeline.fit(data['X'], data['y'])
                accuracy = pipeline.score(data['X'], data['y'])
                
                results['subject_results'][subject_id] = accuracy
                all_scores.append(accuracy)
                
                print(f"Subject {subject_id} accuracy: {accuracy:.4f}")
                
            except Exception as e:
                print(f"Error evaluating subject {subject_id}: {e}")
                continue
        
        if all_scores:
            results['overall_accuracy'] = np.mean(all_scores)
            results['mean_accuracy'] = np.mean(all_scores)
            results['std_accuracy'] = np.std(all_scores)
        
        return results
    
    def compare_datasets(self, pipeline_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compare pipeline performance across datasets.
        
        Args:
            pipeline_config: Pipeline configuration
            
        Returns:
            Comparison results
        """
        print("Comparing datasets...")
        
        results = {}
        
        for dataset_name in self.datasets:
            print(f"\nEvaluating on {dataset_name} dataset...")
            
            try:
                dataset_results = self.evaluate_on_dataset(dataset_name, pipeline_config)
                results[dataset_name] = dataset_results
                
            except Exception as e:
                print(f"Error evaluating {dataset_name}: {e}")
                results[dataset_name] = {'error': str(e)}
        
        # Print comparison
        print("\n" + "="*80)
        print("DATASET COMPARISON RESULTS")
        print("="*80)
        
        print(f"{'Dataset':<20} {'Mean Accuracy':<15} {'Std Accuracy':<15} {'Subjects':<10}")
        print("-" * 80)
        
        for dataset_name, result in results.items():
            if 'error' in result:
                print(f"{dataset_name:<20} {'ERROR':<15} {'ERROR':<15} {'ERROR':<10}")
            else:
                mean_acc = result['mean_accuracy']
                std_acc = result['std_accuracy']
                n_subjects = len(result['subject_results'])
                print(f"{dataset_name:<20} {mean_acc:<15.4f} {std_acc:<15.4f} {n_subjects:<10}")
        
        return results
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """
        Get information about loaded datasets.
        
        Returns:
            Dataset information
        """
        info = {}
        
        for dataset_name, dataset in self.datasets.items():
            info[dataset_name] = {
                'n_subjects': len(dataset),
                'subject_ids': list(dataset.keys()),
                'experiment_types': list(set(data.get('experiment', 'unknown') 
                                           for data in dataset.values())),
                'data_shapes': {subject_id: data['X'].shape 
                               for subject_id, data in dataset.items()}
            }
        
        return info
    
    def save_dataset(self, dataset_name: str, filepath: str) -> None:
        """
        Save dataset to file.
        
        Args:
            dataset_name: Name of the dataset
            filepath: Path to save the dataset
        """
        if dataset_name not in self.datasets:
            raise ValueError(f"Dataset {dataset_name} not found")
        
        import pickle
        
        with open(filepath, 'wb') as f:
            pickle.dump(self.datasets[dataset_name], f)
        
        print(f"Dataset {dataset_name} saved to {filepath}")
    
    def load_dataset(self, dataset_name: str, filepath: str) -> None:
        """
        Load dataset from file.
        
        Args:
            dataset_name: Name for the dataset
            filepath: Path to load the dataset from
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            self.datasets[dataset_name] = pickle.load(f)
        
        print(f"Dataset {dataset_name} loaded from {filepath}")

def benchmark_across_datasets():
    """
    Benchmark the BCI system across multiple datasets.
    """
    print("Starting multi-dataset benchmark...")
    
    # Initialize multi-dataset processor
    processor = MultiDatasetProcessor()
    
    # Load datasets
    print("Loading datasets...")
    
    # Load EEGBCI dataset (first 5 subjects)
    eegbci_data = processor.load_eegbci_dataset(list(range(1, 6)))
    
    # Load sample dataset
    sample_data = processor.load_sample_dataset()
    
    # Load synthetic dataset
    synthetic_data = processor.load_synthetic_dataset(n_subjects=5)
    
    # Define pipeline configurations to test
    pipeline_configs = {
        'csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        },
        'fast_csp_rf': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'fast_csp',
            'classifier': 'random_forest',
            'n_components': 4,
            'sfreq': 160.0
        },
        'pca_lda': {
            'feature_extractor': 'bandpower',
            'dimensionality_reducer': 'pca',
            'classifier': 'lda',
            'n_components': 4,
            'sfreq': 160.0
        }
    }
    
    # Test each pipeline configuration
    all_results = {}
    
    for config_name, config in pipeline_configs.items():
        print(f"\n{'='*60}")
        print(f"TESTING CONFIGURATION: {config_name}")
        print(f"{'='*60}")
        
        results = processor.compare_datasets(config)
        all_results[config_name] = results
    
    # Print final comparison
    print("\n" + "="*80)
    print("FINAL MULTI-DATASET BENCHMARK RESULTS")
    print("="*80)
    
    for config_name, config_results in all_results.items():
        print(f"\n{config_name}:")
        print("-" * 40)
        
        for dataset_name, dataset_result in config_results.items():
            if 'error' in dataset_result:
                print(f"  {dataset_name}: ERROR - {dataset_result['error']}")
            else:
                mean_acc = dataset_result['mean_accuracy']
                std_acc = dataset_result['std_accuracy']
                print(f"  {dataset_name}: {mean_acc:.4f} ± {std_acc:.4f}")
    
    return all_results

if __name__ == "__main__":
    benchmark_across_datasets()
