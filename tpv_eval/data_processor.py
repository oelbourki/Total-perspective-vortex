#!/usr/bin/env python3
"""
Data Processor for EEG BCI System
Handles data loading, preprocessing, and visualization for the Total Perspective Vortex project.
"""

import numpy as np
import matplotlib.pyplot as plt
import mne
from mne.io import concatenate_raws
from mne.io.edf import read_raw_edf
from mne.datasets import eegbci
from mne import events_from_annotations, pick_types
from mne.channels import make_standard_montage
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class DataProcessor:
    """
    Handles EEG data loading, preprocessing, and visualization.
    Implements all mandatory preprocessing requirements.
    """
    
    def __init__(self, data_path: str = "../data/"):
        """
        Initialize the data processor.
        
        Args:
            data_path: Path to the data directory
        """
        self.data_path = data_path
        self.sfreq = None
        self.ch_names = None
        
        # Experiment configurations (six official EEGBCI-derived experiments)
        self.experiments = {
            "left_vs_right__action": ['do/left', 'do/right'],
            "left_vs_right__imagery": ['imagine/left', 'imagine/right'],
            "hands_vs_feet__action": ['do/hands', 'do/feet'],
            "hands_vs_feet__imagery": ['imagine/hands', 'imagine/feet'],
            "imagery_vs_action__hands": ['do/hands', 'imagine/hands'],
            "imagery_vs_action__feet": ['do/feet', 'imagine/feet'],
        }
        
    def load_subject(self, subject_id: int, experiment: str = "imagery_vs_action__feet") -> Dict:
        """
        Load and preprocess data for a specific subject and experiment.
        
        Args:
            subject_id: Subject ID (1-109)
            experiment: Experiment type
            
        Returns:
            Dictionary containing X (data), y (labels), and metadata
        """
        print(f"Loading subject {subject_id}, experiment: {experiment}")
        
        # Load raw data
        raw = self._load_raw_data(subject_id)
        
        # Preprocess data
        raw_processed = self._preprocess_data(raw)
        
        # Extract epochs
        try:
            epochs, labels = self._extract_epochs(raw_processed, experiment)
        except Exception as e:
            print(f"Error in _extract_epochs: {e}")
            import traceback
            traceback.print_exc()
            raise
        
        # Convert to numpy arrays
        X = epochs.get_data()
        y = np.array(labels)
        
        # Store metadata
        self.sfreq = raw.info['sfreq']
        self.ch_names = raw.ch_names
        
        return {
            'X': X,
            'y': y,
            'sfreq': self.sfreq,
            'ch_names': self.ch_names,
            'epochs': epochs,
            'experiment': experiment,
            'subject_id': subject_id
        }
    
    def _load_raw_data(self, subject_id: int) -> mne.io.Raw:
        """
        Load raw EEG data for a subject.
        
        Args:
            subject_id: Subject ID
            
        Returns:
            Concatenated raw data
        """
        raw_files = []
        
        # Load all relevant runs (3-14) and map annotations per run
        all_runs = list(range(3, 15))
        for run in all_runs:
            try:
                # Prefer locally cached file if present; avoid re-downloading
                local_file = (
                    Path(self.data_path)
                    / "MNE-eegbci-data/files/eegmmidb/1.0.0"
                    / f"S{subject_id:03d}"
                    / f"S{subject_id:03d}R{run:02d}.edf"
                )
                if local_file.exists():
                    raws = [read_raw_edf(str(local_file), preload=True, stim_channel='auto')]
                else:
                    raw_paths = eegbci.load_data(subject_id, run, self.data_path, update_path=True)
                    raws = [read_raw_edf(p, preload=True, stim_channel='auto') for p in raw_paths]
                raw = concatenate_raws(raws)
                # Base events from T-codes
                events, _ = mne.events_from_annotations(raw, event_id=dict(T0=1, T1=2, T2=3))
                # Human-readable mapping by run
                if run == 3:
                    mapping = {1: 'rest', 2: 'do/left'}
                elif run == 4:
                    mapping = {1: 'rest', 3: 'do/right'}
                elif run == 5:
                    mapping = {1: 'rest', 2: 'do/hands'}
                elif run == 6:
                    mapping = {1: 'rest', 3: 'do/feet'}
                elif run in (7, 11):
                    mapping = {1: 'rest', 2: 'imagine/left'}
                elif run in (8, 12):
                    mapping = {1: 'rest', 3: 'imagine/right'}
                elif run in (9, 13):
                    mapping = {1: 'rest', 2: 'imagine/hands'}
                elif run in (10, 14):
                    mapping = {1: 'rest', 3: 'imagine/feet'}
                else:
                    mapping = {1: 'rest', 2: 'T1', 3: 'T2'}
                annot = mne.annotations_from_events(
                    events=events, event_desc=mapping, sfreq=raw.info['sfreq'], orig_time=raw.info['meas_date']
                )
                raw.set_annotations(annot)
                raw_files.append(raw)
            except Exception as e:
                print(f"Warning: Could not load data for subject {subject_id}, run {run}: {e}")
                continue
        
        if not raw_files:
            raise ValueError(f"No data could be loaded for subject {subject_id}")
        
        return concatenate_raws(raw_files)
    
    def _preprocess_data(self, raw: mne.io.Raw) -> mne.io.Raw:
        """
        Preprocess raw EEG data.
        
        Args:
            raw: Raw EEG data
            
        Returns:
            Preprocessed raw data
        """
        # Standardize channel names
        eegbci.standardize(raw)
        
        # Set montage
        montage = make_standard_montage("biosemi64")
        raw.set_montage(montage, on_missing='ignore')
        
        # Filter data (8-40Hz for motor imagery)
        raw.filter(8, 40, fir_design='firwin', skip_by_annotation='edge')
        
        return raw
    
    def _extract_epochs(self, raw: mne.io.Raw, experiment: str) -> Tuple[mne.Epochs, List[int]]:
        """
        Extract epochs from preprocessed data.
        
        Args:
            raw: Preprocessed raw data
            experiment: Experiment type
            
        Returns:
            Epochs and labels
        """
        # Get events and event IDs
        events, event_ids = events_from_annotations(raw)
        
        # Pick EEG channels
        picks = pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
        
        # Create epochs (-1 to 4 seconds, no baseline correction)
        epochs = mne.Epochs(raw, events, event_ids, tmin=-1.0, tmax=4.0, 
                           proj=True, picks=picks, baseline=None, preload=True)
        
        # Select epochs for the experiment
        selected_epochs = epochs[self.experiments[experiment]]
        
        # Get labels (convert to 0-based indexing)
        labels = selected_epochs.events[:, -1] - 1
        
        return selected_epochs, labels.tolist()
    
    def visualize_data(self, data: Dict, save_path: Optional[str] = None) -> None:
        """
        Visualize raw and filtered data as required by the subject.
        
        Args:
            data: Data dictionary from load_subject
            save_path: Optional path to save plots
        """
        epochs = data['epochs']
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Subject {data["subject_id"]} - {data["experiment"]} - Data Visualization', 
                     fontsize=16)
        
        # Plot 1: Raw data (first 10 seconds)
        ax1 = axes[0, 0]
        raw_data = epochs.get_data()
        time_axis = np.linspace(-1, 4, raw_data.shape[2])
        
        # Plot first few channels
        for i in range(min(5, raw_data.shape[1])):
            ax1.plot(time_axis, raw_data[0, i, :] + i * 50e-6, 
                    label=f'Channel {i+1}', alpha=0.7)
        
        ax1.set_title('Raw EEG Data (First Epoch)')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude (V)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Filtered data (first 10 seconds)
        ax2 = axes[0, 1]
        # Data is already filtered, so we show the same data
        for i in range(min(5, raw_data.shape[1])):
            ax2.plot(time_axis, raw_data[0, i, :] + i * 50e-6, 
                    label=f'Channel {i+1}', alpha=0.7)
        
        ax2.set_title('Filtered EEG Data (8-40Hz)')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Amplitude (V)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Power spectral density
        ax3 = axes[1, 0]
        psd_data = np.mean(np.abs(np.fft.fft(raw_data, axis=2)), axis=0)
        freqs = np.fft.fftfreq(raw_data.shape[2], 1/data['sfreq'])
        positive_freqs = freqs[:len(freqs)//2]
        positive_psd = psd_data[:, :len(freqs)//2]
        
        for i in range(min(5, raw_data.shape[1])):
            ax3.plot(positive_freqs, positive_psd[i], 
                    label=f'Channel {i+1}', alpha=0.7)
        
        ax3.set_title('Power Spectral Density')
        ax3.set_xlabel('Frequency (Hz)')
        ax3.set_ylabel('Power')
        ax3.set_xlim(0, 50)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Class distribution
        ax4 = axes[1, 1]
        unique_labels, counts = np.unique(data['y'], return_counts=True)
        ax4.bar(unique_labels, counts, alpha=0.7)
        ax4.set_title('Class Distribution')
        ax4.set_xlabel('Class')
        ax4.set_ylabel('Count')
        ax4.set_xticks(unique_labels)
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Plot saved to {save_path}")
        
        plt.show()
    
    def load_multiple_subjects(self, subject_ids: List[int], experiment: str = "imagery_vs_action__feet") -> Dict:
        """
        Load data for multiple subjects.
        
        Args:
            subject_ids: List of subject IDs
            experiment: Experiment type
            
        Returns:
            Dictionary containing combined data
        """
        all_X = []
        all_y = []
        subject_mapping = []
        
        for i, subject_id in enumerate(subject_ids):
            try:
                data = self.load_subject(subject_id, experiment)
                all_X.append(data['X'])
                all_y.append(data['y'])
                subject_mapping.extend([subject_id] * len(data['y']))
            except Exception as e:
                print(f"Warning: Could not load subject {subject_id}: {e}")
                continue
        
        if not all_X:
            raise ValueError("No subjects could be loaded")
        
        # Combine data
        X_combined = np.vstack(all_X)
        y_combined = np.hstack(all_y)
        
        return {
            'X': X_combined,
            'y': y_combined,
            'sfreq': self.sfreq,
            'ch_names': self.ch_names,
            'subject_mapping': subject_mapping,
            'experiment': experiment
        }
    
    def get_experiment_info(self) -> Dict[str, str]:
        """
        Get information about available experiments.
        
        Returns:
            Dictionary mapping experiment names to descriptions
        """
        descriptions = {
            "left_vs_right__action": "Action: Left vs Right (execute)",
            "left_vs_right__imagery": "Imagery: Left vs Right",
            "hands_vs_feet__action": "Action: Hands vs Feet",
            "hands_vs_feet__imagery": "Imagery: Hands vs Feet", 
            "imagery_vs_action__hands": "Hands: Imagery vs Action",
            "imagery_vs_action__feet": "Feet: Imagery vs Action"
        }
        return descriptions
