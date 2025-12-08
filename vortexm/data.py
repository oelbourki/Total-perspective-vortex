from __future__ import annotations

import numpy as np
import matplotlib

import matplotlib.pyplot as plt
import mne
from mne.io import concatenate_raws
from mne.io.edf import read_raw_edf
from mne.datasets import eegbci
from mne import events_from_annotations, pick_types
from mne.channels import make_standard_montage
from typing import Dict, List, Tuple, Optional
import sys
from pathlib import Path


class DataProcessor:
	"""
	Load, preprocess, visualize EEG data according to the subject requirements.
	Supports datasets: 'eegbci' (default) and 'bnci2014_001'.
	"""

	def __init__(self, data_path: str = "./data", dataset: str = "eegbci"):
		self.data_path = data_path
		self.dataset = dataset.lower()
		self.sfreq: Optional[float] = None
		self.ch_names: Optional[List[str]] = None
		# Dataset-specific experiment definitions (binary contrasts)
		if self.dataset == 'eegbci':
			# Official EEGBCI-derived experiments (6 total)
			self.experiments = {
				"left_vs_right__action": ['do/left', 'do/right'],
				"left_vs_right__imagery": ['imagine/left', 'imagine/right'],
				"hands_vs_feet__action": ['do/hands', 'do/feet'],
				"hands_vs_feet__imagery": ['imagine/hands', 'imagine/feet'],
				"imagery_vs_action__hands": ['do/hands', 'imagine/hands'],
				"imagery_vs_action__feet": ['do/feet', 'imagine/feet'],
			}
		elif self.dataset == 'bnci2014_001':
			# BNCI 2014-001 (BCI Comp IV 2a): classes {left, right, feet, tongue}
			self.experiments = {
				"left_vs_right": ['left', 'right'],
				"left_vs_feet": ['left', 'feet'],
				"right_vs_feet": ['right', 'feet'],
				"tongue_vs_feet": ['tongue', 'feet'],
				"left_vs_tongue": ['left', 'tongue'],
				"right_vs_tongue": ['right', 'tongue'],
			}
		else:
			raise ValueError(f"Unknown dataset '{self.dataset}'. Supported: eegbci, bnci2014_001")

	def load_subject(self, subject_id: int, experiment: str = "imagery_vs_action__feet") -> Dict:
		# Validate experiment key early; exit gracefully with available list
		if experiment not in self.experiments:
			available = ", ".join(sorted(self.experiments.keys()))
			print(f"Unknown experiment '{experiment}'.\nAvailable experiments: {available}")
			sys.exit(2)
		if self.dataset == 'eegbci':
			raw = self._load_raw(subject_id)
		elif self.dataset == 'bnci2014_001':
			# Use MOABB paradigm approach for BNCI2014-001
			X, y = self._load_bnci_paradigm(subject_id, experiment)
			self.sfreq = 250.0  # BNCI2014-001 sampling rate
			self.ch_names = [f'EEG{i:03d}' for i in range(X.shape[1])]
			return {
				'X': X,
				'y': y,
				'sfreq': self.sfreq,
				'ch_names': self.ch_names,
				'epochs': None,  # Not available in paradigm approach
				'experiment': experiment,
				'subject_id': subject_id,
			}
		else:
			raise ValueError(f"Unsupported dataset: {self.dataset}")
		raw = self._preprocess(raw)
		epochs, labels = self._extract_epochs(raw, experiment)
		X = epochs.get_data()
		y = np.array(labels)
		self.sfreq = float(raw.info['sfreq'])
		self.ch_names = list(raw.ch_names)
		return {
			'X': X,
			'y': y,
			'sfreq': self.sfreq,
			'ch_names': self.ch_names,
			'epochs': epochs,
			'experiment': experiment,
			'subject_id': subject_id,
		}

	def _load_raw(self, subject_id: int) -> mne.io.Raw:
		raw_files = []
		# Load all motor execution (3-6) and imagery (7-14) runs
		all_runs = list(range(3, 15))
		for run in all_runs:
			# Prefer local cached file if present to avoid re-downloading
			local_file = (
				Path(self.data_path)
				/ "MNE-eegbci-data/files/eegmmidb/1.0.0"
				/ f"S{subject_id:03d}"
				/ f"S{subject_id:03d}R{run:02d}.edf"
			)
			if local_file.exists():
				raws = [read_raw_edf(str(local_file), preload=True, stim_channel='auto')]
			else:
				paths = eegbci.load_data(subject_id, run, self.data_path, update_path=True)
				raws = [read_raw_edf(p, preload=True, stim_channel='auto') for p in paths]
			raw = concatenate_raws(raws)
			# Map annotations per official task for this run
			# We first get events with numeric ids for T0, T1, T2
			events, _ = mne.events_from_annotations(raw, event_id=dict(T0=1, T1=2, T2=3))
			# Determine label mapping for this run
			if run == 3:
				# Execute: left fist (T1)
				label_mapping = {1: 'rest', 2: 'do/left'}
			elif run == 4:
				# Execute: right fist (T2)
				label_mapping = {1: 'rest', 3: 'do/right'}
			elif run == 5:
				# Execute: both fists (T1)
				label_mapping = {1: 'rest', 2: 'do/hands'}
			elif run == 6:
				# Execute: both feet (T2)
				label_mapping = {1: 'rest', 3: 'do/feet'}
			elif run in (7, 11):
				# Imagery: left fist (T1)
				label_mapping = {1: 'rest', 2: 'imagine/left'}
			elif run in (8, 12):
				# Imagery: right fist (T2)
				label_mapping = {1: 'rest', 3: 'imagine/right'}
			elif run in (9, 13):
				# Imagery: both fists (T1)
				label_mapping = {1: 'rest', 2: 'imagine/hands'}
			elif run in (10, 14):
				# Imagery: both feet (T2)
				label_mapping = {1: 'rest', 3: 'imagine/feet'}
			else:
				# Fallback to raw T-code labels
				label_mapping = {1: 'rest', 2: 'T1', 3: 'T2'}
			# Replace annotations with human-readable labels for this run
			raw.set_annotations(
				mne.annotations_from_events(
					events=events,
					event_desc=label_mapping,
					sfreq=raw.info['sfreq'],
					orig_time=raw.info['meas_date']
				)
			)
			raw_files.append(raw)
		return concatenate_raws(raw_files)

	def _preprocess(self, raw: mne.io.Raw) -> mne.io.Raw:
		mne.datasets.eegbci.standardize(raw)
		raw.set_montage(make_standard_montage("biosemi64"), on_missing='ignore')
		raw.filter(8.0, 40.0, fir_design='firwin', skip_by_annotation='edge')
		return raw

	def _load_raw_bnci(self, subject_id: int) -> mne.io.Raw:
		"""
		Load BNCI 2014-001 using MOABB (no local GDFs required).
		Concatenate all runs from training session.
		"""
		try:
			from moabb.datasets import BNCI2014001
		except Exception as e:
			raise RuntimeError("MOABB is required for BNCI2014-001 (pip install moabb)")
		ds = BNCI2014001()
		data = ds.get_data(subjects=[subject_id])  # {subject: {session: {run: Raw}}}
		if subject_id not in data:
			raise RuntimeError(f"Subject {subject_id} not found in BNCI2014-001")
		subj = data[subject_id]
		# Prefer training session ('session_T' key) if present
		session_key = None
		for k in subj.keys():
			if str(k).lower().endswith('_t') or str(k).lower() == 'session_t':
				session_key = k
				break
		if session_key is None:
			# Fallback: pick first available session
			session_key = next(iter(subj.keys()))
		runs = subj[session_key]
		raw_list = [r for r in runs.values()]
		if not raw_list:
			raise RuntimeError(f"No runs found for subject {subject_id} in {session_key}")
		raw = concatenate_raws(raw_list)
		# Harmonize annotation labels to our expected set {left,right,feet,tongue}
		try:
			events, event_id = events_from_annotations(raw)
			# Build mapping from code -> standardized label
			code_to_label = {}
			for desc, code in event_id.items():
				d = str(desc).lower()
				if 'left' in d:
					code_to_label[int(code)] = 'left'
				elif 'right' in d:
					code_to_label[int(code)] = 'right'
				elif 'foot' in d or 'feet' in d:
					code_to_label[int(code)] = 'feet'
				elif 'tongue' in d:
					code_to_label[int(code)] = 'tongue'
			# Filter to our classes only
			if code_to_label:
				mask = np.isin(events[:, 2], list(code_to_label.keys()))
				mi_events = events[mask]
				annot = mne.annotations_from_events(
					events=mi_events,
					event_desc=code_to_label,
					sfreq=raw.info['sfreq'],
					orig_time=raw.info.get('meas_date', None)
				)
				raw.set_annotations(annot)
		except Exception:
			print("Annotation extraction failed, keeping raw as-is")
			# If annotation extraction fails, keep raw as-is
			pass
		return raw

	def _load_bnci_paradigm(self, subject_id: int, experiment: str) -> Tuple[np.ndarray, np.ndarray]:
		"""
		Load BNCI 2014-001 using MOABB paradigm approach.
		This returns pre-processed epochs directly.
		"""
		try:
			from moabb.datasets import BNCI2014001
			from moabb.paradigms import MotorImagery
		except Exception as e:
			raise RuntimeError("MOABB is required for BNCI2014-001 (pip install moabb)")
		
		# Use MOABB paradigm to get properly annotated data
		ds = BNCI2014001()
		paradigm = MotorImagery()
		
		# Get data with proper event extraction
		X, y, metadata = paradigm.get_data(ds, subjects=[subject_id])
		
		# Map experiment to MOABB event mapping
		# BNCI2014-001 has string labels: 'left_hand', 'right_hand', 'feet', 'tongue'
		event_mapping = {
			"left_vs_right": ['left_hand', 'right_hand'],
			"left_vs_feet": ['left_hand', 'feet'], 
			"right_vs_feet": ['right_hand', 'feet'],
			"tongue_vs_feet": ['tongue', 'feet'],
		}
		
		if experiment not in event_mapping:
			raise ValueError(f"Unknown experiment for BNCI2014-001: {experiment}")
		
		# Filter data to only include the two classes for this experiment
		classes = event_mapping[experiment]
		mask = np.isin(y, classes)
		X_filtered = X[mask]
		y_filtered = y[mask]
		
		# Remap labels to 0, 1 for binary classification
		y_remapped = np.zeros_like(y_filtered)
		for i, class_id in enumerate(classes):
			y_remapped[y_filtered == class_id] = i
		
		return X_filtered, y_remapped

	def _extract_epochs(self, raw: mne.io.Raw, experiment: str) -> Tuple[mne.Epochs, List[int]]:
		events, event_ids = events_from_annotations(raw)
		picks = mne.pick_types(raw.info, meg=False, eeg=True, stim=False, eog=False, exclude='bads')
		epochs = mne.Epochs(raw, events, event_ids, tmin=-1.0, tmax=4.0, proj=True, picks=picks, baseline=None, preload=True)
		selected = epochs[self.experiments[experiment]]
		labels = selected.events[:, -1] - 1
		return selected, labels.tolist()
		
	def visualize(self, data: Dict, save_path: Optional[str] = None) -> None:
		epochs = data['epochs']
		raw_data = epochs.get_data()
		time_axis = np.linspace(-1, 4, raw_data.shape[2])
		fig, axes = plt.subplots(2, 2, figsize=(15, 10))
		fig.suptitle(f"Subject {data['subject_id']} - {data['experiment']}")
		ax1 = axes[0, 0]
		for i in range(min(5, raw_data.shape[1])):
			ax1.plot(time_axis, raw_data[0, i, :] + i * 50e-6, alpha=0.8)
		ax1.set_title('Raw EEG (First Epoch)'); ax1.set_xlabel('Time (s)'); ax1.set_ylabel('V')
		ax2 = axes[0, 1]
		for i in range(min(5, raw_data.shape[1])):
			ax2.plot(time_axis, raw_data[0, i, :] + i * 50e-6, alpha=0.8)
		ax2.set_title('Filtered EEG (8–40 Hz)'); ax2.set_xlabel('Time (s)'); ax2.set_ylabel('V')
		ax3 = axes[1, 0]
		psd = np.mean(np.abs(np.fft.fft(raw_data, axis=2)), axis=0)
		freqs = np.fft.fftfreq(raw_data.shape[2], 1.0 / data['sfreq'])
		pos = freqs[: len(freqs) // 2]
		psd_pos = psd[:, : len(freqs) // 2]
		for i in range(min(5, psd_pos.shape[0])):
			ax3.plot(pos, psd_pos[i], alpha=0.8)
		ax3.set_xlim(0, 50); ax3.set_title('Power Spectral Density'); ax3.set_xlabel('Hz'); ax3.set_ylabel('Power')
		ax4 = axes[1, 1]
		unique, counts = np.unique(data['y'], return_counts=True)
		ax4.bar(unique, counts, alpha=0.8)
		ax4.set_title('Class Distribution'); ax4.set_xlabel('Class'); ax4.set_ylabel('Count'); ax4.set_xticks(unique)
		plt.tight_layout()
		if save_path:
			plt.savefig(save_path, dpi=300, bbox_inches='tight')
		else:
			# Auto-save the plot in plots directory
			import os
			os.makedirs("plots", exist_ok=True)
			default_path = f"plots/eeg_analysis_subject_{data['subject_id']}_{data['experiment']}.png"
			plt.savefig(default_path, dpi=300, bbox_inches='tight')
			print(f"Plot saved to: {default_path}")
		plt.close()  # Close to free memory

		# MNE-style plots similar to the reference (scrolling raw and PSDs)
		try:
			# Reload continuous raw and its filtered version
			cont_raw = self._load_raw(data['subject_id']) if self.dataset == 'eegbci' else self._load_raw_bnci(data['subject_id'])
			cont_raw.load_data()
			filt_raw = cont_raw.copy()
			filt_raw = self._preprocess(filt_raw)
			
			# Create plots directory
			import os
			os.makedirs("plots", exist_ok=True)
			
			# Save raw plot with larger figure size
			fig1 = cont_raw.plot(duration=10.0, n_channels=min(64, len(cont_raw.ch_names)),
						scalings='auto', title='EEG (64 channels) - Raw', show=False)
			fig1.set_size_inches(20, 12)  # Set figure size after creation
			fig1.savefig(f"plots/eeg_raw_subject_{data['subject_id']}.png", dpi=300, bbox_inches='tight')
			plt.close(fig1)
			# Save PSD plots with larger figure size
			fig2 = cont_raw.plot_psd(fmax=80.0, average=True, spatial_colors=True, show=False, sphere=None)
			fig2.set_size_inches(16, 8)  # Set figure size after creation
			fig2.savefig(f"plots/eeg_psd_raw_subject_{data['subject_id']}.png", dpi=300, bbox_inches='tight')
			plt.close(fig2)
			fig3 = filt_raw.plot_psd(fmax=80.0, average=True, spatial_colors=True, show=False, sphere=None)
			fig3.set_size_inches(16, 8)  # Set figure size after creation
			fig3.savefig(f"plots/eeg_psd_filtered_subject_{data['subject_id']}.png", dpi=300, bbox_inches='tight')
			plt.close(fig3)
			print("MNE plots saved successfully to plots/ directory")
		except Exception as e:
			print(f"Warning: MNE-style plots failed: {e}")


