#!/usr/bin/env python3
"""
Data handling for vortexm
Implements MNE-based loading, 8–40 Hz filtering, epoching, and visualization.
"""

from __future__ import annotations

import numpy as np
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
	"""

	def __init__(self, data_path: str = "./data"):
		self.data_path = data_path
		self.sfreq: Optional[float] = None
		self.ch_names: Optional[List[str]] = None
		# Official EEGBCI-derived experiments (6 total)
		self.experiments = {
			"left_vs_right__action": ['do/left', 'do/right'],
			"left_vs_right__imagery": ['imagine/left', 'imagine/right'],
			"hands_vs_feet__action": ['do/hands', 'do/feet'],
			"hands_vs_feet__imagery": ['imagine/hands', 'imagine/feet'],
			"imagery_vs_action__hands": ['do/hands', 'imagine/hands'],
			"imagery_vs_action__feet": ['do/feet', 'imagine/feet'],
		}

	def load_subject(self, subject_id: int, experiment: str = "imagery_vs_action__feet") -> Dict:
		# Validate experiment key early; exit gracefully with available list
		if experiment not in self.experiments:
			available = ", ".join(sorted(self.experiments.keys()))
			print(f"Unknown experiment '{experiment}'.\nAvailable experiments: {available}")
			sys.exit(2)
		raw = self._load_raw(subject_id)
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
		plt.show()

		# # Additional overviews: channel x time (heatmaps) and spectra (raw vs filtered)
		# try:
		# 	# Load continuous raw (unfiltered) for comparison
		# 	cont_raw = self._load_raw(data['subject_id'])
		# 	sfreq = float(cont_raw.info['sfreq'])
		# 	# Take up to 10 seconds segment
		# 	max_seconds = 10.0
		# 	nsamp = int(min(max_seconds * sfreq, cont_raw.n_times))
		# 	raw_seg = cont_raw.get_data()[:, : nsamp]
		# 	# Filtered segment from first epoch (already preprocessed)
		# 	filt_epoch = raw_data[0]
		# 	nsamp_f = min(nsamp, filt_epoch.shape[1])
		# 	filt_seg = filt_epoch[:, : nsamp_f]
		# 	# Time axes
		# 	t_raw = np.arange(nsamp) / sfreq
		# 	t_filt = np.arange(nsamp_f) / sfreq
		# 	# Time-domain heatmaps
		# 	fig2, (ax_t1, ax_t2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
		# 	im1 = ax_t1.imshow(raw_seg, aspect='auto', extent=[t_raw[0], t_raw[-1] if nsamp>1 else 0, raw_seg.shape[0], 0], cmap='viridis')
		# 	ax_t1.set_title('Raw signals (channels x time)')
		# 	ax_t1.set_xlabel('Time (s)'); ax_t1.set_ylabel('Channel')
		# 	plt.colorbar(im1, ax=ax_t1, fraction=0.046, pad=0.04)
		# 	im2 = ax_t2.imshow(filt_seg, aspect='auto', extent=[t_filt[0], t_filt[-1] if nsamp_f>1 else 0, filt_seg.shape[0], 0], cmap='viridis')
		# 	ax_t2.set_title('Filtered signals (8–40 Hz)')
		# 	ax_t2.set_xlabel('Time (s)')
		# 	plt.colorbar(im2, ax=ax_t2, fraction=0.046, pad=0.04)
		# 	plt.tight_layout(); plt.show()

		# 	# Frequency-domain heatmaps (magnitude spectrum)
		# 	fmax = 60.0
		# 	# Raw spectrum
		# 	raw_fft = np.abs(np.fft.rfft(raw_seg, axis=1))
		# 	freqs_r = np.fft.rfftfreq(raw_seg.shape[1], d=1.0 / sfreq)
		# 	mask_r = freqs_r <= fmax
		# 	# Filtered spectrum
		# 	filt_fft = np.abs(np.fft.rfft(filt_seg, axis=1))
		# 	freqs_f = np.fft.rfftfreq(filt_seg.shape[1], d=1.0 / sfreq)
		# 	mask_f = freqs_f <= fmax
		# 	fig3, (ax_f1, ax_f2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
		# 	im3 = ax_f1.imshow(raw_fft[:, mask_r], aspect='auto', extent=[float(freqs_r[mask_r][0]), float(freqs_r[mask_r][-1]), raw_fft.shape[0], 0], cmap='magma')
		# 	ax_f1.set_title('Raw magnitude spectrum (channels x Hz)')
		# 	ax_f1.set_xlabel('Frequency (Hz)'); ax_f1.set_ylabel('Channel')
		# 	plt.colorbar(im3, ax=ax_f1, fraction=0.046, pad=0.04)
		# 	im4 = ax_f2.imshow(filt_fft[:, mask_f], aspect='auto', extent=[float(freqs_f[mask_f][0]), float(freqs_f[mask_f][-1]), filt_fft.shape[0], 0], cmap='magma')
		# 	ax_f2.set_title('Filtered magnitude spectrum (8–40 Hz applied)')
		# 	ax_f2.set_xlabel('Frequency (Hz)')
		# 	plt.colorbar(im4, ax=ax_f2, fraction=0.046, pad=0.04)
		# 	plt.tight_layout(); plt.show()
		# except Exception as e:
		# 	print(f"Warning: additional signal overviews failed: {e}")

		# MNE-style plots similar to the reference (scrolling raw and PSDs)
		try:
			# Reload continuous raw and its filtered version
			cont_raw = self._load_raw(data['subject_id'])
			cont_raw.load_data()
			filt_raw = cont_raw.copy()
			filt_raw = self._preprocess(filt_raw)
			# Scrolling raw viewer (10s window) - block until user closes
			cont_raw.plot(duration=10.0, n_channels=min(64, len(cont_raw.ch_names)),
						scalings='auto', title='EEG (64 channels) - Raw', block=True)
			# PSD raw (up to 80 Hz) - block
			cont_raw.plot_psd(fmax=80.0, average=True, spatial_colors=True, show=True, sphere=None)
			# PSD filtered (up to 80 Hz) - block
			filt_raw.plot_psd(fmax=80.0, average=True, spatial_colors=True, show=True, sphere=None)
			# Ensure blocking behavior regardless of backend
			plt.show(block=True)
		except Exception as e:
			print(f"Warning: MNE-style plots failed: {e}")


