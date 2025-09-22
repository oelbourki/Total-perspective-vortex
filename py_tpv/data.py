from __future__ import annotations

from typing import Dict, Iterable, List, Tuple, Optional

import mne
import numpy as np


def fetch_eegbci_subject(subject: int, runs: Iterable[int] = (5, 6, 9, 10, 13, 14)) -> List[str]:
	subject = int(subject)
	runs = list(runs)
	file_paths = mne.datasets.eegbci.load_data(subject, runs)
	return file_paths


def fetch_subject_paths(dataset: str, subject: int, runs: Iterable[int], data_dir: Optional[str] = None) -> List[str]:
	ds = (dataset or "eegbci").lower()
	if ds == "eegbci":
		# Use MNE cache path if provided; create it and auto-download if missing
		try:
			import os
			from pathlib import Path
			base_path = data_dir if data_dir else str(Path.home() / "mne_data")
			os.makedirs(base_path, exist_ok=True)
			return mne.datasets.eegbci.load_data(int(subject), list(runs), path=base_path)
		except Exception:
			# Fallback to default MNE cache path
			return mne.datasets.eegbci.load_data(int(subject), list(runs))
	elif ds in ("bnci2014_001", "bnci2014-001", "bnci"):
		# Expect local GDF files in data_dir for BNCI2014-001.
		# Typical naming: A01T.gdf (train), A01E.gdf (eval). We accept any A{subject:02d}*.gdf
		if not data_dir:
			raise ValueError("BNCI2014-001 requires --data-dir pointing to folder with GDF files (e.g., A01T.gdf, A01E.gdf)")
		from pathlib import Path
		base = Path(str(data_dir))
		pattern = f"A{int(subject):02d}*.gdf"
		candidates = sorted(str(p) for p in base.glob(pattern))
		if not candidates:
			raise FileNotFoundError(f"No GDF files found for subject {int(subject):02d} in {base}")
		return candidates
	raise ValueError(f"Unknown dataset: {dataset}")


def raw_from_files(file_paths: Iterable[str]) -> mne.io.BaseRaw:
	raws = []
	for path in file_paths:
		if str(path).lower().endswith(".gdf"):
			r = mne.io.read_raw_gdf(path, preload=True, stim_channel="auto")
		else:
			r = mne.io.read_raw_edf(path, preload=True, stim_channel="auto")
		raws.append(r)
	raw = mne.concatenate_raws(raws)
	return raw


def preprocess_raw(raw: mne.io.BaseRaw, l_freq: float = 8.0, h_freq: float = 30.0, montage: str = "standard_1005", notch_freqs: Optional[List[float]] = None) -> mne.io.BaseRaw:
	raw = raw.copy()
	try:
		mne.datasets.eegbci.standardize_names(raw)
	except Exception:
		pass
	raw.set_montage(montage, match_case=False, on_missing="ignore")
	if notch_freqs:
		try:
			raw.notch_filter(freqs=notch_freqs)
		except Exception:
			pass
	raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin")
	return raw


def preprocess_raw_vortex(raw: mne.io.BaseRaw, l_freq: float = 7.0, h_freq: float = 30.0, montage: str = "biosemi64", notch_freqs: Optional[List[float]] = None) -> mne.io.BaseRaw:
	"""Vortex-style preprocessing: 7-30Hz filter, biosemi64 montage, no baseline correction."""
	raw = raw.copy()
	try:
		mne.datasets.eegbci.standardize_names(raw)
	except Exception:
		pass
	raw.set_montage(montage, match_case=False, on_missing="ignore")
	if notch_freqs:
		try:
			raw.notch_filter(freqs=notch_freqs)
		except Exception:
			pass
	raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", skip_by_annotation="edge")
	return raw


def epoch_motor_imagery(
	raw: mne.io.BaseRaw,
	tmin: float = -0.2,
	tmax: float = 2.0,
	baseline: Tuple[float | None, float | None] | None = (None, 0.0),
	decim: int = 1,
) -> Tuple[mne.Epochs, Dict[str, int]]:
	events, event_id = mne.events_from_annotations(raw)
	label_map = {}
	for key in event_id.keys():
		lower_key = key.lower()
		if "t1" in lower_key or "left" in lower_key:
			label_map[key] = 1
		elif "t2" in lower_key or "right" in lower_key:
			label_map[key] = 2
		# BNCI2014-001 GDF markers: 769 (left), 770 (right)
		elif "769" in lower_key:
			label_map[key] = 1
		elif "770" in lower_key:
			label_map[key] = 2
	if len(label_map) < 2 and len(event_id) >= 2:
		sorted_keys = sorted(event_id.keys())
		label_map = {sorted_keys[0]: 1, sorted_keys[1]: 2}
	filtered_event_id: Dict[str, int] = {k: event_id[k] for k in event_id if k in label_map}
	if len(filtered_event_id) < 2:
		raise RuntimeError("Could not find two MI classes (left/right). Check runs or annotations.")
	epochs = mne.Epochs(
		raw,
		events=events,
		event_id=filtered_event_id,
		tmin=tmin,
		tmax=tmax,
		baseline=baseline,
		picks="eeg",
		preload=True,
		on_missing="ignore",
		decim=int(decim) if int(decim) > 1 else 1,
	)
	# Map to {0,1}
	y = epochs.events[:, -1]
	inv_map = {v: label_map[k] for k, v in filtered_event_id.items()}
	new_y = []
	for cls in y:
		mapped = inv_map.get(cls)
		if mapped not in (1, 2):
			new_y.append(-1)
		else:
			new_y.append(0 if mapped == 1 else 1)
	epochs.events[:, -1] = new_y
	return epochs, {"left": 0, "right": 1}


def epoch_motor_imagery_vortex(
	raw: mne.io.BaseRaw,
	tmin: float = -1.0,
	tmax: float = 4.0,
	baseline: Tuple[float | None, float | None] | None = None,
	decim: int = 1,
) -> Tuple[mne.Epochs, Dict[str, int]]:
	"""Vortex-style epoching: no baseline correction, longer time window."""
	events, event_id = mne.events_from_annotations(raw)
	label_map = {}
	for key in event_id.keys():
		lower_key = key.lower()
		if "t1" in lower_key or "left" in lower_key:
			label_map[key] = 1
		elif "t2" in lower_key or "right" in lower_key:
			label_map[key] = 2
		# BNCI2014-001 GDF markers: 769 (left), 770 (right)
		elif "769" in lower_key:
			label_map[key] = 1
		elif "770" in lower_key:
			label_map[key] = 2
	if len(label_map) < 2 and len(event_id) >= 2:
		sorted_keys = sorted(event_id.keys())
		label_map = {sorted_keys[0]: 1, sorted_keys[1]: 2}
	filtered_event_id: Dict[str, int] = {k: event_id[k] for k in event_id if k in label_map}
	if len(filtered_event_id) < 2:
		raise RuntimeError("Could not find two MI classes (left/right). Check runs or annotations.")
	epochs = mne.Epochs(
		raw,
		events=events,
		event_id=filtered_event_id,
		tmin=tmin,
		tmax=tmax,
		baseline=baseline,  # No baseline correction like vortex
		picks="eeg",
		preload=True,
		on_missing="ignore",
		decim=int(decim) if int(decim) > 1 else 1,
	)
	# Map to {0,1}
	y = epochs.events[:, -1]
	inv_map = {v: label_map[k] for k, v in filtered_event_id.items()}
	new_y = []
	for cls in y:
		mapped = inv_map.get(cls)
		if mapped not in (1, 2):
			new_y.append(-1)
		else:
			new_y.append(0 if mapped == 1 else 1)
	epochs.events[:, -1] = new_y
	return epochs, {"left": 0, "right": 1}


def epochs_to_Xy(epochs) -> Tuple[np.ndarray, np.ndarray]:
	X = epochs.get_data(copy=True).astype(np.float64, copy=False)
	y = epochs.events[:, -1].astype(int)
	return X, y


