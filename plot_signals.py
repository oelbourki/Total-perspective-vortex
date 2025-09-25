from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Sequence

import numpy as np
import matplotlib.pyplot as plt

try:
	from .data import fetch_subject_paths, raw_from_files, preprocess_raw
except ImportError:
	# Fallbacks for running as a script or module
	try:
		from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw
	except Exception:  # pragma: no cover
		import os, sys
		sys.path.append(os.path.dirname(os.path.abspath(__file__)))
		from data import fetch_subject_paths, raw_from_files, preprocess_raw  # type: ignore


MOTOR_CHANNEL_CANDIDATES: List[str] = [
	"C3", "C4", "Cz",
	"FC3", "FCz", "FC4",
	"CP3", "CPz", "CP4",
]


def _parse_notch(notch: str) -> List[float]:
	if not notch:
		return []
	val = notch.strip().lower()
	if val in ("50", "60"):
		return [float(val)]
	parts = [p for p in val.split(",") if p]
	return [float(p) for p in parts]


def _select_picks(raw, motor_only: bool) -> List[int]:
	import mne  # local import to avoid hard dependency at module import
	if not motor_only:
		return mne.pick_types(raw.info, eeg=True)
	# Intersect available channels with motor candidates
	available = set(ch["ch_name"] for ch in raw.info["chs"])  # type: ignore[index]
	chosen = [ch for ch in MOTOR_CHANNEL_CANDIDATES if ch in available]
	if not chosen:
		# Fallback to all EEG if none matched
		return mne.pick_types(raw.info, eeg=True)
	return mne.pick_channels(raw.info["ch_names"], include=chosen)


def _prepare_time_window(raw, t_start: float, t_duration: float) -> tuple[int, int]:
	sfreq = float(raw.info["sfreq"])  # type: ignore[index]
	start_sample = max(0, int(round(t_start * sfreq)))
	end_sample = int(round((t_start + t_duration) * sfreq))
	end_sample = min(end_sample, raw.n_times)  # type: ignore[attr-defined]
	if end_sample <= start_sample:
		end_sample = min(start_sample + int(sfreq), raw.n_times)  # at least 1s
	return start_sample, end_sample


def _plot_overlaid(raw_data: np.ndarray, filt_data: np.ndarray, times: np.ndarray, ch_names: Sequence[str]) -> plt.Figure:
	assert raw_data.shape == filt_data.shape
	n_channels, n_samples = raw_data.shape
	fig, ax = plt.subplots(figsize=(10, max(3, n_channels * 0.6)))

	# Convert to microvolts for readability
	raw_uv = raw_data * 1e6
	filt_uv = filt_data * 1e6
	max_abs = float(np.max(np.abs(raw_uv))) if raw_uv.size else 1.0
	channel_offset = max(50.0, max_abs * 0.4)

	for idx in range(n_channels):
		offset = idx * channel_offset
		ax.plot(times, raw_uv[idx] + offset, color="#888888", linewidth=1.0, label="Raw" if idx == 0 else None)
		ax.plot(times, filt_uv[idx] + offset, color="#1f77b4", linewidth=1.0, label="Filtered" if idx == 0 else None)
		ax.text(times[0], offset, ch_names[idx], va="bottom", ha="left", fontsize=8)

	ax.set_xlabel("Time (s)")
	ax.set_ylabel("Amplitude (µV) — stacked")
	ax.set_title("Raw vs. Filtered EEG (band-pass + optional notch)")
	ax.legend(loc="upper right")
	ax.grid(True, which="both", axis="x", linestyle=":", alpha=0.5)
	fig.tight_layout()
	return fig


def main() -> None:
	parser = argparse.ArgumentParser(description="Plot raw vs filtered EEG signals for a subject")
	parser.add_argument("subject", type=int, help="Subject ID (EEGBCI subject number)")
	parser.add_argument("--runs", type=int, nargs="*", default=[4], help="Experiment run IDs (default: 4)")
	parser.add_argument("--dataset", type=str, default="eegbci", help="Dataset name (default: eegbci)")
	parser.add_argument("--data-dir", type=str, default="", help="Optional dataset base directory")
	parser.add_argument("--t-start", type=float, default=0.0, help="Window start time in seconds")
	parser.add_argument("--t-duration", type=float, default=10.0, help="Window duration in seconds")
	parser.add_argument("--l-freq", type=float, default=8.0, help="Lower cutoff frequency (Hz)")
	parser.add_argument("--h-freq", type=float, default=30.0, help="Upper cutoff frequency (Hz)")
	parser.add_argument("--montage", type=str, default="standard_1005", help="Montage for channel locations")
	parser.add_argument("--notch", type=str, default="", help="Notch frequency (e.g., '50' or '50,100')")
	parser.add_argument("--motor-ch-only", action="store_true", help="Restrict to motor cortex channels")
	parser.add_argument("--save", type=str, default="", help="Optional output image path")

	args = parser.parse_args()

	files = fetch_subject_paths(args.dataset, int(args.subject), list(args.runs), data_dir=args.data_dir or None)
	raw = raw_from_files(files)

	# Prepare filtered copy
	notch_freqs = _parse_notch(args.notch)
	raw_filtered = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq, montage=args.montage, notch_freqs=notch_freqs or None)

	# Prepare original copy with standardized names + montage for consistency (no filtering)
	try:
		import mne
		raw_original = raw.copy()
		try:
			mne.datasets.eegbci.standardize_names(raw_original)
		except Exception:
			pass
		raw_original.set_montage(args.montage, match_case=False, on_missing="ignore")
	except Exception:
		# Fallback if MNE not available for montage ops (should not happen given deps)
		raw_original = raw.copy()

	picks = _select_picks(raw_original, motor_only=bool(args.motor_ch_only))
	start_sample, end_sample = _prepare_time_window(raw_original, float(args.t_start), float(args.t_duration))

	raw_seg = raw_original.get_data(picks=picks, start=start_sample, stop=end_sample)
	filt_seg = raw_filtered.get_data(picks=picks, start=start_sample, stop=end_sample)
	t0 = float(start_sample) / float(raw_original.info["sfreq"])  # type: ignore[index]
	segment_duration = float(end_sample - start_sample) / float(raw_original.info["sfreq"])  # type: ignore[index]
	times = np.linspace(t0, t0 + segment_duration, num=raw_seg.shape[1], endpoint=False)
	ch_names = [raw_original.info["ch_names"][i] for i in picks]  # type: ignore[index]

	# Limit to at most 10 channels for readability
	max_channels = 10
	if raw_seg.shape[0] > max_channels:
		raw_seg = raw_seg[:max_channels]
		filt_seg = filt_seg[:max_channels]
		ch_names = ch_names[:max_channels]

	fig = _plot_overlaid(raw_seg, filt_seg, times, ch_names)

	if args.save:
		out_path = Path(args.save)
		out_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(out_path, dpi=150)
		print(f"Saved figure to: {out_path}")
	else:
		plt.show()


if __name__ == "__main__":
	main()



