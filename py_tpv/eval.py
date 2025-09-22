from __future__ import annotations

import argparse
from typing import List, Dict

import numpy as np

try:
	from .data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy
	from .model import build_csp_pipeline
except ImportError:
	try:
		from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy
		from py_tpv.model import build_csp_pipeline
	except Exception:
		import os, sys
		sys.path.append(os.path.dirname(os.path.abspath(__file__)))
		from data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy  # type: ignore
		from model import build_csp_pipeline  # type: ignore

from sklearn.model_selection import StratifiedKFold, cross_val_score


RUNS_ALL: List[int] = [3, 4, 7, 8, 11, 12]


def _pair_runs(runs: List[int]) -> List[List[int]]:
	"""Group EEGBCI motor imagery runs into pairs that contain both classes.

	Default EEGBCI MI pairings: (3,4), (7,8), (11,12).
	Return only pairs where both members are present in the provided runs.
	If no pair is available for a run, it will be handled as a singleton later.
	"""
	pairs = [(3, 4), (7, 8), (11, 12)]
	run_set = set(int(r) for r in runs)
	grouped: List[List[int]] = []
	for a, b in pairs:
		if a in run_set and b in run_set:
			grouped.append([a, b])
	return grouped



def evaluate_subject_runs(subject: int, runs: List[int], dataset: str, data_dir: str, l_freq: float, h_freq: float, tmin: float, tmax: float, baseline_start: float | None, baseline_end: float | None, decim: int, random_state: int) -> Dict[int, float]:
	"""Return per-run mean CV accuracy for one subject using CSP+LDA pipeline.

	For EEGBCI, to ensure two-class MI (left vs right), we evaluate on paired runs
	(3+4), (7+8), (11+12) when available, and assign the same score to both runs.
	Any remaining runs are evaluated individually as a fallback.
	"""
	results: Dict[int, float] = {}
	paired_groups = _pair_runs(runs)
	covered: set[int] = set()
	# Evaluate on paired runs first (preferred)
	for pair in paired_groups:
		try:
			files = fetch_subject_paths(dataset, subject, pair, data_dir=data_dir or None)
			raw = raw_from_files(files)
			raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage="standard_1005")
			epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
			X, y = epochs_to_Xy(epochs)
			# Adapt CV folds to available samples per class to avoid ValueError when a
			# class has fewer samples than the requested number of splits.
			counts = np.bincount(y)
			counts = counts[counts > 0]
			if counts.size < 2:
				print(f"[diag] subject {int(subject):03d} runs {pair}: only one class present after epoching; counts={counts}")
				# Not enough classes present in this run
				for r in pair:
					results[int(r)] = float("nan")
				covered.update(int(r) for r in pair)
				continue
			min_per_class = int(counts.min())
			if min_per_class < 2:
				print(f"[diag] subject {int(subject):03d} runs {pair}: too few samples per class; min_per_class={min_per_class}")
				# Not enough samples per class for at least 2-fold CV
				for r in pair:
					results[int(r)] = float("nan")
				covered.update(int(r) for r in pair)
				continue
			n_splits = min(5, min_per_class)
			pipeline = build_csp_pipeline(n_components=6, classifier="lda")
			cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
			try:
				scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
				val = float(scores.mean())
				for r in pair:
					results[int(r)] = val
				covered.update(int(r) for r in pair)
			except Exception as e:
				print(f"[diag] subject {int(subject):03d} runs {pair}: KFold CV failed: {e}")
				# Fallback to StratifiedShuffleSplit when KFold cannot be constructed
				from sklearn.model_selection import StratifiedShuffleSplit
				sss_splits = min(5, max(2, min_per_class))
				sss = StratifiedShuffleSplit(n_splits=sss_splits, test_size=0.4, random_state=random_state)
				try:
					scores = cross_val_score(pipeline, X, y, cv=sss, scoring="accuracy", n_jobs=-1)
					val = float(scores.mean())
					for r in pair:
						results[int(r)] = val
					covered.update(int(r) for r in pair)
				except Exception as e2:
					print(f"[diag] subject {int(subject):03d} runs {pair}: ShuffleSplit CV failed: {e2}")
					for r in pair:
						results[int(r)] = float("nan")
					covered.update(int(r) for r in pair)
		except Exception as e:
			print(f"[diag] subject {int(subject):03d} runs {pair}: error during preprocessing/evaluation: {e}")
			for r in pair:
				results[int(r)] = float("nan")
			covered.update(int(r) for r in pair)

	# Evaluate any remaining runs individually (fallback)
	for run in runs:
		if int(run) in covered:
			continue
		try:
			files = fetch_subject_paths(dataset, subject, [run], data_dir=data_dir or None)
			raw = raw_from_files(files)
			raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage="standard_1005")
			epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
			X, y = epochs_to_Xy(epochs)
			counts = np.bincount(y)
			counts = counts[counts > 0]
			if counts.size < 2:
				print(f"[diag] subject {int(subject):03d} run {int(run)}: only one class present after epoching; counts={counts}")
				results[int(run)] = float("nan")
				continue
			min_per_class = int(counts.min())
			if min_per_class < 2:
				print(f"[diag] subject {int(subject):03d} run {int(run)}: too few samples per class; min_per_class={min_per_class}")
				results[int(run)] = float("nan")
				continue
			n_splits = min(5, min_per_class)
			pipeline = build_csp_pipeline(n_components=6, classifier="lda")
			cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
			try:
				scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
				results[int(run)] = float(scores.mean())
			except Exception as e:
				print(f"[diag] subject {int(subject):03d} run {int(run)}: KFold CV failed: {e}")
				from sklearn.model_selection import StratifiedShuffleSplit
				sss_splits = min(5, max(2, min_per_class))
				sss = StratifiedShuffleSplit(n_splits=sss_splits, test_size=0.4, random_state=random_state)
				try:
					scores = cross_val_score(pipeline, X, y, cv=sss, scoring="accuracy", n_jobs=-1)
					results[int(run)] = float(scores.mean())
				except Exception as e2:
					print(f"[diag] subject {int(subject):03d} run {int(run)}: ShuffleSplit CV failed: {e2}")
					results[int(run)] = float("nan")
		except Exception as e:
			print(f"[diag] subject {int(subject):03d} run {int(run)}: error during preprocessing/evaluation: {e}")
			results[int(run)] = float("nan")
	return results


def main() -> None:
	parser = argparse.ArgumentParser(description="Evaluate per-run and per-subject mean accuracy (CSP+LDA)")
	parser.add_argument("--subjects", type=int, nargs="+", required=True)
	parser.add_argument("--dataset", type=str, default="eegbci")
	parser.add_argument("--data-dir", type=str, default="")
	parser.add_argument("--runs", type=int, nargs="*", default=RUNS_ALL)
	parser.add_argument("--l-freq", type=float, default=8.0)
	parser.add_argument("--h-freq", type=float, default=30.0)
	parser.add_argument("--tmin", type=float, default=-0.2)
	parser.add_argument("--tmax", type=float, default=2.0)
	parser.add_argument("--baseline-start", type=float, default=None)
	parser.add_argument("--baseline-end", type=float, default=0.0)
	parser.add_argument("--decim", type=int, default=1)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--quiet", action="store_true", help="Suppress MNE info logs (filter parameters, parallel messages)")

	args = parser.parse_args()

	# Suppress MNE logging if requested
	if args.quiet:
		try:
			import mne
			mne.set_log_level("WARNING")
		except Exception:
			pass

	runs = list(args.runs)
	all_run_means: Dict[int, List[float]] = {int(r): [] for r in runs}

	for subj in args.subjects:
		per_run = evaluate_subject_runs(
			subject=int(subj),
			runs=runs,
			dataset=args.dataset,
			data_dir=args.data_dir,
			l_freq=args.l_freq,
			h_freq=args.h_freq,
			tmin=args.tmin,
			tmax=args.tmax,
			baseline_start=args.baseline_start,
			baseline_end=args.baseline_end,
			decim=args.decim,
			random_state=args.random_state,
		)
		for r, acc in per_run.items():
			if not np.isnan(acc):
				all_run_means[int(r)].append(acc)
		print(f"subject {int(subj):03d}: " + ", ".join(f"run {int(r)}: {acc:.3f}" for r, acc in sorted(per_run.items())))

	# Mean of scores over runs by type, then grand mean
	print()
	per_run_global = {r: (np.mean(v) if len(v) else float("nan")) for r, v in all_run_means.items()}
	for r in sorted(per_run_global):
		print(f"experiment {int(r)}:           accuracy = {per_run_global[r]:.4f}")
	vals = [v for v in per_run_global.values() if not np.isnan(v)]
	if vals:
		print(f"\nMean accuracy of {len(vals)} experiments: {float(np.mean(vals)):.4f}")


if __name__ == "__main__":
	main()


