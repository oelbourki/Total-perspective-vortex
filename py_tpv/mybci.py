#!/usr/bin/env python3
from __future__ import annotations

import argparse
from typing import Dict, List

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

from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score
from sklearn.metrics import accuracy_score


RUNS_ALL: List[int] = [3, 4, 7, 8, 11, 12]


def cv_accuracy_subject_run(subject: int, run: int, dataset: str, data_dir: str,
							  l_freq: float, h_freq: float, tmin: float, tmax: float,
							  baseline_start: float | None, baseline_end: float | None,
							  decim: int, n_splits: int, random_state: int) -> float:
	"""Compute fixed-fold CV accuracy for one subject and one run using CSP+LDA.

	Returns NaN on any failure.
	"""
	try:
		files = fetch_subject_paths(dataset, int(subject), [int(run)], data_dir=data_dir or None)
		raw = raw_from_files(files)
		raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage="standard_1005")
		epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
		X, y = epochs_to_Xy(epochs)
		# Ensure both classes exist and there are enough samples per class
		classes, counts = np.unique(y, return_counts=True)
		if classes.size < 2 or counts.min() < n_splits:
			return float("nan")
		pipeline = build_csp_pipeline(n_components=6, classifier="lda")
		cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
		scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		return float(scores.mean())
	except Exception:
		return float("nan")


def holdout_accuracy_experiment(subjects: List[int], run: int, dataset: str, data_dir: str,
								 l_freq: float, h_freq: float, tmin: float, tmax: float,
								 baseline_start: float | None, baseline_end: float | None,
								 decim: int, train_size: float, val_size: float, random_state: int,
								 classifier: str = "lda") -> tuple[float, float, int, int, int]:
	"""Pool subjects for one run, split once into train/val/test, train CSP pipeline, return test acc.

	Returns (val_acc, test_acc, n_train, n_val, n_test). val_acc is nan if val_size==0.
	"""
	X_all: list[np.ndarray] = []
	y_all: list[np.ndarray] = []
	for s in subjects:
		try:
			files = fetch_subject_paths(dataset, int(s), [int(run)], data_dir=data_dir or None)
			raw = raw_from_files(files)
			raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage="standard_1005")
			epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
			X, y = epochs_to_Xy(epochs)
			if X.size == 0 or len(np.unique(y)) < 2:
				continue
			X_all.append(X)
			y_all.append(y)
		except Exception:
			continue
	if not X_all:
		return float("nan"), float("nan"), 0, 0, 0
	X = np.concatenate(X_all, axis=0)
	y = np.concatenate(y_all, axis=0)
	# Outer split train+val vs test
	sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - train_size - val_size, random_state=random_state)
	trainval_idx, test_idx = next(sss_outer.split(X, y))
	X_trainval, X_test = X[trainval_idx], X[test_idx]
	y_trainval, y_test = y[trainval_idx], y[test_idx]
	# Inner split train vs val
	if val_size > 0.0:
		rel_val = val_size / (train_size + val_size)
		sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state)
		tr_idx, va_idx = next(sss_inner.split(X_trainval, y_trainval))
		X_train, X_val = X_trainval[tr_idx], X_trainval[va_idx]
		y_train, y_val = y_trainval[tr_idx], y_trainval[va_idx]
	else:
		X_train, y_train = X_trainval, y_trainval
		X_val, y_val = X_trainval[:0], y_trainval[:0]
	# Train pipeline on train only
	pipeline = build_csp_pipeline(n_components=6, classifier=classifier)
	pipeline.fit(X_train, y_train)
	val_acc = float("nan")
	if X_val.shape[0] > 0:
		y_pred_val = pipeline.predict(X_val)
		val_acc = float(accuracy_score(y_val, y_pred_val))
	y_pred_test = pipeline.predict(X_test)
	test_acc = float(accuracy_score(y_test, y_pred_test))
	return val_acc, test_acc, int(X_train.shape[0]), int(X_val.shape[0]), int(X_test.shape[0])


def main() -> None:
	parser = argparse.ArgumentParser(description="mybci-style evaluation across subjects and runs (CSP+LDA, fixed CV)")
	parser.add_argument("--subjects", type=int, nargs="*", help="Subject IDs; default 1..109")
	parser.add_argument("--runs", type=int, nargs="*", default=RUNS_ALL)
	parser.add_argument("--dataset", type=str, default="eegbci")
	parser.add_argument("--data-dir", type=str, default="")
	parser.add_argument("--l-freq", type=float, default=8.0)
	parser.add_argument("--h-freq", type=float, default=30.0)
	parser.add_argument("--tmin", type=float, default=-0.2)
	parser.add_argument("--tmax", type=float, default=2.0)
	parser.add_argument("--baseline-start", type=float, default=None)
	parser.add_argument("--baseline-end", type=float, default=0.0)
	parser.add_argument("--decim", type=int, default=1)
	parser.add_argument("--cv-folds", type=int, default=5)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--quiet", action="store_true", help="Suppress MNE info logs (filter parameters, parallel messages)")
	parser.add_argument("--holdout", action="store_true", help="Use a single train/val/test split per experiment across pooled subjects")
	parser.add_argument("--train-size", type=float, default=0.6)
	parser.add_argument("--val-size", type=float, default=0.2)
	parser.add_argument("--classifier", type=str, default="lda", choices=["lda", "svm", "logreg"])

	args = parser.parse_args()

	# Suppress MNE logging if requested
	if args.quiet:
		try:
			import mne
			mne.set_log_level("WARNING")
		except Exception:
			pass

	subjects = list(args.subjects) if args.subjects else list(range(1, 110))
	runs = list(args.runs)

	# Map experiments to run indices [0..len(runs)-1]
	experiment_to_run = {i: r for i, r in enumerate(runs)}

	if args.holdout:
		print("Using holdout (train/val/test) per experiment across pooled subjects")
		per_exp_test: Dict[int, float] = {}
		for exp_idx, run in experiment_to_run.items():
			val_acc, test_acc, ntr, nv, nts = holdout_accuracy_experiment(
				subjects=subjects,
				run=int(run),
				dataset=args.dataset,
				data_dir=args.data_dir,
				l_freq=args.l_freq,
				h_freq=args.h_freq,
				tmin=args.tmin,
				tmax=args.tmax,
				baseline_start=args.baseline_start,
				baseline_end=args.baseline_end,
				decim=args.decim,
				train_size=float(args.train_size),
				val_size=float(args.val_size),
				random_state=int(args.random_state),
				classifier=str(args.classifier),
			)
			print(f"experiment {exp_idx}: n_train={ntr} n_val={nv} n_test={nts} val_acc={val_acc if not np.isnan(val_acc) else float('nan'):.4f} test_acc={test_acc if not np.isnan(test_acc) else float('nan'):.4f}")
			per_exp_test[exp_idx] = test_acc
		print("\nMean accuracy of the six different experiments (test set):")
		valid = [v for v in per_exp_test.values() if not np.isnan(v)]
		for exp_idx in range(len(runs)):
			mv = float(per_exp_test.get(exp_idx, float('nan')))
			print(f"experiment {exp_idx}:           accuracy = {mv:.4f}")
		if valid:
			print(f"\nMean accuracy of {len(valid)} experiments: {float(np.mean(valid)):.4f}")
		return

	# Default: per-subject CV, grouped by experiment
	exp_to_scores: Dict[int, List[float]] = {i: [] for i in range(len(runs))}
	for exp_idx, run in experiment_to_run.items():
		for s in subjects:
			acc = cv_accuracy_subject_run(
				subject=int(s),
				run=int(run),
				dataset=args.dataset,
				data_dir=args.data_dir,
				l_freq=args.l_freq,
				h_freq=args.h_freq,
				tmin=args.tmin,
				tmax=args.tmax,
				baseline_start=args.baseline_start,
				baseline_end=args.baseline_end,
				decim=args.decim,
				n_splits=args.cv_folds,
				random_state=args.random_state,
			)
			print(f"experiment {exp_idx}: subject {int(s):03d}: accuracy = {acc if not np.isnan(acc) else float('nan'):.1f}")
			exp_to_scores[exp_idx].append(acc)

	print("\nMean accuracy of the six different experiments for all subjects:")
	per_exp_means: Dict[int, float] = {}
	for exp_idx in range(len(runs)):
		vals = np.array(exp_to_scores[exp_idx], dtype=float)
		vals = vals[~np.isnan(vals)]
		mean_val = float(np.mean(vals)) if vals.size else float("nan")
		per_exp_means[exp_idx] = mean_val
		print(f"experiment {exp_idx}:           accuracy = {mean_val:.4f}")

	valid_means = [v for v in per_exp_means.values() if not np.isnan(v)]
	if valid_means:
		grand = float(np.mean(valid_means))
		print(f"\nMean accuracy of {len(valid_means)} experiments: {grand:.4f}")


if __name__ == "__main__":
	main()


