#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np

try:
	from .data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
	from .model import build_csp_pipeline, build_fbcsp_pipeline, build_bandpower_pipeline, build_fast_csp_pipeline
except ImportError:
	try:
		from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
		from py_tpv.model import build_csp_pipeline, build_fbcsp_pipeline, build_bandpower_pipeline, build_fast_csp_pipeline
	except Exception:
		import os, sys
		sys.path.append(os.path.dirname(os.path.abspath(__file__)))
		from data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy  # type: ignore
		from model import build_csp_pipeline, build_fbcsp_pipeline, build_bandpower_pipeline, build_fast_csp_pipeline  # type: ignore

import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, cross_val_score
from sklearn.metrics import accuracy_score
import pandas as pd


RUNS_ALL: List[int] = [3, 4, 7, 8, 11, 12]


def _parse_subjects_arg(subjects: List[int] | None, rng: List[int] | None) -> List[int]:
	if subjects:
		return [int(s) for s in subjects]
	if rng and len(rng) == 2:
		lo, hi = int(rng[0]), int(rng[1])
		return list(range(lo, hi + 1))
	# default: 1..40
	return list(range(1, 41))


def load_epochs_pooled(subject_ids: List[int], runs: List[int], dataset: str, data_dir: str,
						 l_freq: float, h_freq: float, montage: str,
						 tmin: float, tmax: float, baseline_start: float | None, baseline_end: float | None,
						 decim: int, notch: str) -> Tuple[np.ndarray, np.ndarray, float]:
	"""Load, preprocess, epoch, and pool epochs across multiple subjects.

	Returns: X (epochs, C, T), y (0/1), sfreq
	"""
	X_all: List[np.ndarray] = []
	y_all: List[np.ndarray] = []
	sfreq: float | None = None
	notch_freqs: List[float] = []
	if notch:
		try:
			if notch.lower() in ("50", "60"):
				notch_freqs = [float(notch)]
			else:
				notch_freqs = [float(x) for x in notch.split(",") if x]
		except Exception:
			notch_freqs = []
	for s in subject_ids:
		try:
			files = fetch_subject_paths(dataset, int(s), runs, data_dir=data_dir or None)
			raw = raw_from_files(files)
			raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage=montage, notch_freqs=notch_freqs or None)
			if sfreq is None:
				sfreq = float(raw.info["sfreq"])  # type: ignore[index]
			epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
			X, y = epochs_to_Xy(epochs)
			if X.size == 0 or len(np.unique(y)) < 2:
				continue
			X_all.append(X)
			y_all.append(y)
		except Exception:
			# Skip subjects that fail to load/epoch
			continue
	if not X_all:
		raise RuntimeError("No data loaded. Check subjects/runs/dataset availability.")
	Xp = np.concatenate(X_all, axis=0)
	yp = np.concatenate(y_all, axis=0)
	return Xp, yp, float(sfreq if sfreq is not None else 160.0)


def load_epochs_pooled_vortex(subject_ids: List[int], runs: List[int], dataset: str, data_dir: str,
							  l_freq: float, h_freq: float, montage: str,
							  tmin: float, tmax: float, baseline_start: float | None, baseline_end: float | None,
							  decim: int, notch: str) -> Tuple[np.ndarray, np.ndarray, float]:
	"""Load, preprocess, epoch, and pool epochs across multiple subjects using vortex-style preprocessing.

	Returns: X (epochs, C, T), y (0/1), sfreq
	"""
	X_all: List[np.ndarray] = []
	y_all: List[np.ndarray] = []
	sfreq: float | None = None
	notch_freqs: List[float] = []
	if notch:
		try:
			if notch.lower() in ("50", "60"):
				notch_freqs = [float(notch)]
			else:
				notch_freqs = [float(x) for x in notch.split(",") if x]
		except Exception:
			notch_freqs = []
	for s in subject_ids:
		try:
			files = fetch_subject_paths(dataset, int(s), runs, data_dir=data_dir or None)
			raw = raw_from_files(files)
			raw = preprocess_raw_vortex(raw, l_freq=l_freq, h_freq=h_freq, montage=montage, notch_freqs=notch_freqs or None)
			if sfreq is None:
				sfreq = float(raw.info["sfreq"])  # type: ignore[index]
			epochs, _ = epoch_motor_imagery_vortex(raw, tmin=tmin, tmax=tmax, baseline=None, decim=decim)
			X, y = epochs_to_Xy(epochs)
			if X.size == 0 or len(np.unique(y)) < 2:
				continue
			X_all.append(X)
			y_all.append(y)
		except Exception:
			# Skip subjects that fail to load/epoch
			continue
	if not X_all:
		raise RuntimeError("No data loaded. Check subjects/runs/dataset availability.")
	Xp = np.concatenate(X_all, axis=0)
	yp = np.concatenate(y_all, axis=0)
	return Xp, yp, float(sfreq if sfreq is not None else 160.0)


def evaluate_pipelines(
	X: np.ndarray,
	y: np.ndarray,
	sfreq: float,
	train_size: float,
	val_size: float,
	random_state: int,
	cv_folds: int,
	use_bandpower: bool,
	use_csp: bool,
	use_fbcsp: bool,
	use_fast_csp: bool,
	use_dl: bool,
	max_epochs: int,
	batch_size: int,
	accelerator: str,
	devices: int | None,
) -> pd.DataFrame:
	"""Split once into train/val/test and train/evaluate multiple models consistently."""
	# Build a single split shared by all models
	sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=1.0 - train_size - val_size, random_state=random_state)
	# First split: train+val vs test
	trainval_idx, test_idx = next(sss_outer.split(X, y))
	X_trainval, X_test = X[trainval_idx], X[test_idx]
	y_trainval, y_test = y[trainval_idx], y[test_idx]
	# Second split: train vs val from trainval
	if val_size > 0.0:
		rel_val = val_size / (train_size + val_size)
		sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=rel_val, random_state=random_state)
		tr_idx, va_idx = next(sss_inner.split(X_trainval, y_trainval))
		X_train, X_val = X_trainval[tr_idx], X_trainval[va_idx]
		y_train, y_val = y_trainval[tr_idx], y_trainval[va_idx]
	else:
		X_train, y_train = X_trainval, y_trainval
		X_val, y_val = X_trainval[:0], y_trainval[:0]

	results: List[Dict[str, Any]] = []
	common_info = {
		"n_train": int(X_train.shape[0]),
		"n_val": int(X_val.shape[0]),
		"n_test": int(X_test.shape[0]),
	}

	def add_result(model_name: str, classifier: str, cv_scores: np.ndarray | None, test_acc: float | None, extra: Dict[str, Any] | None = None):
		row: Dict[str, Any] = {
			"model": model_name,
			"classifier": classifier,
			"cv_mean": float(np.mean(cv_scores)) if cv_scores is not None and len(cv_scores) else None,
			"cv_std": float(np.std(cv_scores)) if cv_scores is not None and len(cv_scores) else None,
			"test_acc": float(test_acc) if test_acc is not None else None,
		}
		row.update(common_info)
		if extra:
			row.update(extra)
		results.append(row)

	# Classical pipelines
	from sklearn.base import clone
	if use_bandpower:
		for clf_name in ("svm", "lda", "logreg"):
			bp = build_bandpower_pipeline(sfreq=sfreq, classifier=clf_name)
			cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
			cv_scores = cross_val_score(bp, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
			model = clone(bp)
			model.fit(X_train, y_train)
			y_pred = model.predict(X_test)
			add_result("bandpower", clf_name, cv_scores, accuracy_score(y_test, y_pred))

	if use_csp:
		for clf_name in ("lda", "svm", "logreg"):
			csp = build_csp_pipeline(n_components=6, classifier=clf_name)
			cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
			cv_scores = cross_val_score(csp, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
			model = clone(csp)
			model.fit(X_train, y_train)
			y_pred = model.predict(X_test)
			add_result("csp", clf_name, cv_scores, accuracy_score(y_test, y_pred))

	if use_fbcsp:
		for clf_name in ("lda", "svm", "logreg"):
			fb = build_fbcsp_pipeline(sfreq=sfreq, n_components=4, classifier=clf_name, cov_estimator="ledoit_wolf")
			cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
			cv_scores = cross_val_score(fb, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
			model = clone(fb)
			model.fit(X_train, y_train)
			y_pred = model.predict(X_test)
			add_result("fbcsp", clf_name, cv_scores, accuracy_score(y_test, y_pred))

	if use_fast_csp:
		from sklearn.model_selection import ShuffleSplit
		for clf_name in ("random_forest", "lda", "svm", "logreg"):
			fast_csp = build_fast_csp_pipeline(n_components=4, classifier=clf_name)
			cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=random_state)
			cv_scores = cross_val_score(fast_csp, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
			model = clone(fast_csp)
			model.fit(X_train, y_train)
			y_pred = model.predict(X_test)
			add_result("fast_csp", clf_name, cv_scores, accuracy_score(y_test, y_pred))

	# DL model (uses val for early stopping proxy; report val_acc and test_acc)
	if use_dl:
		# Lazy import DL pieces only when requested
		try:
			from .model import EEGNetLight  # type: ignore
			from .lightning import LightningEEGClassifier, make_dataloaders  # type: ignore
		except Exception:
			try:
				from py_tpv.model import EEGNetLight  # type: ignore
				from py_tpv.lightning import LightningEEGClassifier, make_dataloaders  # type: ignore
			except Exception:
				from model import EEGNetLight  # type: ignore
				from lightning import LightningEEGClassifier, make_dataloaders  # type: ignore
		n_channels, n_times = X.shape[1], X.shape[2]
		backbone = EEGNetLight(n_channels=n_channels, n_times=n_times, n_classes=2)
		lit = LightningEEGClassifier(backbone)
		train_loader, val_loader = make_dataloaders(X_train, y_train, batch_size=batch_size, val_split=0.0, seed=random_state)
		# Use provided separate val set if available
		import pytorch_lightning as pl
		acc = accelerator
		dev = devices
		if accelerator == "auto" and devices is None:
			if torch.cuda.is_available():
				acc = "gpu"
				dev = 1
			else:
				acc = "cpu"
				dev = None
		trainer_kwargs = dict(max_epochs=max_epochs, accelerator=acc, logger=False, enable_checkpointing=False, enable_progress_bar=False)
		if dev is not None:
			trainer_kwargs["devices"] = dev
		trainer = pl.Trainer(**trainer_kwargs)
		# If we have a separate val set, use it; otherwise, rely on training metrics
		if X_val.shape[0] > 0:
			val_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_val.astype(np.float32)), torch.from_numpy(y_val.astype(np.int64)))
			val_loader_real = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)
			trainer.fit(lit, train_loader, val_loader_real)
			val_metrics = trainer.validate(lit, dataloaders=val_loader_real, verbose=False)
			val_acc = float(val_metrics[0].get("val_acc", np.nan)) if val_metrics else float("nan")
		else:
			trainer.fit(lit, train_loader)
			val_acc = float("nan")
		# Test evaluation
		lit.eval()
		with torch.no_grad():
			Xt = torch.from_numpy(X_test.astype(np.float32))
			yt = torch.from_numpy(y_test.astype(np.int64))
			logits = lit(Xt)
			y_pred = torch.argmax(logits, dim=1)
			test_acc = float((y_pred == yt).float().mean().item())
		add_result("dl_eegnet", "n/a", None, test_acc, {"val_acc": val_acc})

	return pd.DataFrame(results)


def main() -> None:
	parser = argparse.ArgumentParser(description="Multi-subject pooled training and evaluation")
	parser.add_argument("--subjects", type=int, nargs="*", help="Explicit subject IDs (e.g., 1 2 3)")
	parser.add_argument("--range", type=int, nargs=2, help="Subject ID range inclusive (e.g., 1 40)")
	parser.add_argument("--runs", type=int, nargs="*", default=RUNS_ALL)
	parser.add_argument("--dataset", type=str, default="eegbci")
	parser.add_argument("--data-dir", type=str, default="")
	parser.add_argument("--l-freq", type=float, default=8.0)
	parser.add_argument("--h-freq", type=float, default=30.0)
	parser.add_argument("--montage", type=str, default="standard_1005")
	parser.add_argument("--tmin", type=float, default=-0.2)
	parser.add_argument("--tmax", type=float, default=2.0)
	parser.add_argument("--baseline-start", type=float, default=None)
	parser.add_argument("--baseline-end", type=float, default=0.0)
	parser.add_argument("--decim", type=int, default=1)
	parser.add_argument("--notch", type=str, default="")
	parser.add_argument("--train-size", type=float, default=0.6)
	parser.add_argument("--val-size", type=float, default=0.2)
	parser.add_argument("--cv-folds", type=int, default=5)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--pipelines", type=str, default="bandpower,csp,fbcsp,fast_csp,dl", help="Comma-separated among: bandpower,csp,fbcsp,fast_csp,dl")
	parser.add_argument("--max-epochs", type=int, default=20)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--accelerator", type=str, default="auto")
	parser.add_argument("--devices", type=int, default=None)
	parser.add_argument("--output", type=str, default="py_multisubject_results.json")

	args = parser.parse_args()

	subject_ids = _parse_subjects_arg(args.subjects, args.range)
	flags = {p.strip().lower() for p in args.pipelines.split(",") if p}
	
	# Use vortex-style preprocessing for fast_csp pipeline
	if "fast_csp" in flags:
		X, y, sfreq = load_epochs_pooled_vortex(
			subject_ids=subject_ids,
			runs=list(args.runs),
			dataset=args.dataset,
			data_dir=args.data_dir,
			l_freq=7.0,  # Vortex uses 7-30 Hz
			h_freq=30.0,
			montage="biosemi64",  # Vortex uses biosemi64
			tmin=-1.0,  # Vortex uses -1 to 4 seconds
			tmax=4.0,
			baseline_start=None,  # No baseline correction
			baseline_end=None,
			decim=args.decim,
			notch=args.notch,
		)
	else:
		X, y, sfreq = load_epochs_pooled(
			subject_ids=subject_ids,
			runs=list(args.runs),
			dataset=args.dataset,
			data_dir=args.data_dir,
			l_freq=args.l_freq,
			h_freq=args.h_freq,
			montage=args.montage,
			tmin=args.tmin,
			tmax=args.tmax,
			baseline_start=args.baseline_start,
			baseline_end=args.baseline_end,
			decim=args.decim,
			notch=args.notch,
		)

	df = evaluate_pipelines(
		X=X,
		y=y,
		sfreq=sfreq,
		train_size=float(args.train_size),
		val_size=float(args.val_size),
		random_state=int(args.random_state),
		cv_folds=int(args.cv_folds),
		use_bandpower=("bandpower" in flags),
		use_csp=("csp" in flags),
		use_fbcsp=("fbcsp" in flags),
		use_fast_csp=("fast_csp" in flags),
		use_dl=("dl" in flags),
		max_epochs=int(args.max_epochs),
		batch_size=int(args.batch_size),
		accelerator=args.accelerator,
		devices=args.devices,
	)

	# Print and save
	df_sorted = df.sort_values(["test_acc", "cv_mean"], ascending=False, na_position="last")
	print("\n" + "=" * 80)
	print("MULTI-SUBJECT RESULTS (shared split across all models)")
	print("=" * 80)
	print(df_sorted.to_string(index=False, float_format="%.3f"))
	with open(args.output, "w") as f:
		json.dump(df_sorted.to_dict("records"), f, indent=2)
	# Optional CSV sidecar
	out_csv = Path(args.output).with_suffix(".csv")
	df_sorted.to_csv(out_csv, index=False)
	print(f"\nSaved results to {args.output} and {out_csv}")


if __name__ == "__main__":
	main()


