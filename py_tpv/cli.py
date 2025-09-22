from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import joblib
import pytorch_lightning as pl
import torch

try:
	from .data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
	from .model import build_csp_pipeline, build_bandpower_pipeline, EEGNetLight, build_fbcsp_pipeline, build_fast_csp_pipeline
	from .lightning import LightningEEGClassifier, make_dataloaders
except ImportError:
	try:
		from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
		from py_tpv.model import build_csp_pipeline, build_bandpower_pipeline, EEGNetLight, build_fbcsp_pipeline, build_fast_csp_pipeline
		from py_tpv.lightning import LightningEEGClassifier, make_dataloaders
	except Exception:
		import os, sys
		sys.path.append(os.path.dirname(os.path.abspath(__file__)))
		from data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
		from model import build_csp_pipeline, build_bandpower_pipeline, EEGNetLight, build_fbcsp_pipeline, build_fast_csp_pipeline
		from lightning import LightningEEGClassifier, make_dataloaders


RUNS_ALL: List[int] = [5, 6, 9, 10, 13, 14]


def cmd_train(subject: int, runs: List[int], pipeline_type: str, dataset: str, data_dir: str,
			l_freq: float, h_freq: float, montage: str, tmin: float, tmax: float,
			baseline_start: float | None, baseline_end: float | None,
			notch: str, decim: int, max_epochs: int, batch_size: int,
			random_state: int, accelerator: str, devices: int | None, grid_search: bool = False, random_search: bool = False) -> Path:
	files = fetch_subject_paths(dataset, subject, runs, data_dir=data_dir or None)
	raw = raw_from_files(files)
	notch_freqs = []
	if notch:
		if notch.lower() in ("50", "60"):
			notch_freqs = [float(notch)]
		else:
			notch_freqs = [float(x) for x in notch.split(",") if x]
	raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage=montage, notch_freqs=notch_freqs or None)
	epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
	X, y = epochs_to_Xy(epochs)

	if pipeline_type == "csp":
		from sklearn.model_selection import StratifiedKFold, cross_val_score
		from .model import build_classifier
		pipeline = build_csp_pipeline(n_components=6, classifier="lda")
		if grid_search or random_search:
			from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
			param_grid = {
				"csp__n_components": [4, 6, 8],
				"lda__shrinkage": ["auto", None],
			}
			cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
			if grid_search:
				pipeline = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
			else:
				pipeline = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=6, cv=cv, scoring="accuracy", n_jobs=-1, random_state=random_state)
		cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
		scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		print(np.round(scores, 4))
		print("cross_val_score:", round(float(scores.mean()), 4))
		pipeline.fit(X, y)
		model_path = Path(f"py_model_subject{subject:02d}.joblib")
		joblib.dump({"pipeline": pipeline}, model_path)
		return model_path
	elif pipeline_type == "bandpower":
		from sklearn.model_selection import StratifiedKFold, cross_val_score
		pipeline = build_bandpower_pipeline(sfreq=float(raw.info["sfreq"]))
		cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
		scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		print(np.round(scores, 4))
		print("cross_val_score:", round(float(scores.mean()), 4))
		pipeline.fit(X, y)
		model_path = Path(f"py_model_subject{subject:02d}.joblib")
		joblib.dump({"pipeline": pipeline}, model_path)
		return model_path
	elif pipeline_type == "fbcsp":
		from sklearn.model_selection import StratifiedKFold, cross_val_score
		# Use multiple narrow bands; estimate sfreq from raw
		sfreq = float(raw.info["sfreq"])  # type: ignore[index]
		pipeline = build_fbcsp_pipeline(sfreq=sfreq, n_components=4, classifier="lda", cov_estimator="ledoit_wolf")
		if grid_search or random_search:
			from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
			bands_grid = [
				[(8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)],
				[(8, 14), (14, 20), (20, 26), (26, 32)],
			]
			param_grid = {
				"fbcsp__bands": bands_grid,
				"fbcsp__n_components": [2, 4, 6],
				"lda__shrinkage": ["auto", None],
			}
			cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
			if grid_search:
				pipeline = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
			else:
				pipeline = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=8, cv=cv, scoring="accuracy", n_jobs=-1, random_state=random_state)
		cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
		scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		print(np.round(scores, 4))
		print("cross_val_score:", round(float(scores.mean()), 4))
		pipeline.fit(X, y)
		model_path = Path(f"py_model_subject{subject:02d}.joblib")
		joblib.dump({"pipeline": pipeline}, model_path)
		return model_path
	elif pipeline_type == "fast_csp":
		from sklearn.model_selection import ShuffleSplit, cross_val_score
		# Use vortex-style preprocessing for fast_csp
		raw = raw_from_files(files)
		raw = preprocess_raw_vortex(raw, l_freq=7.0, h_freq=30.0, montage="biosemi64")
		epochs, _ = epoch_motor_imagery_vortex(raw, tmin=-1.0, tmax=4.0, baseline=None)
		X, y = epochs_to_Xy(epochs)
		
		pipeline = build_fast_csp_pipeline(n_components=4, classifier="random_forest")
		if grid_search or random_search:
			from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
			param_grid = {
				"fast_csp__n_components": [2, 4, 6, 8],
				"clf__n_estimators": [50, 100, 200],
				"clf__max_depth": [None, 10, 20],
			}
			cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=random_state)
			if grid_search:
				pipeline = GridSearchCV(pipeline, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1)
			else:
				pipeline = RandomizedSearchCV(pipeline, param_distributions=param_grid, n_iter=8, cv=cv, scoring="accuracy", n_jobs=-1, random_state=random_state)
		cv = ShuffleSplit(n_splits=10, test_size=0.2, random_state=random_state)
		scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		print(np.round(scores, 4))
		print("cross_val_score:", round(float(scores.mean()), 4))
		pipeline.fit(X, y)
		model_path = Path(f"py_model_subject{subject:02d}.joblib")
		joblib.dump({"pipeline": pipeline}, model_path)
		return model_path
	elif pipeline_type == "dl":
		n_channels, n_times = X.shape[1], X.shape[2]
		backbone = EEGNetLight(n_channels=n_channels, n_times=n_times, n_classes=2)
		lit = LightningEEGClassifier(backbone)
		train_loader, val_loader = make_dataloaders(X, y, batch_size=batch_size, val_split=0.2, seed=random_state)
		# Auto-select GPU if available and not explicitly overridden
		acc = accelerator
		dev = devices
		if accelerator == "auto" and devices is None:
			if torch.cuda.is_available():
				acc = "gpu"
				dev = 1
			else:
				acc = "cpu"
				dev = None
		trainer_kwargs = dict(max_epochs=max_epochs, accelerator=acc)
		if dev is not None:
			trainer_kwargs["devices"] = dev
		trainer = pl.Trainer(**trainer_kwargs)
		trainer.fit(lit, train_loader, val_loader)
		ckpt_path = Path(f"py_model_subject{subject:02d}.ckpt")
		trainer.save_checkpoint(str(ckpt_path))
		return ckpt_path
	else:
		raise ValueError("Unknown pipeline type: choose 'csp', 'bandpower', 'fbcsp', 'fast_csp', or 'dl'")


def _predict_stream(pipeline, X: np.ndarray, y: np.ndarray | None = None, deadline_s: float = 2.0) -> Tuple[float, List[Tuple[int, int, bool, float]]]:
	import time
	results: List[Tuple[int, int, bool, float]] = []
	correct = 0
	N = int(X.shape[0])
	for i in range(N):
		xi = X[i:i+1]
		start = time.perf_counter()
		y_pred = int(pipeline.predict(xi)[0])
		lat = time.perf_counter() - start
		truth = int(y[i]) if y is not None else -1
		ok = (truth == y_pred) if y is not None else True
		if ok:
			correct += 1
		results.append((y_pred, truth, ok, lat))
		if lat > deadline_s:
			print(f"WARNING: prediction latency {lat:.3f}s exceeds {deadline_s:.1f}s")
	acc = (correct / float(N)) if y is not None and N > 0 else float('nan')
	return acc, results


def cmd_predict(subject: int, run: int, dataset: str, data_dir: str, model_path: str, l_freq: float, h_freq: float, montage: str, tmin: float, tmax: float, baseline_start: float | None, baseline_end: float | None, decim: int) -> None:
	files = fetch_subject_paths(dataset, subject, [run], data_dir=data_dir or None)
	raw = raw_from_files(files)
	raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage=montage)
	epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
	X, y = epochs_to_Xy(epochs)
	obj = joblib.load(model_path)
	pipeline = obj["pipeline"] if isinstance(obj, dict) and "pipeline" in obj else obj
	acc, rows = _predict_stream(pipeline, X, y, deadline_s=2.0)
	print("epoch nb: [prediction] [truth] equal? latency(s)")
	for idx, (yp, yt, ok, lat) in enumerate(rows):
		print(f"epoch {idx:02d}:\t[{yp}]\t[{yt}]\t{ok}\t{lat:.3f}")
	print(f"Accuracy: {acc:.4f}")


def main() -> None:
	parser = argparse.ArgumentParser(description="PyTorch TPV CLI")
	parser.add_argument("arg1", nargs="?", help="subject id (int)")
	parser.add_argument("mode", nargs="?", choices=["train", "predict"], help="operation mode")
	parser.add_argument("--dataset", type=str, default="eegbci")
	parser.add_argument("--data-dir", type=str, default="")
	parser.add_argument("--runs", type=int, nargs="*", default=RUNS_ALL)
	parser.add_argument("--pipeline", choices=["csp", "bandpower", "fbcsp", "fast_csp", "dl"], default="csp")
	parser.add_argument("--run", type=int, default=4)
	parser.add_argument("--model-path", type=str, default="")
	parser.add_argument("--l-freq", type=float, default=8.0)
	parser.add_argument("--h-freq", type=float, default=30.0)
	parser.add_argument("--montage", type=str, default="standard_1005")
	parser.add_argument("--tmin", type=float, default=-0.2)
	parser.add_argument("--tmax", type=float, default=2.0)
	parser.add_argument("--baseline-start", type=float, default=None)
	parser.add_argument("--baseline-end", type=float, default=0.0)
	parser.add_argument("--notch", type=str, default="")
	parser.add_argument("--decim", type=int, default=1)
	parser.add_argument("--max-epochs", type=int, default=30)
	parser.add_argument("--batch-size", type=int, default=64)
	parser.add_argument("--random-state", type=int, default=42)
	parser.add_argument("--accelerator", type=str, default="auto")
	parser.add_argument("--devices", type=int, default=None)
	parser.add_argument("--grid-search", action="store_true")
	parser.add_argument("--random-search", action="store_true")

	args = parser.parse_args()
	if args.arg1 is None or args.mode is None:
		parser.error("Provide: <subject> <mode>")
	subject = int(args.arg1)
	if args.mode == "train":
		model_path = cmd_train(
			subject, args.runs, args.pipeline, args.dataset, args.data_dir,
			args.l_freq, args.h_freq, args.montage, args.tmin, args.tmax,
			args.baseline_start, args.baseline_end,
			args.notch, args.decim, args.max_epochs, args.batch_size,
			args.random_state, args.accelerator, args.devices, args.grid_search, args.random_search,
		)
		print(f"Saved model: {model_path}")
	else:
		if not args.model_path:
			parser.error("--model-path required for predict mode")
		cmd_predict(
			subject=subject,
			run=int(args.run),
			dataset=args.dataset,
			data_dir=args.data_dir,
			model_path=args.model_path,
			l_freq=args.l_freq,
			h_freq=args.h_freq,
			montage=args.montage,
			tmin=args.tmin,
			tmax=args.tmax,
			baseline_start=args.baseline_start,
			baseline_end=args.baseline_end,
			decim=args.decim,
		)


if __name__ == "__main__":
	main()


