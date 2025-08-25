from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

try:
	from .data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
	from .model import build_csp_lda_pipeline, epochs_to_Xy
except ImportError:
	# Fallback when running as a script: python train.py
	from data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
	from model import build_csp_lda_pipeline, epochs_to_Xy


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Train CSP+LDA on EEGBCI MI")
	parser.add_argument("--subject", type=int, default=1, help="EEGBCI subject (1-109)")
	parser.add_argument(
		"--runs",
		type=int,
		nargs="*",
		default=[3, 4, 7, 8, 11, 12],
		help="Runs to use (default MI left/right)",
	)
	parser.add_argument("--l-freq", type=float, default=8.0, help="Low cutoff (Hz)")
	parser.add_argument("--h-freq", type=float, default=30.0, help="High cutoff (Hz)")
	parser.add_argument("--tmin", type=float, default=-0.2, help="Epoch start (s)")
	parser.add_argument("--tmax", type=float, default=2.0, help="Epoch end (s)")
	parser.add_argument("--csp-components", type=int, default=6, help="CSP components")
	parser.add_argument("--cv-folds", type=int, default=5, help="CV folds")
	parser.add_argument("--model-path", type=str, default="simplified_tpv/model.joblib")
	parser.add_argument("--dataset", type=str, default="eegbci", help="eegbci or bnci2014_001")
	parser.add_argument("--data-dir", type=str, default="", help="Local data directory for alt dataset")
	return parser.parse_args()


def main() -> None:
	args = parse_args()

	print(f"Fetching {args.dataset} subject {args.subject} runs {args.runs}…")
	files = fetch_subject_paths(args.dataset, args.subject, args.runs, data_dir=args.data_dir or None)
	print(f"Found {len(files)} files")

	print("Loading and concatenating raw…")
	raw = raw_from_files(files)

	print("Preprocessing (montage + band-pass)…")
	raw = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq)

	print("Epoching motor imagery…")
	epochs, label_map = epoch_motor_imagery(raw, tmin=args.tmin, tmax=args.tmax)
	X, y = epochs_to_Xy(epochs)
	print(f"Epochs: {X.shape}, dtype={X.dtype}, C-contig={X.flags.c_contiguous}")
	print(f"Labels: {np.bincount(y)} (label_map={label_map})")

	print("Building CSP+LDA pipeline…")
	pipeline = build_csp_lda_pipeline(n_components=args.csp_components)

	print(f"Cross-validating ({args.cv_folds} folds)…")
	cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=42)
	scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)
	print("CV accuracies:", np.round(scores, 4))
	print("Mean accuracy:", round(float(scores.mean()), 4))

	print("Fitting on full data and saving model…")
	pipeline.fit(X, y)
	model_path = Path(args.model_path)
	model_path.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump({"pipeline": pipeline, "label_map": label_map}, model_path)
	print(f"Saved: {model_path}")


if __name__ == "__main__":
	main()


