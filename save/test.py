from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

try:
    from .data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from .model import epochs_to_Xy
except ImportError:
    # Fallback when running as a script: python test.py
    from data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from model import epochs_to_Xy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a saved CSP+LDA model on EEGBCI MI runs")
    parser.add_argument("--subject", type=int, required=True, help="EEGBCI subject (1-109)")
    parser.add_argument(
        "--runs",
        type=int,
        nargs="*",
        default=[4, 8, 12],
        help="Test runs (e.g., 4 8 12 complement 3 7 11)",
    )
    parser.add_argument("--model-path", type=str, required=True, help="Path to saved model .joblib")
    parser.add_argument("--l-freq", type=float, default=8.0, help="Low cutoff (Hz)")
    parser.add_argument("--h-freq", type=float, default=30.0, help="High cutoff (Hz)")
    parser.add_argument("--tmin", type=float, default=-0.2, help="Epoch start (s)")
    parser.add_argument("--tmax", type=float, default=2.0, help="Epoch end (s)")
    parser.add_argument("--dataset", type=str, default="eegbci", help="eegbci or bnci2014_001")
    parser.add_argument("--data-dir", type=str, default="", help="Local data directory for alt dataset")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"Loading model from {model_path}…")
    saved = joblib.load(model_path)
    pipeline = saved["pipeline"]
    label_map = saved.get("label_map", {"left": 0, "right": 1})
    print(f"Label map: {label_map}")

    print(f"Fetching EEGBCI subject {args.subject} test runs {args.runs}…")
    files = fetch_subject_paths(args.dataset, args.subject, args.runs, data_dir=args.data_dir or None)
    print(f"Found {len(files)} files")

    print("Loading and concatenating raw…")
    raw = raw_from_files(files)

    print("Preprocessing (montage + band-pass)…")
    raw = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq)

    print("Epoching motor imagery…")
    epochs, _ = epoch_motor_imagery(raw, tmin=args.tmin, tmax=args.tmax)
    X_test, y_test = epochs_to_Xy(epochs)
    print(f"Test epochs: {X_test.shape}, labels: {np.bincount(y_test)}")

    print("Evaluating…")
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["left", "right"]) 

    print("Accuracy:", round(float(acc), 4))
    print("Confusion matrix:\n", cm)
    print("Classification report:\n", report)


if __name__ == "__main__":
    main()


