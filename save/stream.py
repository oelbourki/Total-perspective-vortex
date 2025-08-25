from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np

try:
    from .data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from .model import epochs_to_Xy
except ImportError:
    # Fallback when running as a script: python stream.py
    from data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from model import epochs_to_Xy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream (playback) prediction with per-epoch timing")
    parser.add_argument("--subject", type=int, required=True, help="EEGBCI subject (1-109)")
    parser.add_argument(
        "--runs",
        type=int,
        nargs="*",
        default=[4, 8, 12],
        help="Runs to simulate as stream (e.g., 4 8 12)",
    )
    parser.add_argument("--model-path", type=str, required=True, help="Path to saved model .joblib")
    parser.add_argument("--l-freq", type=float, default=8.0, help="Low cutoff (Hz)")
    parser.add_argument("--h-freq", type=float, default=30.0, help="High cutoff (Hz)")
    parser.add_argument("--tmin", type=float, default=-0.2, help="Epoch start (s)")
    parser.add_argument("--tmax", type=float, default=2.0, help="Epoch end (s)")
    parser.add_argument("--dataset", type=str, default="eegbci", help="eegbci or bnci2014_001")
    parser.add_argument("--data-dir", type=str, default="", help="Local data directory for alt dataset")
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional sleep between epochs to mimic acquisition latency (s)",
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=2.0,
        help="Prediction deadline per epoch in seconds (requirement ≤ 2s)",
    )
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

    print(f"Fetching EEGBCI subject {args.subject} runs {args.runs}…")
    files = fetch_subject_paths(args.dataset, args.subject, args.runs, data_dir=args.data_dir or None)
    print(f"Found {len(files)} files")

    print("Loading and concatenating raw…")
    raw = raw_from_files(files)

    print("Preprocessing (montage + band-pass)…")
    raw = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq)

    print("Epoching motor imagery…")
    epochs, _ = epoch_motor_imagery(raw, tmin=args.tmin, tmax=args.tmax)
    X, y = epochs_to_Xy(epochs)
    print(f"Stream epochs: {X.shape}, labels: {np.bincount(y)}")

    # Streaming loop
    correct = 0
    total = X.shape[0]
    for i in range(total):
        x_i = X[i : i + 1]
        y_true = int(y[i])
        start = time.perf_counter()
        y_pred = int(pipeline.predict(x_i)[0])
        elapsed = time.perf_counter() - start
        ok = (y_pred == y_true)
        correct += int(ok)
        print(
            f"epoch {i:02d}:	[{y_pred}]\t[{y_true}]\t{'True' if ok else 'False'}\t{elapsed*1000:.1f} ms"
        )
        if elapsed > args.deadline:
            print(f"WARNING: exceeded per-epoch deadline ({elapsed:.3f}s > {args.deadline:.3f}s)")
        if args.sleep > 0:
            time.sleep(args.sleep)

    acc = correct / max(1, total)
    print(f"Accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()


