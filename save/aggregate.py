from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List

import joblib
import numpy as np

try:
    from .data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from .model import build_csp_lda_pipeline, epochs_to_Xy
except ImportError:
    # Fallback when running as a script: python aggregate.py
    from data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files, fetch_subject_paths
    from model import build_csp_lda_pipeline, epochs_to_Xy


RUNS: List[int] = [3, 4, 7, 8, 11, 12]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate accuracy across MI run groups and subjects")
    parser.add_argument("--subjects", type=int, nargs="*", default=[1], help="Subjects to evaluate")
    parser.add_argument("--l-freq", type=float, default=8.0, help="Low cutoff (Hz)")
    parser.add_argument("--h-freq", type=float, default=30.0, help="High cutoff (Hz)")
    parser.add_argument("--tmin", type=float, default=-0.2, help="Epoch start (s)")
    parser.add_argument("--tmax", type=float, default=2.0, help="Epoch end (s)")
    parser.add_argument("--dataset", type=str, default="eegbci", help="eegbci or bnci2014_001")
    parser.add_argument("--data-dir", type=str, default="", help="Local data directory for alt dataset")
    parser.add_argument("--csp-components", type=int, default=6, help="CSP components")
    return parser.parse_args()


def evaluate_subject_experiment(
    subject: int,
    test_run: int,
    l_freq: float,
    h_freq: float,
    tmin: float,
    tmax: float,
    n_comp: int,
) -> float:
    """
    Train on all runs except the test_run, then evaluate on test_run.
    Returns accuracy on the held-out run.
    """
    train_runs = [r for r in RUNS if r != test_run]

    # Train
    train_files = fetch_subject_paths(args.dataset, subject, train_runs, data_dir=args.data_dir or None)
    raw_train = preprocess_raw(raw_from_files(train_files), l_freq=l_freq, h_freq=h_freq)
    epochs_train, _ = epoch_motor_imagery(raw_train, tmin=tmin, tmax=tmax)
    X_train, y_train = epochs_to_Xy(epochs_train)
    pipeline = build_csp_lda_pipeline(n_components=n_comp)
    pipeline.fit(X_train, y_train)

    # Test
    test_files = fetch_subject_paths(args.dataset, subject, [test_run], data_dir=args.data_dir or None)
    raw_test = preprocess_raw(raw_from_files(test_files), l_freq=l_freq, h_freq=h_freq)
    epochs_test, _ = epoch_motor_imagery(raw_test, tmin=tmin, tmax=tmax)
    X_test, y_test = epochs_to_Xy(epochs_test)
    acc = float((pipeline.predict(X_test) == y_test).mean())
    return acc


def main() -> None:
    args = parse_args()

    # Per-experiment accuracies across subjects
    experiment_means: Dict[int, float] = {}
    for idx, run in enumerate(RUNS):
        per_subject: Dict[int, float] = {}
        for subject in args.subjects:
            try:
                acc = evaluate_subject_experiment(
                    subject,
                    test_run=run,
                    l_freq=args.l_freq,
                    h_freq=args.h_freq,
                    tmin=args.tmin,
                    tmax=args.tmax,
                    n_comp=args.csp_components,
                )
                per_subject[subject] = acc
                print(f"experiment {idx}: subject {subject:03d}: accuracy = {acc:.4f}")
            except Exception as e:
                print(f"experiment {idx}: subject {subject:03d}: ERROR: {e}")

        if per_subject:
            mean_acc = float(np.mean(list(per_subject.values())))
            experiment_means[idx] = mean_acc
            print(f"experiment {idx}:           accuracy = {mean_acc:.4f}")

    if experiment_means:
        overall = float(np.mean(list(experiment_means.values())))
        print(f"\nMean accuracy of 6 experiments: {overall:.4f}")
        if overall < 0.6:
            print("WARNING: Mean accuracy below 0.60 target")


if __name__ == "__main__":
    main()


