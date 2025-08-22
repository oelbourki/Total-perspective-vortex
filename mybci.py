from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List

import joblib
import numpy as np

# Support running as a script or as a module
try:
    from .data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files
    from .model import build_csp_lda_pipeline, epochs_to_Xy
except ImportError:
    from data import epoch_motor_imagery, fetch_eegbci_subject, preprocess_raw, raw_from_files
    from model import build_csp_lda_pipeline, epochs_to_Xy


RUNS_ALL: List[int] = [3, 4, 7, 8, 11, 12]


def cmd_train(subject: int, runs: List[int], csp_components: int, cv_folds: int) -> Path:
    files = fetch_eegbci_subject(subject, runs)
    raw = raw_from_files(files)
    raw = preprocess_raw(raw, l_freq=8.0, h_freq=30.0)
    epochs, _ = epoch_motor_imagery(raw, tmin=-0.2, tmax=2.0)
    X, y = epochs_to_Xy(epochs)

    pipeline = build_csp_lda_pipeline(n_components=csp_components)

    # cross_val_score on the whole pipeline
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=1)

    # Match example output style
    print(np.round(scores, 4))
    print("cross_val_score:", round(float(scores.mean()), 4))

    # Fit on full data and save
    pipeline.fit(X, y)
    model_path = Path(f"model_subject{subject:02d}.joblib")
    joblib.dump({"pipeline": pipeline, "label_map": {"left": 0, "right": 1}}, model_path)
    return model_path


def cmd_predict_stream(subject: int, runs: List[int], model_path: Path, deadline_s: float = 2.0) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    saved = joblib.load(model_path)
    pipeline = saved["pipeline"]

    files = fetch_eegbci_subject(subject, runs)
    raw = raw_from_files(files)
    raw = preprocess_raw(raw, l_freq=8.0, h_freq=30.0)
    epochs, _ = epoch_motor_imagery(raw, tmin=-0.2, tmax=2.0)
    X, y = epochs_to_Xy(epochs)

    correct = 0
    total = X.shape[0]
    print("epoch nb: [prediction] [truth] equal?")
    for i in range(total):
        x_i = X[i : i + 1]
        y_true = int(y[i])
        t0 = time.perf_counter()
        y_pred = int(pipeline.predict(x_i)[0])
        elapsed = time.perf_counter() - t0
        # Display labels as 1/2 to match example formatting
        pred_disp = y_pred + 1
        true_disp = y_true + 1
        ok = (y_pred == y_true)
        correct += int(ok)
        print(f"epoch {i:02d}:\t[{pred_disp}]\t[{true_disp}] {str(ok)}")
        if elapsed > deadline_s:
            # Soft warning to surface latency violations
            print(f"(warn: {elapsed:.3f}s > {deadline_s:.3f}s)")

    acc = correct / max(1, total)
    print(f"Accuracy: {acc:.4f}")


def cmd_aggregate(subjects: List[int], csp_components: int) -> None:
    """
    For each of the six runs, train on the other five runs and report held-out accuracy.
    Then print the mean across the six experiments (per the subject examples).
    """
    per_experiment = []
    for exp_idx, test_run in enumerate(RUNS_ALL):
        subject_accs = []
        for subject in subjects:
            train_runs = [r for r in RUNS_ALL if r != test_run]
            # Train
            files_tr = fetch_eegbci_subject(subject, train_runs)
            raw_tr = preprocess_raw(raw_from_files(files_tr), l_freq=8.0, h_freq=30.0)
            epochs_tr, _ = epoch_motor_imagery(raw_tr, tmin=-0.2, tmax=2.0)
            X_tr, y_tr = epochs_to_Xy(epochs_tr)
            pipeline = build_csp_lda_pipeline(n_components=csp_components)
            pipeline.fit(X_tr, y_tr)
            # Test
            files_te = fetch_eegbci_subject(subject, [test_run])
            raw_te = preprocess_raw(raw_from_files(files_te), l_freq=8.0, h_freq=30.0)
            epochs_te, _ = epoch_motor_imagery(raw_te, tmin=-0.2, tmax=2.0)
            X_te, y_te = epochs_to_Xy(epochs_te)
            acc = float((pipeline.predict(X_te) == y_te).mean())
            subject_accs.append(acc)
            print(f"experiment {exp_idx}: subject {subject:03d}: accuracy = {acc:.1f}")
        if subject_accs:
            mean_acc = float(np.mean(subject_accs))
            per_experiment.append(mean_acc)
            print(f"experiment {exp_idx}:           accuracy = {mean_acc:.4f}")

    if per_experiment:
        overall = float(np.mean(per_experiment))
        print(f"\nMean accuracy of 6 experiments: {overall:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MyBCI entry point (train/predict/aggregate)")
    parser.add_argument("arg1", nargs="?", help="subject id (int) or leave empty to aggregate")
    parser.add_argument("arg2", nargs="?", help="run id (int) for predict or ignored for train")
    parser.add_argument("mode", nargs="?", choices=["train", "predict"], help="operation mode")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--csp-components", type=int, default=6)
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--subjects", type=int, nargs="*", default=[1])

    args = parser.parse_args()

    # No positional args: aggregate across six experiments for given subjects
    if args.arg1 is None and args.arg2 is None and args.mode is None:
        cmd_aggregate(subjects=args.subjects, csp_components=args.csp_components)
        return

    # With positional args: subject and run and mode like in examples
    if args.arg1 is None or args.mode is None:
        parser.error("Provide: <subject> <run> <mode> OR no args for aggregate")

    try:
        subject = int(args.arg1)
    except ValueError:
        parser.error("arg1 must be subject id (int)")

    run = None
    if args.arg2 is not None:
        try:
            run = int(args.arg2)
        except ValueError:
            parser.error("arg2 must be run id (int)")

    if args.mode == "train":
        # Train on all default runs
        model_path = cmd_train(subject, RUNS_ALL, args.csp_components, args.cv_folds)
        print(f"Saved model: {model_path}")
    else:
        # Predict on a specific run (stream-like per-epoch output)
        if run is None:
            parser.error("predict mode requires <run> argument")
        # Resolve model path
        model_path = Path(args.model_path) if args.model_path else Path(f"model_subject{subject:02d}.joblib")
        cmd_predict_stream(subject, [run], model_path)


if __name__ == "__main__":
    main()


