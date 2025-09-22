#!/usr/bin/env python3
"""
Benchmark pipelines for PyTorch TPV (CSP via sklearn, DL via Lightning).

Usage:
    python -m py_tpv.benchmark --subject 4 --runs 3,4,7,8,11,12
    python -m py_tpv.benchmark --subject 4 --quick
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

# Support running as a module or as a script
try:
	from .data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy
	from .model import build_csp_pipeline, build_classifier, EEGNetLight, build_fbcsp_pipeline
	from .lightning import LightningEEGClassifier, make_dataloaders
except ImportError:  # when invoked as `python py_tpv/benchmark.py`
	try:
		from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy
		from py_tpv.model import build_csp_pipeline, build_classifier, EEGNetLight, build_fbcsp_pipeline
		from py_tpv.lightning import LightningEEGClassifier, make_dataloaders
	except Exception:
		import os, sys
		sys.path.append(os.path.dirname(os.path.abspath(__file__)))
		from data import fetch_subject_paths, raw_from_files, preprocess_raw, epoch_motor_imagery, epochs_to_Xy
		from model import build_csp_pipeline, build_classifier, EEGNetLight, build_fbcsp_pipeline
		from lightning import LightningEEGClassifier, make_dataloaders
import torch

from sklearn.model_selection import StratifiedKFold, cross_val_score


PIPELINES = ["csp", "fbcsp", "dl"]
CLASSIFIERS = ["lda", "svm", "logreg"]  # for csp/fbcsp
QUICK_PIPELINES = ["csp", "fbcsp"]
QUICK_CLASSIFIERS = ["lda", "svm"]


def run_single_test(
    subject: int,
    runs: List[int],
    pipeline_type: str,
    classifier: str,
    dataset: str,
    data_dir: str,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
    montage: str = "standard_1005",
    tmin: float = -0.2,
    tmax: float = 2.0,
    baseline_start: float | None = None,
    baseline_end: float | None = 0.0,
    notch: str = "",
    decim: int = 1,
    csp_components: int = 6,
    random_state: int = 42,
    cv_folds: int = 5,
    max_epochs: int = 20,
    batch_size: int = 64,
    accelerator: str = "auto",
    devices: int | None = None,
) -> Dict[str, Any]:
    print(f"Testing {pipeline_type} + {classifier}...")
    start_time = time.time()

    try:
        files = fetch_subject_paths(dataset, subject, runs, data_dir=data_dir or None)
        raw = raw_from_files(files)

        notch_freqs: List[float] = []
        if notch:
            if notch.lower() in ("50", "60"):
                notch_freqs = [float(notch)]
            else:
                try:
                    notch_freqs = [float(x) for x in notch.split(",") if x]
                except Exception:
                    notch_freqs = []

        raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage=montage, notch_freqs=notch_freqs or None)

        if pipeline_type == "csp":
            pipeline = build_csp_pipeline(n_components=csp_components, classifier=classifier)
            epochs, _ = epoch_motor_imagery(
                raw,
                tmin=tmin,
                tmax=tmax,
                baseline=(baseline_start, baseline_end),
                decim=decim,
            )
            X, y = epochs_to_Xy(epochs)

            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)

        elif pipeline_type == "fbcsp":
            sfreq = float(raw.info["sfreq"])  # type: ignore[index]
            pipeline = build_fbcsp_pipeline(sfreq=sfreq, n_components=4, classifier=classifier, cov_estimator="ledoit_wolf")
            epochs, _ = epoch_motor_imagery(
                raw,
                tmin=tmin,
                tmax=tmax,
                baseline=(baseline_start, baseline_end),
                decim=decim,
            )
            X, y = epochs_to_Xy(epochs)

            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="accuracy", n_jobs=-1)

        elif pipeline_type == "dl":
            # Hold-out validation accuracy using Lightning
            epochs, _ = epoch_motor_imagery(
                raw,
                tmin=tmin,
                tmax=tmax,
                baseline=(baseline_start, baseline_end),
                decim=decim,
            )
            X, y = epochs_to_Xy(epochs)
            n_channels, n_times = X.shape[1], X.shape[2]
            model = EEGNetLight(n_channels=n_channels, n_times=n_times, n_classes=2)
            lit = LightningEEGClassifier(model)
            train_loader, val_loader = make_dataloaders(X, y, batch_size=batch_size, val_split=0.2, seed=random_state)
            import pytorch_lightning as pl
            # Auto-select GPU if available and not explicitly provided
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
            trainer.fit(lit, train_loader, val_loader)
            # Use Lightning's validation for accurate eval (BN/Dropout/device handled)
            val_metrics = trainer.validate(lit, dataloaders=val_loader, verbose=False)
            val_acc = float(val_metrics[0].get("val_acc", np.nan)) if val_metrics else float("nan")
            scores = np.array([val_acc])

        else:
            return {
                "pipeline": pipeline_type,
                "classifier": classifier,
                "accuracy": None,
                "std": None,
                "time": None,
                "error": f"Pipeline {pipeline_type} not supported",
            }

        elapsed = time.time() - start_time
        return {
            "pipeline": pipeline_type,
            "classifier": classifier,
            "accuracy": float(scores.mean()),
            "std": float(scores.std()),
            "time": elapsed,
            "n_epochs": len(X),
            "error": None,
        }

    except Exception as e:
        elapsed = time.time() - start_time
        return {
            "pipeline": pipeline_type,
            "classifier": classifier,
            "accuracy": None,
            "std": None,
            "time": elapsed,
            "error": str(e),
        }


def run_benchmark(
    subject: int,
    runs: List[int] | None = None,
    dataset: str = "eegbci",
    data_dir: str = "",
    quick: bool = False,
    **kwargs,
) -> pd.DataFrame:
    if runs is None:
        runs = [3, 4, 7, 8, 11, 12]

    pipelines = QUICK_PIPELINES if quick else PIPELINES
    classifiers = QUICK_CLASSIFIERS if quick else CLASSIFIERS

    results = []
    total_combinations = len(pipelines) * len(classifiers)
    current = 0

    print(f"Testing {total_combinations} combinations on subject {subject}...")
    print(f"Runs: {runs}")
    print(f"Dataset: {dataset}")
    print()

    for pipeline in pipelines:
        for classifier in classifiers:
            if pipeline == "dl" and classifier not in ("lda", "svm", "logreg"):
                continue
            current += 1
            print(f"[{current}/{total_combinations}] ", end="")
            result = run_single_test(
                subject=subject,
                runs=runs,
                pipeline_type=pipeline,
                classifier=classifier,
                dataset=dataset,
                data_dir=data_dir,
                **kwargs,
            )
            results.append(result)
            if result["error"]:
                print(f"ERROR: {result['error']}")
            else:
                print(f"Accuracy: {result['accuracy']:.3f} ± {result['std']:.3f} ({result['time']:.1f}s)")

    df = pd.DataFrame(results)
    return df


def main():
    parser = argparse.ArgumentParser(description="Benchmark PyTorch TPV")
    parser.add_argument("--subject", type=int, required=True)
    parser.add_argument("--runs", type=str)
    parser.add_argument("--dataset", type=str, default="eegbci")
    parser.add_argument("--data-dir", type=str, default="")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--output", type=str, default="py_benchmark_results.json")
    parser.add_argument("--full", type=int, nargs="?", const=109, help="Benchmark subjects 1..N (default 109) and compute global summary")
    parser.add_argument("--l-freq", type=float, default=8.0)
    parser.add_argument("--h-freq", type=float, default=30.0)
    parser.add_argument("--notch", type=str, default="")
    parser.add_argument("--csp-components", type=int, default=6)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--tmin", type=float, default=-0.2)
    parser.add_argument("--tmax", type=float, default=2.0)
    parser.add_argument("--baseline-start", type=float, default=None)
    parser.add_argument("--baseline-end", type=float, default=0.0)
    parser.add_argument("--decim", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--devices", type=int, default=None)

    args = parser.parse_args()

    runs = None
    if args.runs:
        runs = [int(x.strip()) for x in args.runs.split(",")]

    if args.full:
        # Benchmark all EEGBCI subjects (1..109) and compute global summary
        max_s = int(args.full) if isinstance(args.full, int) else 109
        all_subjects = list(range(1, max_s + 1))
        dfs = []
        for s in all_subjects:
            try:
                df_s = run_benchmark(
                    subject=s,
                    runs=runs,
                    dataset=args.dataset,
                    data_dir=args.data_dir,
                    quick=args.quick,
                    l_freq=args.l_freq,
                    h_freq=args.h_freq,
                    notch=args.notch,
                    csp_components=args.csp_components,
                    cv_folds=args.cv_folds,
                    tmin=args.tmin,
                    tmax=args.tmax,
                    baseline_start=args.baseline_start,
                    baseline_end=args.baseline_end,
                    decim=args.decim,
                    max_epochs=args.max_epochs,
                    batch_size=args.batch_size,
                    random_state=args.random_state,
                    accelerator=args.accelerator,
                    devices=args.devices,
                )
            except Exception as e:
                print(f"Subject {s:03d}: ERROR {e}")
                continue
            df_s["subject"] = s
            dfs.append(df_s)
            # Per-subject summary
            df_sorted_s = df_s.sort_values("accuracy", ascending=False, na_position="last")
            print("\n" + "=" * 80)
            print(f"PYTORCH BENCHMARK RESULTS — Subject {s:03d}")
            print("=" * 80)
            print(df_sorted_s.to_string(index=False, float_format="%.3f"))
            # Save per-subject
            out_s = f"py_benchmark_subject{s:03d}.json"
            with open(out_s, "w") as f:
                json.dump(df_sorted_s.to_dict("records"), f, indent=2)
        if dfs:
            import pandas as pd
            df_all = pd.concat(dfs, ignore_index=True)
            # Global combination means across subjects
            summary = (
                df_all.groupby(["pipeline", "classifier"], dropna=False)["accuracy"]
                .mean()
                .reset_index(name="mean_accuracy")
                .sort_values("mean_accuracy", ascending=False, na_position="last")
            )
            print("\n" + "=" * 80)
            print("PYTORCH GLOBAL BENCHMARK (mean accuracy across subjects)")
            print("=" * 80)
            print(summary.to_string(index=False, float_format="%.3f"))
            with open(args.output, "w") as f:
                json.dump(summary.to_dict("records"), f, indent=2)
            print(f"\nGlobal results saved to {args.output}")
        return

    # Single-subject benchmark (default)
    df = run_benchmark(
        subject=args.subject,
        runs=runs,
        dataset=args.dataset,
        data_dir=args.data_dir,
        quick=args.quick,
        l_freq=args.l_freq,
        h_freq=args.h_freq,
        notch=args.notch,
        csp_components=args.csp_components,
        cv_folds=args.cv_folds,
        tmin=args.tmin,
        tmax=args.tmax,
        baseline_start=args.baseline_start,
        baseline_end=args.baseline_end,
        decim=args.decim,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        random_state=args.random_state,
        accelerator=args.accelerator,
        devices=args.devices,
    )

    df_sorted = df.sort_values("accuracy", ascending=False, na_position="last")
    print("\n" + "=" * 80)
    print("PYTORCH BENCHMARK RESULTS")
    print("=" * 80)
    print(df_sorted.to_string(index=False, float_format="%.3f"))

    results_dict = df_sorted.to_dict("records")
    with open(args.output, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()


