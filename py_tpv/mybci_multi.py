#!/usr/bin/env python3
from __future__ import annotations

import argparse
from typing import Dict, List

import numpy as np

try:
    from .data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
    from .model import build_csp_pipeline, build_bandpower_pipeline, build_fbcsp_pipeline, build_fast_csp_pipeline
except ImportError:
    try:
        from py_tpv.data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy
        from py_tpv.model import build_csp_pipeline, build_bandpower_pipeline, build_fbcsp_pipeline, build_fast_csp_pipeline
    except Exception:
        import os, sys
        sys.path.append(os.path.dirname(os.path.abspath(__file__)))
        from data import fetch_subject_paths, raw_from_files, preprocess_raw, preprocess_raw_vortex, epoch_motor_imagery, epoch_motor_imagery_vortex, epochs_to_Xy  # type: ignore
        from model import build_csp_pipeline, build_bandpower_pipeline, build_fbcsp_pipeline, build_fast_csp_pipeline  # type: ignore

from sklearn.model_selection import StratifiedKFold, cross_val_score

try:
    import joblib  # for saving models
except Exception:  # pragma: no cover
    joblib = None  # type: ignore


RUNS_ALL: List[int] = [5, 6, 9, 10, 13, 14]
DEFAULT_CLASSIFIERS = ["lda", "svm", "logreg"]


def build_pipeline(pipeline_type: str, classifier: str, sfreq: float | None) -> object:
	p = pipeline_type.strip().lower()
	c = classifier.strip().lower()
	if p == "csp":
		return build_csp_pipeline(n_components=6, classifier=c)
	if p == "bandpower":
		if sfreq is None:
			raise ValueError("bandpower requires sfreq")
		return build_bandpower_pipeline(sfreq=float(sfreq), classifier=c)
	if p == "fbcsp":
		if sfreq is None:
			raise ValueError("fbcsp requires sfreq")
		return build_fbcsp_pipeline(sfreq=float(sfreq), n_components=4, classifier=c, cov_estimator="ledoit_wolf")
	if p == "fast_csp":
		return build_fast_csp_pipeline(n_components=4, classifier=c)
	raise ValueError(f"Unknown pipeline: {pipeline_type}")


def cv_accuracy_subject_run_generic(
	subject: int,
	run: int,
	dataset: str,
	data_dir: str,
	l_freq: float,
	h_freq: float,
	tmin: float,
	tmax: float,
	baseline_start: float | None,
	baseline_end: float | None,
	decim: int,
	n_splits: int,
	random_state: int,
	pipeline_type: str,
	classifier: str,
) -> float:
	"""Compute CV accuracy for one subject and one run with the given pipeline/classifier.

	Returns NaN on any failure.
	"""
	try:
		files = fetch_subject_paths(dataset, int(subject), [int(run)], data_dir=data_dir or None)
		raw = raw_from_files(files)
		
		# Use vortex preprocessing for fast_csp pipeline
		if pipeline_type == "fast_csp":
			raw = preprocess_raw_vortex(raw, l_freq=7.0, h_freq=30.0, montage="biosemi64")
			sfreq = float(raw.info["sfreq"])  # type: ignore[index]
			epochs, _ = epoch_motor_imagery_vortex(raw, tmin=-1.0, tmax=4.0, baseline=None, decim=decim)
		else:
			raw = preprocess_raw(raw, l_freq=l_freq, h_freq=h_freq, montage="standard_1005")
			sfreq = float(raw.info["sfreq"])  # type: ignore[index]
			epochs, _ = epoch_motor_imagery(raw, tmin=tmin, tmax=tmax, baseline=(baseline_start, baseline_end), decim=decim)
		
		X, y = epochs_to_Xy(epochs)
		classes, counts = np.unique(y, return_counts=True)
		if classes.size < 2 or counts.min() < n_splits:
			return float("nan")
		pipe = build_pipeline(pipeline_type, classifier, sfreq)
		cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
		scores = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
		return float(scores.mean())
	except Exception:
		return float("nan")


def main() -> None:
	parser = argparse.ArgumentParser(description="mybci-style report per pipeline/classifier (per-subject CV, grouped by experiment)")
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
	parser.add_argument("--quiet", action="store_true", help="Suppress MNE info logs (filter parameters)")
	parser.add_argument("--pipelines", type=str, default="csp,bandpower,fbcsp,fast_csp", help="Comma-separated from: csp,bandpower,fbcsp,fast_csp")
	parser.add_argument("--classifiers", type=str, default="lda,svm,logreg", help="Classifiers to try per pipeline (comma-separated)")
	parser.add_argument("--grid-search", action="store_true", help="Run GridSearchCV per experiment on pooled subjects")
	parser.add_argument("--random-search", action="store_true", help="Run RandomizedSearchCV per experiment on pooled subjects")
	parser.add_argument("--n-iter", type=int, default=8, help="RandomizedSearchCV n_iter")
	parser.add_argument("--save-top-k", type=int, default=0, help="Save top-K tuned combos (pooled per-experiment best estimators) as joblib")
	parser.add_argument("--save-dir", type=str, default="best_models", help="Directory to save top-K models")

	args = parser.parse_args()

	if args.quiet:
		try:
			import mne
			mne.set_log_level("WARNING")
		except Exception:
			pass

	subjects = list(args.subjects) if args.subjects else list(range(1, 110))
	runs = list(args.runs)
	pipelines = [p.strip().lower() for p in args.pipelines.split(",") if p]
	classifiers = [c.strip().lower() for c in args.classifiers.split(",") if c]
	if not classifiers:
		classifiers = DEFAULT_CLASSIFIERS

	# For each pipeline/classifier combo, print the same mybci-style report
	combo_summaries: list[dict] = []
	tuned_models_store: list[dict] = []
	for pipeline in pipelines:
		for clf in classifiers:
			print("\n" + "=" * 80)
			print(f"PIPELINE: {pipeline}  CLASSIFIER: {clf}")
			print("=" * 80)
			# Map experiments to run indices
			experiment_to_run = {i: r for i, r in enumerate(runs)}
			exp_to_scores: Dict[int, List[float]] = {i: [] for i in range(len(runs))}
			# For tuned scores (pooled per experiment)
			exp_tuned_best: Dict[int, float] = {}
			exp_tuned_estimators: Dict[int, object] = {}
			for exp_idx, run in experiment_to_run.items():
				for s in subjects:
					acc = cv_accuracy_subject_run_generic(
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
						pipeline_type=pipeline,
						classifier=clf,
					)
					print(f"experiment {exp_idx}: subject {int(s):03d}: accuracy = {acc if not np.isnan(acc) else float('nan'):.1f}")
					exp_to_scores[exp_idx].append(acc)
				# Optional: Hyperparameter tuning on pooled subjects for this experiment
				if args.grid_search or args.random_search:
					try:
						files_all = []
						import mne  # local import for dataset helpers
						# Load and pool epochs
						X_all: List[np.ndarray] = []
						y_all: List[np.ndarray] = []
						sfreq: float | None = None
						for s in subjects:
							try:
								f = fetch_subject_paths(args.dataset, int(s), [int(run)], data_dir=args.data_dir or None)
								raw = raw_from_files(f)
								
								# Use vortex preprocessing for fast_csp pipeline
								if pipeline == "fast_csp":
									raw = preprocess_raw_vortex(raw, l_freq=7.0, h_freq=30.0, montage="biosemi64")
									if sfreq is None:
										sfreq = float(raw.info["sfreq"])  # type: ignore[index]
									epochs, _ = epoch_motor_imagery_vortex(raw, tmin=-1.0, tmax=4.0, baseline=None, decim=args.decim)
								else:
									raw = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq, montage="standard_1005")
									if sfreq is None:
										sfreq = float(raw.info["sfreq"])  # type: ignore[index]
									epochs, _ = epoch_motor_imagery(raw, tmin=args.tmin, tmax=args.tmax, baseline=(args.baseline_start, args.baseline_end), decim=args.decim)
								
								X, y = epochs_to_Xy(epochs)
								if X.size and len(np.unique(y)) == 2:
									X_all.append(X)
									y_all.append(y)
							except Exception:
								continue
						if X_all:
							Xp = np.concatenate(X_all, axis=0)
							yp = np.concatenate(y_all, axis=0)
							pipe = build_pipeline(pipeline, clf, sfreq)
							from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
							from sklearn.model_selection import StratifiedKFold
							cv = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.random_state)
							# Parameter grids per pipeline
							param_grid: Dict[str, List] = {}
							if pipeline == "csp":
								if clf == "lda":
									param_grid = {
										"csp__n_components": [4, 6, 8],
										"csp__reg": [1e-3, 1e-2, None],
										"lda__shrinkage": ["auto", None],
									}
								elif clf == "svm":
									param_grid = {
										"csp__n_components": [4, 6, 8],
										"csp__reg": [1e-3, 1e-2, None],
										"clf__C": [0.1, 1.0, 10.0],
									}
								else:  # logreg
									param_grid = {
										"csp__n_components": [4, 6, 8],
										"csp__reg": [1e-3, 1e-2, None],
										"clf__C": [0.1, 1.0, 10.0],
									}
							elif pipeline == "bandpower":
								bands_grid = [
									[(8, 12), (12, 30)],
									[(8, 14), (14, 20), (20, 30)],
								]
								if clf == "lda":
									param_grid = {
										"bandpower__bands": bands_grid,
									}
								elif clf == "svm":
									param_grid = {
										"bandpower__bands": bands_grid,
										"clf__C": [0.1, 1.0, 10.0],
									}
								else:
									param_grid = {
										"bandpower__bands": bands_grid,
										"clf__C": [0.1, 1.0, 10.0],
									}
							elif pipeline == "fbcsp":
								bands_grid = [
									[(8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32)],
									[(8, 14), (14, 20), (20, 26), (26, 32)],
								]
								if clf == "lda":
									param_grid = {
										"fbcsp__bands": bands_grid,
										"fbcsp__n_components": [2, 4, 6],
										"lda__shrinkage": ["auto", None],
									}
								elif clf == "svm":
									param_grid = {
										"fbcsp__bands": bands_grid,
										"fbcsp__n_components": [2, 4, 6],
										"clf__C": [0.1, 1.0, 10.0],
									}
								else:
									param_grid = {
										"fbcsp__bands": bands_grid,
										"fbcsp__n_components": [2, 4, 6],
										"clf__C": [0.1, 1.0, 10.0],
									}
							elif pipeline == "fast_csp":
								if clf == "lda":
									param_grid = {
										"fast_csp__n_components": [2, 4, 6, 8, 10, 12],
										"lda__shrinkage": ["auto", None],
									}
								elif clf == "svm":
									param_grid = {
										"fast_csp__n_components": [2, 4, 6, 8, 10, 12],
										"clf__C": [0.1, 1.0, 10.0, 100.0],
									}
								elif clf == "logreg":
									param_grid = {
										"fast_csp__n_components": [2, 4, 6, 8, 10, 12],
										"clf__C": [0.1, 1.0, 10.0, 100.0],
									}
								elif clf == "random_forest":
									param_grid = {
										"fast_csp__n_components": [2, 4, 6, 8, 10, 12, 16, 20],
										"clf__n_estimators": [50, 100, 200, 300, 500],
										"clf__max_depth": [None, 10, 20, 30, 50],
										"clf__min_samples_split": [2, 5, 10],
										"clf__min_samples_leaf": [1, 2, 4],
										"clf__max_features": ["sqrt", "log2", None],
									}
								else:
									param_grid = {
										"fast_csp__n_components": [2, 4, 6, 8, 10, 12],
									}
							search = GridSearchCV(pipe, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=-1) if args.grid_search else RandomizedSearchCV(pipe, param_distributions=param_grid, n_iter=int(args.n_iter), cv=cv, scoring="accuracy", n_jobs=-1, random_state=args.random_state)
							search.fit(Xp, yp)
							best_score = float(search.best_score_)
							exp_tuned_best[exp_idx] = best_score
							exp_tuned_estimators[exp_idx] = search.best_estimator_
							print(f"[tune] experiment {exp_idx}: best_score={best_score:.4f} best_params={search.best_params_}")
					except Exception as e:
						print(f"[tune] experiment {exp_idx}: tuning failed: {e}")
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
				combo_summaries.append({
					"pipeline": pipeline,
					"classifier": clf,
					"grand_mean": grand,
					"per_experiment_means": per_exp_means,
				})
			else:
				combo_summaries.append({
					"pipeline": pipeline,
					"classifier": clf,
					"grand_mean": float("nan"),
					"per_experiment_means": per_exp_means,
				})

				# If tuning was performed, compute tuned grand mean and optionally store models
				if exp_tuned_best:
					tuned_vals = [v for _, v in sorted(exp_tuned_best.items())]
					tuned_vals = [v for v in tuned_vals if not np.isnan(v)]
					if tuned_vals:
						tuned_grand = float(np.mean(tuned_vals))
						tuned_entry = {
							"pipeline": pipeline,
							"classifier": clf,
							"tuned_grand_mean": tuned_grand,
							"tuned_per_experiment_best": {int(k): float(v) for k, v in exp_tuned_best.items()},
							"estimators": exp_tuned_estimators,
						}
						tuned_models_store.append(tuned_entry)
						print(f"[tune] grand mean across experiments (best scores): {tuned_grand:.4f}")

	# Pick and print the best pipeline by highest grand mean across experiments
	valid_summaries = [c for c in combo_summaries if not np.isnan(c.get("grand_mean", float("nan")))]
	if valid_summaries:
		best = max(valid_summaries, key=lambda c: c["grand_mean"]) 
		print("\n" + "#" * 80)
		print("BEST PIPELINE (by grand mean across experiments)")
		print("#" * 80)
		print(f"pipeline: {best['pipeline']}  classifier: {best['classifier']}  grand_mean: {best['grand_mean']:.4f}")
		for exp_idx in sorted(best["per_experiment_means"].keys()):
			mv = best["per_experiment_means"][exp_idx]
			print(f"  experiment {int(exp_idx)} mean: {mv:.4f}")

	# Save top-K tuned models if requested
	if (args.grid_search or args.random_search) and args.save_top_k and tuned_models_store:
		try:
			from pathlib import Path
			out_dir = Path(args.save_dir)
			out_dir.mkdir(parents=True, exist_ok=True)
			# Rank tuned combos by tuned_grand_mean
			ranked = sorted([t for t in tuned_models_store if not np.isnan(t.get("tuned_grand_mean", float("nan")))], key=lambda t: t["tuned_grand_mean"], reverse=True)
			topk = ranked[: int(args.save_top_k)]
			for idx, entry in enumerate(topk):
				tag = f"{entry['pipeline']}_{entry['classifier']}_rank{idx+1}"
				bundle = {
					"pipeline": entry["pipeline"],
					"classifier": entry["classifier"],
					"tuned_grand_mean": entry["tuned_grand_mean"],
					"tuned_per_experiment_best": entry["tuned_per_experiment_best"],
					# Save estimators per experiment (best per exp)
					"estimators": entry["estimators"],
				}
				if joblib is not None:
					joblib.dump(bundle, out_dir / f"best_{tag}.joblib")
			print(f"Saved top-{len(topk)} tuned bundles to {out_dir}")
		except Exception as e:
			print(f"[save] could not save top models: {e}")


if __name__ == "__main__":
	main()


