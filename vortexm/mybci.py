#!/usr/bin/env python3
"""
Unified CLI for the vortexm implementation
Supports: train, predict, aggregate scoring across subjects/experiments.

Examples:
  python mybci.py 4 14 train
  python mybci.py 4 14 predict
  python mybci.py            # aggregate over subjects & experiments
"""

from __future__ import annotations

import sys
import os
import mne
import argparse
import numpy as np
from typing import List, Dict

# Ensure package imports work when run as a script (python vortexm/mybci.py)
if __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vortexm.data import DataProcessor
from vortexm.pipeline import BCIPipeline
from vortexm.realtime import SimulatedRealTimePredictor
from vortexm.hyperparameter_tuner import tune


def run_train(subject_id: int, experiment_key: str, visualize: bool = False,
              feature_extractor: str = 'bandpower', reducer: str = 'pca',
              classifier: str = 'svm', n_components: int = 4, jobs: int = 1) -> None:
	data = DataProcessor().load_subject(subject_id, experiment_key)
	if visualize:
		DataProcessor().visualize(data)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor=feature_extractor, reducer=reducer, classifier=classifier, n_components=n_components, sfreq=data['sfreq'], use_advanced_features=(feature_extractor == 'advanced'))
	pipeline.fit(X, y)
	scores = pipeline.cross_validate(X, y, cv=10, n_jobs=jobs)
	pipeline.save(f"pipeline_{subject_id}_{experiment_key}_{feature_extractor}_{reducer}_{classifier}_{n_components}.joblib")
	print(np.array2string(scores, precision=4))
	print(f"cross_val_score: {scores.mean():.4f}")


def run_predict(subject_id: int, experiment_key: str, realtime: bool = False, visualize: bool = False,
                feature_extractor: str = 'bandpower', reducer: str = 'pca', classifier: str = 'svm',
                n_components: int = 4) -> None:
	data = DataProcessor().load_subject(subject_id, experiment_key)
	if visualize:
		DataProcessor().visualize(data)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor=feature_extractor, reducer=reducer, classifier=classifier, n_components=n_components, sfreq=data['sfreq'], use_advanced_features=(feature_extractor == 'advanced'))
	pipeline.fit(X, y)
	preds = pipeline.predict(X)
	correct = preds == y
	for i in range(len(y)):
		print(f"epoch {i:02d}:        [{int(preds[i])}]    [{int(y[i])}] equal? {bool(correct[i])}")
	acc = correct.mean()
	print(f"Accuracy: {acc:.4f}")
	if realtime:
		print("\nRunning real-time simulation...")
		rtp = SimulatedRealTimePredictor(pipeline, DataProcessor(), subject_id, experiment_key)
		rtp.simulate(duration=10.0, epoch_interval=1.0)


def run_aggregate(subject_ids: List[int], experiments: List[str], use_cv: bool = False,
                  feature_extractor: str = 'bandpower', reducer: str = 'pca', classifier: str = 'svm',
                  n_components: int = 4, jobs: int = 1) -> Dict[str, float]:
	dp = DataProcessor()
	results: Dict[str, List[float]] = {exp: [] for exp in experiments}
	from sklearn.model_selection import train_test_split
	for exp in experiments:
		for sid in subject_ids:
			try:
				data = dp.load_subject(sid, exp)
			except Exception as e:
				continue
			X, y = data['X'], data['y']
			# Split data: 80% for fitting, 20% for test
			X_train, X_test, y_train, y_test = train_test_split(
				X, y, test_size=0.2, random_state=42, shuffle=True, stratify=y if len(np.unique(y)) > 1 else None
			)
			pipeline = BCIPipeline(
				feature_extractor=feature_extractor,
				reducer=reducer,
				classifier=classifier,
				n_components=n_components,
				sfreq=data['sfreq'],
				use_advanced_features=(feature_extractor == 'advanced')
			)
			pipeline.fit(X_train, y_train)
			if use_cv:
				scores = pipeline.cross_validate(X_train, y_train, cv=5, n_jobs=jobs)
				acc = float(scores.mean())
			else:
				acc = float(pipeline.score(X_test, y_test))
			print(f"experiment {exp}: subject {sid:03d}: accuracy = {acc:.4f}")
			results[exp].append(acc)
	# Means per experiment
	for exp in experiments:
		if results[exp]:
			mean_acc = float(np.mean(results[exp]))
			print(f"experiment {exp:}:           accuracy = {mean_acc:.4f}")
	# Final mean
	means = [float(np.mean(results[exp])) for exp in experiments if results[exp]]
	if means:
		overall = float(np.mean(means))
		print(f"\nMean accuracy of {len(experiments)} experiments: {overall:.4f}")
	return {exp: float(np.mean(results[exp])) for exp in experiments if results[exp]}


def parse_args(argv: List[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="vortexm CLI")
	parser.add_argument('subject', nargs='?', type=int)
	parser.add_argument('experiment', nargs='?')
	parser.add_argument('mode', nargs='?')
	parser.add_argument('--aggregate6', action='store_true', help='Aggregate over 6 experiments')
	parser.add_argument('--aggregate4', action='store_true', help='Aggregate over 4 types (marking sheet)')
	parser.add_argument('--realtime', action='store_true', help='Simulate real-time prediction')
	parser.add_argument('--visualize', action='store_true', help='Visualize raw vs filtered and PSD')
	parser.add_argument('--cv', action='store_true', help='Use CV for aggregate scoring (never-learned data)')
	parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning (grid search)')
	parser.add_argument('--quiet-mne', action='store_true', help='Hide MNE loading/filtering logs')
	parser.add_argument('--jobs', type=int, default=24, help='Parallel jobs for cross-validation')
	parser.add_argument('--pipelines', nargs='*', default=None, help='Pipeline presets to evaluate (e.g., pca_svm pca_lda rf)')
	parser.add_argument('--feature-extractor', dest='feature_extractor', type=str, default='bandpower', help='Feature extractor (bandpower|advanced)')
	parser.add_argument('--reducer', type=str, default='pca', help='Dimensionality reducer (pca|csp)')
	parser.add_argument('--classifier', type=str, default='svm', help='Classifier (svm|random_forest|lda)')
	parser.add_argument('--n-components', dest='n_components', type=int, default=4, help='Number of components for reducer')
	# parser.add_argument('--runs', nargs='*', type=int, default=None, help='Directly select EEGBCI runs (3-14). If provided, overrides experiment mapping for data loading')
	return parser.parse_args(argv)


def main(argv: List[str]) -> int:
	args = parse_args(argv)
	# Optionally suppress MNE verbosity
	if bool(getattr(args, 'quiet_mne', False)):
		mne.set_log_level('ERROR')
	if args.subject is not None and args.experiment and args.mode:
		if args.mode == 'train':
			# Optional: evaluate multiple pipeline presets
			if getattr(args, 'pipelines', None):
				data = DataProcessor().load_subject(args.subject, args.experiment, runs=getattr(args, 'runs', None))
				X, y = data['X'], data['y']
				presets = []
				for name in args.pipelines:
					if name == 'pca_svm':
						presets.append(('pca_svm', dict(feature_extractor='bandpower', reducer='pca', classifier='svm')))
					elif name == 'pca_lda':
						presets.append(('pca_lda', dict(feature_extractor='bandpower', reducer='pca', classifier='lda')))
					elif name in ('pca_rf', 'rf'):
						presets.append(('pca_rf', dict(feature_extractor='bandpower', reducer='pca', classifier='random_forest')))
					else:
						print(f"Unknown pipeline preset: {name}")
				results = {}
				for pname, cfg in presets:
					pl = BCIPipeline(**cfg, n_components=getattr(args, 'n_components', 4), sfreq=float(data['sfreq']))
					pl.fit(X, y)
					scores = pl.cross_validate(X, y, cv=getattr(args, 'cv', 10), n_jobs=int(getattr(args, 'jobs', 1)))
					results[pname] = float(scores.mean())
				print("\nPipeline CV means:")
				for k, v in results.items():
					print(f"{k}: {v:.4f}")
				return 0
			# Standard single-pipeline training with configurable components
			run_train(
				args.subject,
                args.experiment,
				visualize=bool(getattr(args, 'visualize', False)),
				feature_extractor=str(getattr(args, 'feature_extractor', 'bandpower')),
				reducer=str(getattr(args, 'reducer', 'pca')),
				classifier=str(getattr(args, 'classifier', 'svm')),
				n_components=int(getattr(args, 'n_components', 4)),
				jobs=int(getattr(args, 'jobs', 18)),
			)
			return 0
		elif args.mode == 'predict':
			run_predict(
				args.subject,
                args.experiment,
				realtime=bool(getattr(args, 'realtime', False)),
				visualize=bool(getattr(args, 'visualize', False)),
			)
			return 0
		elif args.mode == 'train' and bool(getattr(args, 'tune', False)):
			data = DataProcessor().load_subject(args.subject, args.experiment)
			print("Running hyperparameter tuning (svm)...")
			res = tune(data['X'], data['y'], classifier='svm')
			print(f"Best score: {res['best_score']:.4f}")
			print(f"Best params: {res['best_params']}")
			return 0
		else:
			print("Unknown mode; use train or predict")
			return 2
	# Aggregations and defaults
	if args.aggregate6:
		experiments = [
			"left_vs_right__action",
			"left_vs_right__imagery",
			"hands_vs_feet__action",
			"hands_vs_feet__imagery",
			"imagery_vs_action__hands",
			"imagery_vs_action__feet",
		]
		subject_ids = list(range(1, 110))
		run_aggregate(
			subject_ids,
			experiments,
			use_cv=bool(getattr(args, 'cv', False)),
			feature_extractor=str(getattr(args, 'feature_extractor', 'bandpower')),
			reducer=str(getattr(args, 'reducer', 'pca')),
			classifier=str(getattr(args, 'classifier', 'svm')),
			n_components=int(getattr(args, 'n_components', 4)),
			jobs=int(getattr(args, 'jobs', 1)),
		)
		return 0
	elif args.aggregate4:
		experiments = [
			"left_vs_right__action",
			"left_vs_right__imagery",
			"hands_vs_feet__action",
			"hands_vs_feet__imagery",
		]
		subject_ids = list(range(1, 110))
		means = run_aggregate(
			subject_ids,
			experiments,
			use_cv=bool(getattr(args, 'cv', False)),
			feature_extractor=str(getattr(args, 'feature_extractor', 'bandpower')),
			reducer=str(getattr(args, 'reducer', 'pca')),
			classifier=str(getattr(args, 'classifier', 'svm')),
			n_components=int(getattr(args, 'n_components', 4)),
			jobs=int(getattr(args, 'jobs', 1)),
		)
		if means:
			overall = float(np.mean(list(means.values())))
			print(f"\nOverall mean (4 types): {overall:.4f}")
			if overall >= 0.75:
				print("✅ MARKING SHEET THRESHOLD MET: ≥ 75%")
			else:
				print("❌ MARKING SHEET THRESHOLD NOT MET: < 75%")
		return 0
	else:
		# Default: aggregate 6
		experiments = [
			"left_vs_right__action",
			"left_vs_right__imagery",
			"hands_vs_feet__action",
			"hands_vs_feet__imagery",
			"imagery_vs_action__hands",
			"imagery_vs_action__feet",
		]
		subject_ids = list(range(1, 110))
		run_aggregate(
			subject_ids,
			experiments,
			use_cv=bool(getattr(args, 'cv', False)),
			feature_extractor=str(getattr(args, 'feature_extractor', 'bandpower')),
			reducer=str(getattr(args, 'reducer', 'pca')),
			classifier=str(getattr(args, 'classifier', 'svm')),
			n_components=int(getattr(args, 'n_components', 4)),
			jobs=int(getattr(args, 'jobs', 1)),
		)
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))


