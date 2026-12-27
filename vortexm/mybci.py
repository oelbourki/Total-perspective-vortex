from __future__ import annotations

import sys
import os
import mne
import argparse
import numpy as np
from typing import List, Dict

from vortexm.utils import save
# Ensure package imports work when run as a script (python vortexm/mybci.py)
if __package__ in (None, ""):
	sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vortexm.data import DataProcessor
from vortexm.pipeline import BCIPipeline
from vortexm.realtime import SimulatedRealTimePredictor
from vortexm.hyperparameter_tuner import tune
from vortexm.report import save_results



def run_train(subject_id: int, experiment_key: str, visualize: bool = False,
			  feature_extractor: str = 'bandpower', reducer: str = 'pca',
			  classifier: str = 'svm', n_components: int = 4, jobs: int = 1,
			  dataset: str = 'eegbci') -> None:
	data = DataProcessor(dataset=dataset).load_subject(subject_id, experiment_key)
	if visualize:
		DataProcessor(dataset=dataset).visualize(data)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor=feature_extractor, reducer=reducer, classifier=classifier, n_components=n_components, sfreq=data['sfreq'], use_advanced_features=(feature_extractor == 'advanced'))
	pipeline.fit(X, y)
	scores = pipeline.cross_validate(X, y, cv=10, n_jobs=jobs)
	pipeline.save(f"models/pipeline_{dataset}_{subject_id}_{experiment_key}_{feature_extractor}_{reducer}_{classifier}_{n_components}.joblib")
	print(np.array2string(scores, precision=4))
	print(f"cross_val_score: {scores.mean():.4f}")


def run_predict(subject_id: int, experiment_key: str, realtime: bool = False, visualize: bool = False,
				feature_extractor: str = 'bandpower', reducer: str = 'pca', classifier: str = 'svm',
				n_components: int = 4, dataset: str = 'eegbci') -> None:
	data = DataProcessor(dataset=dataset).load_subject(subject_id, experiment_key)
	if visualize:
		DataProcessor(dataset=dataset).visualize(data)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor=feature_extractor, reducer=reducer, classifier=classifier, n_components=n_components, sfreq=data['sfreq'], use_advanced_features=(feature_extractor == 'advanced'))
	if os.path.exists(f"models/pipeline_{dataset}_{subject_id}_{experiment_key}_{feature_extractor}_{reducer}_{classifier}_{n_components}.joblib"):
		print(f"Loading pipeline from {f'models/pipeline_{dataset}_{subject_id}_{experiment_key}_{feature_extractor}_{reducer}_{classifier}_{n_components}.joblib'}")
		pipeline.load(f"models/pipeline_{dataset}_{subject_id}_{experiment_key}_{feature_extractor}_{reducer}_{classifier}_{n_components}.joblib")
	else:
		print(f"Fitting pipeline...")
		pipeline.fit(X, y)
	if not realtime:
		preds = pipeline.predict(X)
		correct = preds == y
		for i in range(len(y)):
			print(f"epoch {i:02d}:        [{int(preds[i])}]    [{int(y[i])}] equal? {bool(correct[i])}")
		acc = correct.mean()
		print(f"Accuracy on the training epochs: {acc:.4f} (use train mode for the cross-validated score)")
	if realtime:
		print("\nRunning real-time simulation...")
		rtp = SimulatedRealTimePredictor(pipeline, DataProcessor(dataset=dataset), subject_id, experiment_key)
		rtp.simulate(duration=50, epoch_interval=1.0)


def run_aggregate(subject_ids: List[int], experiments: List[str],
				  feature_extractor: str = 'bandpower', reducer: str = 'pca', classifier: str = 'svm',
				  n_components: int = 4, jobs: int = 1, cv_folds: int = 10, dataset: str = 'eegbci') -> Dict[str, float]:
	dp = DataProcessor(dataset=dataset)
	results: Dict[str, List[float]] = {exp: [] for exp in experiments}
	for exp in experiments:
		for sid in subject_ids:
			try:
				data = dp.load_subject(sid, exp)
			except Exception as e:
				print(f"experiment {exp}: subject {sid:03d}: skipped ({e})")
				continue
			X, y = data['X'], data['y']
			pipeline = BCIPipeline(
				feature_extractor=feature_extractor,
				reducer=reducer,
				classifier=classifier,
				n_components=n_components,
				sfreq=data['sfreq'],
				use_advanced_features=(feature_extractor == 'advanced')
			)
			# Scoring on the training epochs would reward overfitting, so only use held-out folds
			acc = float(pipeline.cross_validate(X, y, cv=cv_folds, n_jobs=jobs).mean())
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
	parser.add_argument('--realtime', action='store_true', help='Simulate real-time prediction')
	parser.add_argument('--visualize', action='store_true', help='Visualize raw vs filtered and PSD')
	parser.add_argument('--cv', action='store_true', help='Kept for old commands: cross-validation is always used')
	parser.add_argument('--cv-folds', type=int, default=10, help='Number of CV folds (default: 10)')
	parser.add_argument('--tune', action='store_true', help='Run hyperparameter tuning (grid search)')
	parser.add_argument('--quiet-mne', action='store_true', help='Hide MNE loading/filtering logs')
	parser.add_argument('--jobs', type=int, default=24, help='Parallel jobs for cross-validation')
	parser.add_argument('--dataset', type=str, default='eegbci', help='Dataset (eegbci|bnci2014_001)')
	parser.add_argument('--pipelines', nargs='*', default=None, help='Pipeline presets to evaluate (e.g., pca_svm pca_lda rf)')
	parser.add_argument('--feature-extractor', dest='feature_extractor', type=str, default='bandpower', help='Feature extractor (bandpower|welch|advanced)')
	parser.add_argument('--reducer', type=str, default='pca', help='Dimensionality reducer (pca|csp)')
	parser.add_argument('--classifier', type=str, default='svm', help='Classifier (svm|random_forest|lda|custom_lda)')
	parser.add_argument('--n-components', dest='n_components', type=int, default=4, help='Number of components for reducer')
	# parser.add_argument('--runs', nargs='*', type=int, default=None, help='Directly select EEGBCI runs (3-14). If provided, overrides experiment mapping for data loading')
	return parser.parse_args(argv)


def main(argv: List[str]) -> int:
	args = parse_args(argv)
	# Optionally suppress MNE verbosity
	if bool(getattr(args, 'quiet_mne', False)):
		mne.set_log_level('ERROR')
	if args.subject is not None and args.experiment and args.mode:
		if args.mode == 'train' and not bool(getattr(args, 'tune', False)):
			# Optional: evaluate multiple pipeline presets
			if getattr(args, 'pipelines', None):
				data = DataProcessor(dataset=str(getattr(args, 'dataset', 'eegbci'))).load_subject(args.subject, args.experiment)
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
					scores = pl.cross_validate(X, y, cv=getattr(args, 'cv', 10), n_jobs=int(getattr(args, 'jobs', 20)))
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
				jobs=int(getattr(args, 'jobs', 20)),
				dataset=str(getattr(args, 'dataset', 'eegbci')),
			)
			return 0
		elif args.mode == 'predict':
			run_predict(
				args.subject,
				args.experiment,
				realtime=bool(getattr(args, 'realtime', False)),
				visualize=bool(getattr(args, 'visualize', False)),
				feature_extractor=args.feature_extractor,
				reducer=args.reducer,
				classifier=args.classifier,
				n_components=args.n_components,
				dataset=str(getattr(args, 'dataset', 'eegbci')),
			)
			return 0
		elif args.mode == 'train' and bool(getattr(args, 'tune', False)):
			data = DataProcessor(dataset=str(getattr(args, 'dataset', 'eegbci'))).load_subject(args.subject, args.experiment)
			print(f"Running hyperparameter tuning ({getattr(args, 'classifier', 'svm')})...")
			res = tune(data['X'], data['y'], classifier=str(getattr(args, 'classifier', 'svm')))
			print(f"Best score: {res['best_score']:.4f}")
			print(f"Best params: {res['best_params']}")
			save(res['best_estimator'], f"models/pipeline_{getattr(args, 'dataset', 'eegbci')}_{args.subject}_{args.experiment}_{getattr(args, 'feature_extractor', 'bandpower')}_{getattr(args, 'reducer', 'pca')}_{getattr(args, 'classifier', 'svm')}_{getattr(args, 'n_components', 4)}.joblib")
			return 0
		else:
			print("Unknown mode; use train or predict")
			return 2

	if args.dataset == 'eegbci':
		print("Aggregating over 6 experiments... dataset: eegbci")
		experiments = [
			"left_vs_right__action",
			"left_vs_right__imagery",
			"hands_vs_feet__action",
			"hands_vs_feet__imagery",
			"imagery_vs_action__hands",
			"imagery_vs_action__feet",
		]
		subject_ids = list(range(1, 110))
		# subject_ids = list(range(1, 20))
	elif args.dataset == 'bnci2014_001':
		print("Aggregating over 4 experiments... dataset: bnci2014_001")
		experiments = [
			"left_vs_right",
			"left_vs_feet",
			"right_vs_feet",
			"tongue_vs_feet",
			"left_vs_tongue",
			"right_vs_tongue",
		]
		subject_ids = list(range(1, 10))  # BNCI2014-001 has only 9 subjects
	else:
		raise ValueError(f"Unknown dataset: {args.dataset}")
	results = run_aggregate(
		subject_ids,
		experiments,
		feature_extractor=str(getattr(args, 'feature_extractor', 'bandpower')),
		reducer=str(getattr(args, 'reducer', 'pca')),
		classifier=str(getattr(args, 'classifier', 'svm')),
		n_components=int(getattr(args, 'n_components', 4)),
		jobs=int(getattr(args, 'jobs', 20)),
		dataset=str(getattr(args, 'dataset', 'eegbci')),
		cv_folds=args.cv_folds,
	)
	if results:
		for path in save_results(results, args.dataset, f"{args.reducer} + {args.classifier}"):
			print(f"Saved {path}")
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))


