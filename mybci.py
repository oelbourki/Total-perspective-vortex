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
import argparse
import numpy as np
from typing import List, Dict

from vortexm.data import DataProcessor
from vortexm.pipeline import BCIPipeline


def run_train(subject_id: int, experiment_key: str) -> None:
	data = DataProcessor().load_subject(subject_id, experiment_key)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor='bandpower', reducer='pca', classifier='svm', n_components=4, sfreq=data['sfreq'])
	pipeline.fit(X, y)
	scores = pipeline.cross_validate(X, y, cv=5)
	print(np.array2string(scores, precision=4))
	print(f"cross_val_score: {scores.mean():.4f}")


def run_predict(subject_id: int, experiment_key: str) -> None:
	data = DataProcessor().load_subject(subject_id, experiment_key)
	X, y = data['X'], data['y']
	pipeline = BCIPipeline(feature_extractor='bandpower', reducer='pca', classifier='svm', n_components=4, sfreq=data['sfreq'])
	pipeline.fit(X, y)
	preds = pipeline.predict(X)
	correct = preds == y
	for i in range(len(y)):
		print(f"epoch {i:02d}:        [{int(preds[i])}]    [{int(y[i])}] equal? {bool(correct[i])}")
	acc = correct.mean()
	print(f"Accuracy: {acc:.4f}")


def run_aggregate(subject_ids: List[int], experiments: List[str]) -> None:
	dp = DataProcessor()
	results: Dict[str, List[float]] = {exp: [] for exp in experiments}
	for exp in experiments:
		for sid in subject_ids:
			try:
				data = dp.load_subject(sid, exp)
			except Exception as e:
				continue
			X, y = data['X'], data['y']
			pipeline = BCIPipeline(feature_extractor='bandpower', reducer='pca', classifier='svm', n_components=4, sfreq=data['sfreq'])
			pipeline.fit(X, y)
			acc = pipeline.score(X, y)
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
		print(f"\nMean accuracy of {len(experiments)} experiments: {float(np.mean(means)):.4f}")


def parse_args(argv: List[str]) -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="vortexm CLI")
	parser.add_argument('subject', nargs='?', type=int)
	parser.add_argument('experiment', nargs='?')
	parser.add_argument('mode', nargs='?')
	return parser.parse_args(argv)


def main(argv: List[str]) -> int:
	args = parse_args(argv)
	if args.subject is not None and args.experiment and args.mode:
		if args.mode == 'train':
			run_train(args.subject, args.experiment)
			return 0
		elif args.mode == 'predict':
			run_predict(args.subject, args.experiment)
			return 0
		else:
			print("Unknown mode; use train or predict")
			return 2
	# Default: aggregate
	experiments = [
		"left_vs_right__action",
		"left_vs_right__imagery",
		"hands_vs_feet__action",
		"hands_vs_feet__imagery",
		"imagery_vs_action__hands",
		"imagery_vs_action__feet",
	]
	subject_ids = list(range(1, 110))
	run_aggregate(subject_ids, experiments)
	return 0


if __name__ == "__main__":
	sys.exit(main(sys.argv[1:]))


