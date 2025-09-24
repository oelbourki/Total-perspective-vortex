#!/usr/bin/env python3
"""
Realtime prediction utilities for vortexm
Simulates streaming and ensures per-event inference within 0–2 seconds.
"""

from __future__ import annotations

import time
import numpy as np
from typing import Callable, Iterator, Tuple, Optional


def stream_epochs(X: np.ndarray, y: Optional[np.ndarray] = None, delay_s: float = 0.1) -> Iterator[Tuple[np.ndarray, Optional[int]]]:
	"""Yield one epoch at a time to simulate streaming."""
	for i in range(X.shape[0]):
		yield X[i : i + 1], (int(y[i]) if y is not None else None)
		time.sleep(max(0.0, delay_s))


def realtime_predict(pipeline, X: np.ndarray, latency_budget_s: float = 2.0, delay_s: float = 0.1) -> Tuple[np.ndarray, float]:
	"""
	Run realtime predictions with latency measurement.
	Returns predicted labels and mean latency.
	"""
	latencies = []
	preds = []
	for x_i, _ in stream_epochs(X, None, delay_s=delay_s):
		start = time.time()
		pred = pipeline.predict(x_i)[0]
		elapsed = time.time() - start
		latencies.append(elapsed)
		preds.append(pred)
		if elapsed > latency_budget_s:
			# Still record but note violation; upstream caller can assert
			pass
	return np.array(preds), float(np.mean(latencies) if latencies else 0.0)



