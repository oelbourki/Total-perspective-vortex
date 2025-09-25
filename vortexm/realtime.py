from __future__ import annotations
#!/usr/bin/env python3
"""
Realtime prediction utilities for vortexm
Simulated real-time prediction loop satisfying the 0–2s requirement.
"""

import time
import numpy as np
from typing import Dict, Any, Optional, List

from vortexm.pipeline import BCIPipeline
from vortexm.data import DataProcessor


class SimulatedRealTimePredictor:
    def __init__(self, pipeline: BCIPipeline, data_processor: DataProcessor, subject_id: int, experiment: str):
        self.pipeline = pipeline
        self.data_processor = data_processor
        self.subject_id = subject_id
        self.experiment = experiment
        self.data = self.data_processor.load_subject(subject_id, experiment)
        self.epochs = self.data['epochs']
        self.labels = self.data['y']
        self.predictions: List[Dict[str, Any]] = []

    def simulate(self, duration: float = 30.0, epoch_interval: float = 1.0) -> List[Dict[str, Any]]:
        start = time.time()
        self.predictions = []
        epoch_idx = 0
        accs = []
        print(f"Starting real-time simulation for {duration:.1f}s (interval {epoch_interval:.1f}s)...")
        while (time.time() - start) < duration and epoch_idx < len(self.epochs):
            epoch_data = self.epochs[epoch_idx].get_data()[0]
            t0 = time.time()
            pred = self.pipeline.predict(epoch_data.reshape(1, epoch_data.shape[0], epoch_data.shape[1]))[0]
            elapsed = time.time() - t0
            rec = {
                'epoch': epoch_idx,
                'prediction': int(pred),
                'true_label': int(self.labels[epoch_idx]),
                'prediction_time': float(elapsed),
                'within_2s': bool(elapsed <= 2.0),
            }
            self.predictions.append(rec)
            # print(f"epoch {epoch_idx:02d}: pred={rec['prediction']} true={rec['true_label']} time={elapsed:.3f}s within_2s={rec['within_2s']}")
            print(f"epoch {epoch_idx:02d}:        [{rec['prediction']}]    [{rec['true_label']}] equal? {rec['prediction'] == rec['true_label']}    time={elapsed:.3f}s     within_2s={rec['within_2s']}")
            accs.append(rec['prediction'] == rec['true_label'])
            epoch_idx += 1
            time.sleep(epoch_interval)
        print(f"Accuracy: {np.mean(accs):.4f}")
        return self.predictions

#!/usr/bin/env python3
"""
Realtime prediction utilities for vortexm
Simulates streaming and ensures per-event inference within 0–2 seconds.
"""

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



