from __future__ import annotations

"""
Quick synthetic sanity check: train EEGNetLight to overfit a tiny dataset.
Expected: >95% accuracy within a few epochs.

Usage:
  python -m py_tpv.sanity_check
"""

import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import DataLoader

from .model import EEGNetLight
from .lightning import LightningEEGClassifier, EpochsDataset


def make_synthetic(n_samples: int = 256, n_channels: int = 8, n_times: int = 256, seed: int = 7):
	# Two classes with distinct sinusoid frequencies
	rng = np.random.RandomState(seed)
	X = rng.randn(n_samples, n_channels, n_times).astype(np.float32)
	y = np.zeros(n_samples, dtype=np.int64)
	for i in range(n_samples):
		freq = 10.0 if i < n_samples // 2 else 20.0
		phase = rng.rand() * 2 * np.pi
		sig = np.sin(2 * np.pi * freq * np.arange(n_times) / 256.0 + phase)
		X[i, 0, :] += sig  # embed class signal in channel 0
		y[i] = 0 if i < n_samples // 2 else 1
	return X, y


def main():
	X, y = make_synthetic()
	train_ds = EpochsDataset(X, y)
	train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
	model = EEGNetLight(n_channels=X.shape[1], n_times=X.shape[2], n_classes=2)
	lit = LightningEEGClassifier(model, lr=1e-3)
	acc = "gpu" if torch.cuda.is_available() else "cpu"
	trainer = pl.Trainer(max_epochs=15, accelerator=acc, devices=1 if acc == "gpu" else None, logger=False, enable_checkpointing=False)
	trainer.fit(lit, train_loader)
	# Evaluate on training set
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	lit.to(device)
	lit.eval()
	correct = 0
	with torch.no_grad():
		for xb, yb in train_loader:
			xb = xb.to(device)
			yb = yb.to(device)
			pred = lit(xb).argmax(dim=1)
			correct += int((pred == yb).sum().cpu())
	acc_val = correct / X.shape[0]
	print(f"Sanity training accuracy: {acc_val:.4f}")


if __name__ == "__main__":
	main()


