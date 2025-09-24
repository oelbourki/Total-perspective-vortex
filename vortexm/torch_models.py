#!/usr/bin/env python3
"""
Optional PyTorch models and sklearn-compatible wrappers.
Uses GPU if available; falls back to CPU.
"""

from __future__ import annotations

import numpy as np
from typing import Optional
from sklearn.base import BaseEstimator, ClassifierMixin

try:
	import torch
	import torch.nn as nn
	import torch.optim as optim
	from torch.utils.data import DataLoader, TensorDataset
	TORCH_AVAILABLE = True
except Exception:
	TORCH_AVAILABLE = False


class EEGNet(nn.Module):
	def __init__(self, n_channels: int = 64, n_classes: int = 2, sfreq: float = 160.0, F1: int = 8, D: int = 2, F2: int = 16):
		super().__init__()
		self.temporal_conv = nn.Conv2d(1, F1, (1, int(max(4, sfreq // 2))), padding='same')
		self.temporal_bn = nn.BatchNorm2d(F1)
		self.spatial_conv = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1)
		self.spatial_bn = nn.BatchNorm2d(F1 * D)
		self.spatial_pool = nn.AvgPool2d((1, 4))
		self.sep_conv1 = nn.Conv2d(F1 * D, F2, (1, 16), groups=F1 * D, padding=(0, 8))
		self.sep_conv2 = nn.Conv2d(F2, F2, (1, 1))
		self.sep_bn = nn.BatchNorm2d(F2)
		self.sep_pool = nn.AvgPool2d((1, 8))
		self.classifier = nn.Sequential(nn.Dropout(0.5), nn.Linear(F2 * 1, n_classes))

	def forward(self, x):
		x = torch.relu(self.temporal_bn(self.temporal_conv(x)))
		x = torch.relu(self.spatial_bn(self.spatial_conv(x)))
		x = self.spatial_pool(x)
		x = torch.relu(self.sep_bn(self.sep_conv1(x)))
		x = torch.relu(self.sep_conv2(x))
		x = self.sep_pool(x)
		x = x.view(x.size(0), -1)
		return self.classifier(x)


class TorchEEGNetClassifier(BaseEstimator, ClassifierMixin):
	"""Sklearn-compatible wrapper around EEGNet."""

	def __init__(self, n_channels: int = 64, n_classes: int = 2, sfreq: float = 160.0, epochs: int = 20, batch_size: int = 64, lr: float = 1e-3):
		self.n_channels = n_channels
		self.n_classes = n_classes
		self.sfreq = sfreq
		self.epochs = epochs
		self.batch_size = batch_size
		self.lr = lr
		self.model: Optional[nn.Module] = None
		self.device = None

	def fit(self, X: np.ndarray, y: np.ndarray) -> 'TorchEEGNetClassifier':
		if not TORCH_AVAILABLE:
			raise RuntimeError("PyTorch not available")
		X = np.asarray(X)
		y = np.asarray(y).astype(np.int64)
		self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
		self.model = EEGNet(n_channels=self.n_channels, n_classes=self.n_classes, sfreq=self.sfreq).to(self.device)
		X_t = torch.tensor(X, dtype=torch.float32)
		X_t = X_t.unsqueeze(1)  # (N, 1, C, T)
		y_t = torch.tensor(y, dtype=torch.long)
		dl = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True)
		criterion = nn.CrossEntropyLoss()
		opt = optim.Adam(self.model.parameters(), lr=self.lr)
		self.model.train()
		for _ in range(self.epochs):
			for bx, by in dl:
				bx = bx.to(self.device); by = by.to(self.device)
				opt.zero_grad(); logits = self.model(bx); loss = criterion(logits, by); loss.backward(); opt.step()
		return self

	def predict(self, X: np.ndarray) -> np.ndarray:
		proba = self.predict_proba(X)
		return np.argmax(proba, axis=1)

	def predict_proba(self, X: np.ndarray) -> np.ndarray:
		if not TORCH_AVAILABLE or self.model is None:
			raise RuntimeError("Model not fitted or PyTorch not available")
		self.model.eval()
		with torch.no_grad():
			X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1).to(self.device)
			logits = self.model(X_t)
			proba = torch.softmax(logits, dim=1).cpu().numpy()
		return proba



