from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
import numpy as np


class EpochsDataset(Dataset):
	def __init__(self, X: np.ndarray, y: np.ndarray):
		self.X = X.astype(np.float32, copy=False)
		self.y = y.astype(np.int64, copy=False)

	def __len__(self) -> int:
		return int(self.X.shape[0])

	def __getitem__(self, idx: int):
		x = self.X[idx]  # (C, T)
		y = self.y[idx]
		return torch.from_numpy(x), torch.tensor(y)


class LightningEEGClassifier(pl.LightningModule):
	def __init__(self, backbone: torch.nn.Module, lr: float = 1e-3):
		super().__init__()
		self.save_hyperparameters(ignore=["backbone"])
		self.backbone = backbone

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.backbone(x)

	def training_step(self, batch, batch_idx):
		x, y = batch
		logits = self(x)
		loss = F.cross_entropy(logits, y)
		acc = (logits.argmax(dim=1) == y).float().mean()
		self.log("train_loss", loss, prog_bar=True)
		self.log("train_acc", acc, prog_bar=True)
		return loss

	def validation_step(self, batch, batch_idx):
		x, y = batch
		logits = self(x)
		loss = F.cross_entropy(logits, y)
		acc = (logits.argmax(dim=1) == y).float().mean()
		self.log("val_loss", loss, prog_bar=True)
		self.log("val_acc", acc, prog_bar=True)

	def configure_optimizers(self):
		return torch.optim.Adam(self.parameters(), lr=self.hparams.lr)


def make_dataloaders(X: np.ndarray, y: np.ndarray, batch_size: int = 64, val_split: float = 0.2, seed: int = 42) -> Tuple[DataLoader, DataLoader]:
	# Simple stratified split
	N = X.shape[0]
	rng = np.random.RandomState(seed)
	indices = np.arange(N)
	rng.shuffle(indices)
	cut = int(N * (1.0 - val_split))
	train_idx, val_idx = indices[:cut], indices[cut:]
	train_ds = EpochsDataset(X[train_idx], y[train_idx])
	val_ds = EpochsDataset(X[val_idx], y[val_idx])
	return DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0), DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)


