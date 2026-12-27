"""Save the results of a batch evaluation as a CSV file and a chart."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def save_results(results: Dict[str, float], dataset: str, label: str, folder: str = "results") -> List[Path]:
	"""Write <dataset>.csv and <dataset>.png, with one cross-validated accuracy per experiment."""
	out = Path(folder)
	out.mkdir(parents=True, exist_ok=True)

	csv_path = out / f"{dataset}.csv"
	with open(csv_path, "w", newline="") as f:
		writer = csv.writer(f)
		writer.writerow(["experiment", "cv_accuracy", "pipeline"])
		for name, accuracy in results.items():
			writer.writerow([name, f"{accuracy:.4f}", label])

	names = [name.replace("__", " / ").replace("_", " ") for name in results]
	fig, ax = plt.subplots(figsize=(8, 0.5 * len(names) + 1.6))
	bars = ax.barh(names, [100 * accuracy for accuracy in results.values()], color="#1A5FA8")
	ax.bar_label(bars, fmt="%.1f%%", padding=4)
	ax.axvline(50, color="#6A6A6A", linestyle="--", linewidth=1)
	ax.text(50, -0.75, "chance", color="#6A6A6A", ha="center", va="center", fontsize=9)
	ax.set_xlim(0, 100)
	ax.invert_yaxis()
	ax.set_xlabel("Mean cross-validated accuracy (%)")
	ax.set_title(f"{dataset}: {label}", loc="left")
	ax.spines[["top", "right"]].set_visible(False)
	png_path = out / f"{dataset}.png"
	fig.savefig(png_path, dpi=150, bbox_inches="tight")
	plt.close(fig)
	return [csv_path, png_path]
