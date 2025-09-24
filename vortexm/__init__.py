"""
vortexm: Clean BCI toolkit for the Total Perspective Vortex subject.

- Data loading and preprocessing via MNE
- Feature extraction and dimensionality reduction (PCA/CSP)
- sklearn Pipeline integration, CV, scoring, save/load
- Realtime prediction utilities

GPU acceleration is optional for deep models (PyTorch if available).
"""

__all__ = [
	"data",
	"features",
	"reducers",
	"classifiers",
	"pipeline",
	"realtime",
]



