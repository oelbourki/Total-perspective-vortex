"""Tests on synthetic signals, so they run without downloading the EEG data."""

import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from vortexm import mybci
from vortexm.classifiers import CustomLDAClassifier
from vortexm.pipeline import BCIPipeline
from vortexm.reducers import CustomCSP, CustomPCA
from vortexm.report import save_results

SFREQ = 160.0


def make_epochs(n_epochs=60, n_channels=8, n_times=320, effect=0.0, seed=0):
	"""Noise epochs. With an effect, each class has a stronger 12 Hz rhythm on its own channel."""
	rng = np.random.default_rng(seed)
	X = rng.normal(size=(n_epochs, n_channels, n_times))
	y = np.tile([1, 2], n_epochs // 2)
	rhythm = np.sin(2 * np.pi * 12 * np.arange(n_times) / SFREQ)
	for epoch, label in zip(X, y):
		epoch[label - 1] += effect * rhythm
	return X, y


def test_pca_matches_sklearn():
	X = np.random.default_rng(0).normal(size=(50, 10)) @ np.diag(np.arange(1, 11))
	ours = CustomPCA(n_components=4).fit(X)
	reference = PCA(n_components=4).fit(X)
	np.testing.assert_allclose(ours.explained_variance_, reference.explained_variance_)
	np.testing.assert_allclose(np.abs(ours.transform(X)), np.abs(reference.transform(X)), atol=1e-8)


def test_lda_matches_sklearn():
	rng = np.random.default_rng(0)
	y = np.tile([1, 2], 50)
	X = rng.normal(size=(100, 5)) + y[:, None] * [1.0, 0.5, 0, 0, 0]
	reference = LinearDiscriminantAnalysis(solver="lsqr").fit(X, y)
	ours = CustomLDAClassifier(shrinkage=0.0).fit(X, y)
	np.testing.assert_array_equal(ours.predict(X), reference.predict(X))


def test_csp_covariance_uses_every_epoch():
	X, y = make_epochs()
	covs = CustomCSP()._class_covariances(X, y, np.array([1, 2]))
	expected = np.mean([np.cov(epoch) for epoch in X[y == 1]], axis=0)
	np.testing.assert_allclose(covs[0], expected)


def test_csp_filters_find_the_informative_channels():
	X, y = make_epochs(effect=2.0)
	csp = CustomCSP(n_components=2).fit(X, y)
	strongest = set(np.abs(csp.filters_).argmax(axis=0))
	assert strongest == {0, 1}


@pytest.mark.parametrize("reducer", ["pca", "csp"])
def test_pipeline_learns_a_real_effect(reducer):
	X, y = make_epochs(effect=1.5)
	pipeline = BCIPipeline(reducer=reducer, classifier="lda", sfreq=SFREQ)
	assert pipeline.cross_validate(X, y, cv=5).mean() > 0.9


def test_csp_option_uses_csp():
	steps = BCIPipeline(reducer="csp")._build().named_steps
	assert isinstance(steps["dimensionality_reducer"], CustomCSP)


def test_batch_score_on_noise_stays_near_chance(monkeypatch):
	"""Scoring on the training epochs gave about 79% on pure noise."""

	class NoiseData:
		def __init__(self, dataset="eegbci"):
			pass

		def load_subject(self, subject_id, experiment):
			X, y = make_epochs(n_channels=64, seed=subject_id)
			return {"X": X, "y": y, "sfreq": SFREQ}

	monkeypatch.setattr(mybci, "DataProcessor", NoiseData)
	result = mybci.run_aggregate(list(range(10)), ["noise"], cv_folds=5)
	assert result["noise"] < 0.6


def test_results_are_saved(tmp_path):
	csv_path, png_path = save_results({"left_vs_right__action": 0.61}, "demo", "csp + lda", folder=str(tmp_path))
	assert "left_vs_right__action,0.6100" in csv_path.read_text()
	assert png_path.stat().st_size > 0
