# Total Perspective Vortex: reading movement from brain signals

[![Tests](https://github.com/oelbourki/Total-perspective-vortex/actions/workflows/tests.yml/badge.svg)](https://github.com/oelbourki/Total-perspective-vortex/actions/workflows/tests.yml)

**A brain-computer interface in Python: from raw EEG recordings to a prediction of which movement a person is making or imagining.** PCA, CSP and an LDA classifier are written from scratch and plugged into scikit-learn.

It uses the public [PhysioNet EEG Motor Movement/Imagery dataset](https://physionet.org/content/eegmmidb/1.0.0/): 109 people, 64 electrodes.

```mermaid
flowchart LR
    A[Raw EEG<br/>64 electrodes] --> B[Band-pass filter<br/>8 to 40 Hz]
    B --> C[Epochs<br/>one per movement]
    C --> D[Band power + PCA]
    C --> E[CSP]
    D --> F[Classifier<br/>SVM, LDA, ...]
    E --> F
    F --> G[Left or right?<br/>Hands or feet?]
```

## What is written from scratch

| Part | File | Checked by |
|---|---|---|
| PCA, from the covariance matrix and its eigenvectors | [`reducers.py`](vortexm/reducers.py) | Same result as scikit-learn |
| CSP (common spatial patterns), which finds the electrode combinations that best separate two classes | [`reducers.py`](vortexm/reducers.py) | Finds the right channels in synthetic signals |
| LDA classifier with shrinkage | [`classifiers.py`](vortexm/classifiers.py) | Same predictions as scikit-learn, without shrinkage |

NumPy and SciPy do the eigenvalue decompositions. MNE loads and filters the recordings.

## Run it

You need Python 3.10 or 3.11 for every optional package. The data is downloaded on first use.

```bash
git clone https://github.com/oelbourki/Total-perspective-vortex.git
cd Total-perspective-vortex
pip install "numpy<2" "scipy<2" "scikit-learn<2" "matplotlib<4" "mne<2" joblib

# Train on one person and one experiment
python -m vortexm.mybci 1 hands_vs_feet__imagery train --reducer csp --classifier lda

# Replay the recording and predict each movement as it arrives
python -m vortexm.mybci 1 hands_vs_feet__imagery predict --realtime

# Evaluate all 109 people on all 6 experiments
python -m vortexm.mybci --reducer csp --classifier lda --quiet-mne
```

The last command saves a table and a chart in `results/`.

The six experiments compare left and right hand, hands and feet, and doing and imagining a movement. Their names are in [`data.py`](vortexm/data.py).

## How accuracy is measured

Every score comes from 10-fold cross-validation: each epoch is predicted by a model that was not trained on it. All experiments have two classes, so guessing gives about 50%.

- **Within one person.** Training and test epochs come from the same recordings. The score does not say how well a model works on a new person.
- **Predict mode** replays epochs the model was trained on. It demonstrates speed, not accuracy.

> **Correction.** Earlier versions of this README reported 62.6% mean accuracy. That command scored the model on its own training data, which gives about 79% even on random noise. The evaluation is fixed and covered by a test. The new results still have to be generated with the command above.

## Tests

```bash
pip install pytest
pytest
```

The tests use synthetic signals, so they need no download.

## Other options

- `--feature-extractor bandpower|welch|advanced`: `advanced` uses wavelets and needs PyWavelets
- `--classifier svm|lda|custom_lda|logistic|random_forest`
- `--dataset bnci2014_001`: a second dataset with 9 people, needs `moabb`
- `train --tune`: grid search over the parameters

---

A project from the [42](https://42.fr) curriculum, by [Otmane El Bourki](https://oelbourki.com). The name comes from Douglas Adams' *The Restaurant at the End of the Universe*.
