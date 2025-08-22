### Simplified TPV: EEG Motor Imagery Classification (CSP + LDA)

This is a clean, minimal baseline implementation for the Total Perspective Vortex project, focusing on a practical brain–computer interface (BCI) pipeline using the EEG Motor Movement/Imagery dataset (EEGBCI) via MNE.

It provides an end‑to‑end flow:
- Data fetch and load (MNE EEGBCI)
- Preprocessing (montage, band‑pass filter)
- Epoching from event annotations (left vs. right hand imagery)
- Feature extraction with CSP (Common Spatial Patterns)
- Classification with Linear Discriminant Analysis (LDA)
- Stratified cross‑validation and model saving

---

### Theory (Very Short)

- **EEG bands**: Motor imagery is predominantly represented in the mu/beta bands (~8–30 Hz). We band‑pass in that range to boost signal‑to‑noise for the task.
- **Epoching**: We slice continuous EEG into epochs around labeled events (e.g., T1 = left hand, T2 = right hand). Each epoch is a sample.
- **CSP**: Learns spatial filters maximizing variance for one class while minimizing for the other; highly effective for two‑class motor imagery.
- **LDA**: A simple, strong linear classifier for CSP features. Often a baseline in BCI.

---

### Project Structure

- `data.py`: Data fetching and loading utilities (EEGBCI via MNE)
- `model.py`: Builds the CSP + LDA pipeline
- `train.py`: Command‑line training with cross‑validation and model saving
- `requirements.txt`: Minimal dependencies

---

### Quickstart

1) Create a virtual environment and install deps:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r simplified_tpv/requirements.txt
```

2) Train on a subject (default runs 3,4,7,8,11,12 for left/right hand):

```bash
python -m simplified_tpv.train --subject 1 --model-path simplified_tpv/model_subject01.joblib
```

3) Expected output:
- Cross‑validation accuracy per fold and mean
- Saved model at the given path

You can adjust runs, frequency band, and epoch window via CLI flags.

---

### Notes

- This baseline is intentionally simple and robust. It follows MNE’s EEGBCI tutorial best practices.
- For more classes (feet, etc.), extend label mapping and ensure class balance.
- For real‑time use, replace cross‑val with train/test split by session and stream prediction windows.


