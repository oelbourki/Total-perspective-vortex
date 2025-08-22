from __future__ import annotations

from typing import Dict, Iterable, List, Tuple

import mne


def fetch_eegbci_subject(
    subject: int,
    runs: Iterable[int] = (3, 4, 7, 8, 11, 12),
) -> List[str]:
    """
    Fetch EEGBCI EDF file paths for a subject and selected runs.

    Default runs correspond to left/right hand motor imagery (MI).
    Returns a list of file paths on disk (downloaded via MNE if missing).
    """
    subject = int(subject)
    runs = list(runs)
    file_paths = mne.datasets.eegbci.load_data(subject, runs)
    return file_paths


def raw_from_files(file_paths: Iterable[str]) -> mne.io.BaseRaw:
    """
    Concatenate raw recordings given EDF file paths.
    """
    raws = [mne.io.read_raw_edf(path, preload=True, stim_channel="auto") for path in file_paths]
    raw = mne.concatenate_raws(raws)
    return raw


def preprocess_raw(
    raw: mne.io.BaseRaw,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
    montage: str = "standard_1020",
) -> mne.io.BaseRaw:
    """
    Basic preprocessing: set montage and band-pass filter to mu/beta (8–30 Hz).
    """
    raw = raw.copy()
    # Standardize EEGBCI channel names to match standard montages (e.g., remove trailing dots)
    try:
        mne.datasets.eegbci.standardize_names(raw)
    except Exception:
        pass
    # Set standard montage; ignore channels without known positions (e.g., EOG)
    raw.set_montage(montage, match_case=False, on_missing="ignore")
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin")
    return raw


def epoch_motor_imagery(
    raw: mne.io.BaseRaw,
    tmin: float = -0.2,
    tmax: float = 2.0,
    baseline: Tuple[float | None, float | None] | None = (None, 0.0),
) -> Tuple[mne.Epochs, Dict[str, int]]:
    """
    Create epochs for left/right hand motor imagery.

    EEGBCI annotations map to events such as T1, T2 (MI left/right). We extract
    events from annotations and build epochs for those labels.
    """
    events, event_id = mne.events_from_annotations(raw)

    # Map standard EEGBCI MI labels when present
    label_map = {}
    for key in event_id.keys():
        lower_key = key.lower()
        if "t1" in lower_key or "left" in lower_key:
            label_map[key] = 1  # left
        elif "t2" in lower_key or "right" in lower_key:
            label_map[key] = 2  # right

    # If no recognizable labels, fall back to any two labels deterministically
    if len(label_map) < 2 and len(event_id) >= 2:
        sorted_keys = sorted(event_id.keys())
        label_map = {sorted_keys[0]: 1, sorted_keys[1]: 2}

    # Build filtered event_id for epochs
    filtered_event_id: Dict[str, int] = {
        k: event_id[k] for k in event_id if k in label_map
    }

    if len(filtered_event_id) < 2:
        raise RuntimeError(
            "Could not find two MI classes (left/right). Check runs or annotations."
        )

    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=filtered_event_id,
        tmin=tmin,
        tmax=tmax,
        baseline=baseline,
        picks="eeg",
        preload=True,
        on_missing="ignore",
    )

    # Re‑label to {0,1}: left=0, right=1 for downstream classifiers
    y = epochs.events[:, -1]
    inv_map = {v: label_map[k] for k, v in filtered_event_id.items()}
    # Now map 1 -> 0 (left), 2 -> 1 (right)
    new_y = []
    for cls in y:
        mapped = inv_map.get(cls)
        if mapped not in (1, 2):
            new_y.append(-1)
        else:
            new_y.append(0 if mapped == 1 else 1)
    epochs.events[:, -1] = new_y

    return epochs, {"left": 0, "right": 1}


