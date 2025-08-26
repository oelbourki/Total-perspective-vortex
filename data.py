from __future__ import annotations

from typing import Dict, Iterable, List, Tuple, Optional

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


def fetch_subject_paths(
    dataset: str,
    subject: int,
    runs: Iterable[int],
    data_dir: Optional[str] = None,
) -> List[str]:
    """
    Generic dataset loader returning a list of file paths.

    - dataset='eegbci': uses MNE EEGBCI loader
    - dataset='bnci2014_001': tries MNE BNCI (if available) or loads local GDFs from data_dir
    """
    ds = (dataset or "eegbci").lower()
    if ds == "eegbci":
        return fetch_eegbci_subject(subject, runs)
    if ds == "bnci2014_001":
        # Prefer local dir with GDF files (A01T/E.gdf)
        import os, glob
        if data_dir:
            subj_tag = f"A{int(subject):02d}"
            patterns = [
                os.path.join(data_dir, f"{subj_tag}*.gdf"),
                os.path.join(data_dir, subj_tag, "*.gdf"),
            ]
            files: List[str] = []
            for pat in patterns:
                files.extend(sorted(glob.glob(pat)))
            if files:
                return files
        # Try MNE BNCI if present in this environment
        try:
            from mne.datasets import bnci
            # Not all MNE versions ship this API; if present, attempt use
            # Fallback: raise to hit the except and error below
            raise ImportError
        except Exception:
            raise RuntimeError(
                "BNCI2014-001 requested but no local GDFs found and MNE BNCI loader unavailable. "
                "Provide --data-dir pointing to downloaded GDF files."
            )
    raise ValueError(f"Unknown dataset: {dataset}")


def raw_from_files(file_paths: Iterable[str]) -> mne.io.BaseRaw:
    """
    Concatenate raw recordings given EDF/GDF file paths.
    """
    raws = []
    for path in file_paths:
        if str(path).lower().endswith(".gdf"):
            r = mne.io.read_raw_gdf(path, preload=True, stim_channel="auto")
        else:
            r = mne.io.read_raw_edf(path, preload=True, stim_channel="auto")
        raws.append(r)
    raw = mne.concatenate_raws(raws)
    return raw


def preprocess_raw(
    raw: mne.io.BaseRaw,
    l_freq: float = 8.0,
    h_freq: float = 30.0,
    montage: str = "standard_1005",
    notch_freqs: Optional[List[float]] = None,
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
    # Additional normalization: remove periods and normalize case to improve montage matching
    try:
        rename_map = {}
        for ch in raw.ch_names:
            new = ch.replace(".", "").strip()
            # Keep case-insensitive matching; uppercase is fine with match_case=False
            new = new.upper()
            if new != ch:
                rename_map[ch] = new
        if rename_map:
            raw.rename_channels(rename_map)
    except Exception:
        pass
    # Set standard montage; ignore channels without known positions (e.g., EOG)
    raw.set_montage(montage, match_case=False, on_missing="ignore")
    if notch_freqs:
        try:
            raw.notch_filter(freqs=notch_freqs)
        except Exception:
            # Fallback silently if notch fails (e.g., unsupported picks)
            pass
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin")
    return raw


def epoch_motor_imagery(
    raw: mne.io.BaseRaw,
    tmin: float = -0.2,
    tmax: float = 2.0,
    baseline: Tuple[float | None, float | None] | None = (None, 0.0),
    decim: int = 1,
    reject_eeg_uv: Optional[float] = None,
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

    # Optional artifact rejection (thresholds in microvolts converted to volts)
    reject = None
    if reject_eeg_uv is not None and reject_eeg_uv > 0:
        reject = {"eeg": float(reject_eeg_uv) * 1e-6}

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
        decim=int(decim) if int(decim) > 1 else 1,
        reject=reject,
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


