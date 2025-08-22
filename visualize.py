from __future__ import annotations

import argparse
from typing import Tuple

import numpy as np
import matplotlib.pyplot as plt

try:
    from .data import fetch_eegbci_subject, raw_from_files, preprocess_raw
except ImportError:
    # Fallback when running as a script: python visualize.py
    from data import fetch_eegbci_subject, raw_from_files, preprocess_raw
import mne


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize EEGBCI raw vs filtered signals and channel-wise PSD"
    )
    parser.add_argument("--subject", type=int, default=1, help="EEGBCI subject (1-109)")
    parser.add_argument(
        "--runs",
        type=int,
        nargs="*",
        default=[3],
        help="Runs to visualize (e.g., 3 4)",
    )
    parser.add_argument("--l-freq", type=float, default=8.0, help="Low cutoff (Hz)")
    parser.add_argument("--h-freq", type=float, default=30.0, help="High cutoff (Hz)")
    parser.add_argument(
        "--montage",
        type=str,
        default="standard_1020",
        help="Montage name (e.g., standard_1020)",
    )
    parser.add_argument(
        "--psd-band",
        type=float,
        nargs=2,
        default=(8.0, 30.0),
        metavar=("FMIN", "FMAX"),
        help="Frequency band for PSD plot",
    )
    parser.add_argument(
        "--show-events",
        action="store_true",
        help="Plot events extracted from annotations",
    )
    return parser.parse_args()


def plot_raw(raw: mne.io.BaseRaw, title: str) -> None:
    raw.plot(title=title)


def plot_events(raw: mne.io.BaseRaw) -> Tuple[np.ndarray, dict]:
    events, event_dict = mne.events_from_annotations(raw)
    print("Event dict:", event_dict)
    mne.viz.plot_events(events, sfreq=raw.info["sfreq"], first_samp=raw.first_samp)
    return events, event_dict


def plot_channel_psd(raw: mne.io.BaseRaw, fmin: float, fmax: float) -> None:
    psd = raw.compute_psd(method="welch", fmin=fmin, fmax=fmax, picks="eeg")
    psds, freqs = psd.get_data(return_freqs=True)  # (n_channels, n_freqs)

    plt.figure(figsize=(10, 5))
    for ch_idx in range(psds.shape[0]):
        plt.semilogy(freqs, psds[ch_idx], alpha=0.6)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB/Hz)")
    plt.title(f"Channel-wise PSD ({fmin:.1f}-{fmax:.1f} Hz)")
    plt.tight_layout()
    plt.show()

    # Aggregate per-channel average power in band
    avg_power = np.mean(psds, axis=1)
    ch_names = [ch for ch in raw.ch_names if ch in psd.ch_names]

    plt.figure(figsize=(12, 4))
    plt.bar(np.arange(len(avg_power)), avg_power)
    plt.xticks(np.arange(len(avg_power)), ch_names, rotation=90)
    plt.ylabel("Average band power")
    plt.title(f"Average PSD per channel ({fmin:.1f}-{fmax:.1f} Hz)")
    plt.tight_layout()
    plt.show()


def main() -> None:
    args = parse_args()

    print(f"Fetching EEGBCI subject {args.subject} runs {args.runs}…")
    files = fetch_eegbci_subject(args.subject, args.runs)
    print(f"Found {len(files)} files")

    print("Loading raw and visualizing…")
    raw = raw_from_files(files)
    try:
        mne.datasets.eegbci.standardize_names(raw)
    except Exception:
        pass
    raw.set_montage(args.montage, match_case=False, on_missing="ignore")
    plot_raw(raw, title="Raw EEG (with annotations)")

    if args.show_events:
        print("Plotting events from annotations…")
        plot_events(raw)

    print(f"Filtering to {args.l_freq}-{args.h_freq} Hz and visualizing…")
    raw_filt = preprocess_raw(raw, l_freq=args.l_freq, h_freq=args.h_freq, montage=args.montage)
    plot_raw(raw_filt, title=f"Filtered EEG ({args.l_freq}-{args.h_freq} Hz)")

    fmin, fmax = args.psd_band
    print(f"Computing and plotting PSD in {fmin}-{fmax} Hz…")
    plot_channel_psd(raw_filt, fmin=fmin, fmax=fmax)


if __name__ == "__main__":
    main()


