from __future__ import annotations

import argparse

import numpy as np
import mne

try:
    from .data import fetch_eegbci_subject, raw_from_files, preprocess_raw, epoch_motor_imagery
    from .model import build_csp_lda_pipeline, epochs_to_Xy
except ImportError:
    from data import fetch_eegbci_subject, raw_from_files, preprocess_raw, epoch_motor_imagery
    from model import build_csp_lda_pipeline, epochs_to_Xy


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize CSP spatial patterns as topomaps")
    p.add_argument("--subject", type=int, default=1)
    p.add_argument("--runs", type=int, nargs="*", default=[3, 7, 11])
    p.add_argument("--components", type=int, default=6)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    files = fetch_eegbci_subject(args.subject, args.runs)
    raw = raw_from_files(files)
    raw = preprocess_raw(raw, l_freq=8.0, h_freq=30.0)
    epochs, _ = epoch_motor_imagery(raw, tmin=-0.2, tmax=2.0)
    X, y = epochs_to_Xy(epochs)

    pipeline = build_csp_lda_pipeline(n_components=args.components)
    pipeline.fit(X, y)

    csp = pipeline.named_steps["csp"]
    if not hasattr(csp, "filters_"):
        raise RuntimeError("CSP filters_ not found")

    # Compute patterns as inverse of filters in sensor space (approximate)
    filters = csp.filters_
    patterns = np.linalg.pinv(filters)

    info = epochs.info
    mne.viz.plot_topomap(np.mean(patterns, axis=1), info, show=True)


if __name__ == "__main__":
    main()



