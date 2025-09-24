#!/usr/bin/env python3
"""
Download EEGBCI (PhysioNet eegmmidb) data concurrently for multiple subjects.

Defaults:
- Subjects: 1..109
- Runs: 5,6,9,10,13,14 (hands/feet action + imagery runs)
- Data dir: ./data (MNE will create MNE-eegbci-data/files/eegmmidb/1.0.0 under it)

Usage examples:
  python download_eegbci_all.py
  python download_eegbci_all.py --subjects 1-20 --threads 8
  python download_eegbci_all.py --subjects 1,2,3,10 --runs 5,6,9,10,13,14 --data-dir /path/to/data
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

import mne
from mne.datasets import eegbci


def parse_subjects(spec: str) -> List[int]:
    spec = spec.strip()
    if '-' in spec:
        start, end = spec.split('-', 1)
        return list(range(int(start), int(end) + 1))
    parts = [p.strip() for p in spec.split(',') if p.strip()]
    return [int(p) for p in parts]


def parse_runs(spec: str) -> List[int]:
    spec = spec.strip().lower()
    if spec in ("all", "1-14"):
        return list(range(1, 15))
    runs: List[int] = []
    for token in [p.strip() for p in spec.split(',') if p.strip()]:
        if '-' in token:
            a, b = token.split('-', 1)
            runs.extend(list(range(int(a), int(b) + 1)))
        else:
            runs.append(int(token))
    # De-duplicate and sort
    return sorted(set(runs))


def download_one(subject: int, run: int, data_dir: str) -> Tuple[int, int, bool, str]:
    try:
        # Ensure base directory exists
        os.makedirs(data_dir, exist_ok=True)
        # Download this subject/run; MNE will place files under data_dir/MNE-eegbci-data/files/eegmmidb/1.0.0
        eegbci.load_data(subject, run, data_dir, update_path=True)
        return subject, run, True, "ok"
    except Exception as e:
        return subject, run, False, str(e)


def main() -> int:
    parser = argparse.ArgumentParser(description="Concurrent downloader for EEGBCI dataset")
    parser.add_argument("--subjects", default="1-109", help="Subject range or list (e.g., 1-109 or 1,2,3)")
    parser.add_argument("--runs", default="5,6,9,10,13,14", help="Run list/ranges (e.g., 5,6,9 or 1-14 or all)")
    parser.add_argument("--threads", type=int, default=8, help="Number of concurrent download threads")
    parser.add_argument("--data-dir", default="./data", help="Base data directory")
    args = parser.parse_args()

    # Reduce MNE verbosity for cleaner logs
    os.environ.setdefault("MNE_LOGGING_LEVEL", "WARNING")

    subjects = parse_subjects(args.subjects)
    runs = parse_runs(args.runs)

    print(f"Downloading EEGBCI: subjects={subjects[0]}..{subjects[-1]} ({len(subjects)}) runs={runs} threads={args.threads}")
    print(f"Data dir: {os.path.abspath(args.data_dir)}")

    tasks: List[Tuple[int, int]] = []
    for s in subjects:
        for r in runs:
            tasks.append((s, r))

    total = len(tasks)
    completed = 0
    successes = 0

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        future_to_task = {ex.submit(download_one, s, r, args.data_dir): (s, r) for (s, r) in tasks}
        for future in as_completed(future_to_task):
            s, r = future_to_task[future]
            ok = False
            msg = ""
            try:
                _s, _r, ok, msg = future.result()
            except Exception as e:
                ok = False
                msg = str(e)
            completed += 1
            if ok:
                successes += 1
                print(f"[{completed}/{total}] ✅ S{str(s).zfill(3)} R{r}: downloaded")
            else:
                print(f"[{completed}/{total}] ❌ S{str(s).zfill(3)} R{r}: {msg}")

    print(f"Done. Successful downloads: {successes}/{total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


