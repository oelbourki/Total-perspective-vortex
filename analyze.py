import os
import mne
import numpy as np
import matplotlib.pyplot as plt

def load_and_visualize_data(file_path_or_paths, montage='standard_1020', events_file=None):
    """
    Load EEG data (single EDF path or list of EDF paths), standardize channel names,
    set montage, and visualize raw data. Optionally load external annotations if a
    valid events file is provided (not required for EEGBCI).
    """
    # Load one or multiple EDF files
    if isinstance(file_path_or_paths, (list, tuple)):
        raws = [mne.io.read_raw_edf(p, preload=True, stim_channel='auto') for p in file_path_or_paths]
        raw = mne.concatenate_raws(raws)
    else:
        raw = mne.io.read_raw_edf(file_path_or_paths, preload=True, stim_channel='auto')

    # Standardize EEGBCI channel names and set montage
    try:
        mne.datasets.eegbci.standardize_names(raw)
    except Exception:
        pass
    raw.set_montage(montage, match_case=False, on_missing='ignore')

    # Load external annotations only if the file exists
    if events_file and os.path.exists(events_file):
        annotations = mne.read_annotations(events_file)
        raw.set_annotations(annotations)
        print(f"Loaded annotations from {events_file}")

    # Plot the raw EEG data with annotations
    raw.plot(title="Raw EEG Data with Events")

    return raw

def filter_data(raw, l_freq=0.5, h_freq=40):
    """
    Apply band-pass filter to keep only useful frequency bands.
    """
    raw_filtered = raw.copy().filter(l_freq=l_freq, h_freq=h_freq)
    raw_filtered.plot(title="Filtered EEG Data with Events")
    return raw_filtered

def extract_features(raw_filtered, sfreq, frequency_bands):
    """
    Extract features such as power spectral density (PSD) for frequency bands.
    Uses Raw.compute_psd (Welch) for compatibility with recent MNE versions.
    """
    psd = raw_filtered.compute_psd(
        method="welch", fmin=frequency_bands[0], fmax=frequency_bands[1], picks="eeg"
    )
    psds, freqs = psd.get_data(return_freqs=True)
    # psds shape: (n_channels, n_freqs)
    avg_psd = np.mean(psds, axis=1)

    # Plot PSD
    plt.figure(figsize=(10, 5))
    plt.semilogy(freqs, psds.T)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Power Spectral Density (dB/Hz)')
    plt.title('Power Spectral Density by Channel')
    plt.show()

    return avg_psd

def plot_events(raw):
    """
    Plot the events on the EEG timeline.
    """
    events, event_dict = mne.events_from_annotations(raw)
    print("Events:", events)
    print("Event Dictionary:", event_dict)

    # Plot events
    mne.viz.plot_events(events, sfreq=raw.info['sfreq'], first_samp=raw.first_samp)
    return events, event_dict

def extract_event_related_data(raw_filtered, events, event_id, tmin, tmax):
    """
    Extract event-related data (epochs) for a specific event type.
    """
    epochs = mne.Epochs(
        raw_filtered, events, event_id, tmin=tmin, tmax=tmax, baseline=None, preload=True
    )
    print(f"Extracted {len(epochs)} epochs for event ID {event_id}")

    # Plot the epochs
    epochs.plot(title=f"Event-Related Data for Event ID {event_id}")

    return epochs

# Main program
if __name__ == "__main__":
    # Demonstration: use EEGBCI subject/runs via MNE (no local file paths needed)
    subject = 1
    runs = [3]  # left/right MI example run; add more runs as needed
    print(f"Fetching EEGBCI subject {subject} runs {runs}…")
    file_paths = mne.datasets.eegbci.load_data(subject, runs)

    # Load and visualize raw EEG data with events from annotations
    raw = load_and_visualize_data(file_paths)

    # Preprocess: Filter data to keep useful frequencies (e.g., 0.5-40 Hz)
    filtered_raw = filter_data(raw, l_freq=0.5, h_freq=40)

    # Define frequency bands of interest (e.g., 0.5-40 Hz)
    frequency_band = (0.5, 40)

    # Extract features from filtered data
    extracted_features = extract_features(filtered_raw, sfreq=raw.info['sfreq'], frequency_bands=frequency_band)

    # Plot events and get the event dictionary
    events, event_dict = plot_events(raw)

    # Example: Extract event-related data for each event type present
    tmin, tmax = -0.2, 0.5  # Time range around events in seconds
    for event_label, event_id in event_dict.items():
        print(f"Extracting epochs for event: {event_label} (id={event_id})")
        epochs = extract_event_related_data(filtered_raw, events, event_id, tmin, tmax)
