import mne
import numpy as np
import matplotlib.pyplot as plt

def load_and_visualize_data(file_path, montage='standard_1020', events_file=None):
    """
    Load EEG data, visualize raw data, and optionally load events.
    """
    # Load the raw EEG data file
    raw = mne.io.read_raw_edf(file_path, preload=True)
    raw.set_montage(montage)

    # Load event annotations if provided
    if events_file:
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
    """
    psds, freqs = mne.time_frequency.psd_welch(
        raw_filtered, fmin=frequency_bands[0], fmax=frequency_bands[1], n_fft=int(sfreq * 2)
    )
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
    # Paths to EEG and event files
    eeg_file_path = "physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf"
    event_file_path = "physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf.event"  # Replace with actual event file path

    # Load and visualize raw EEG data with events
    raw = load_and_visualize_data(eeg_file_path, events_file=event_file_path)

    # Preprocess: Filter data to keep useful frequencies (e.g., 0.5-40 Hz)
    filtered_raw = filter_data(raw, l_freq=0.5, h_freq=40)

    # Define frequency bands of interest (e.g., 0.5-40 Hz)
    frequency_band = (0.5, 40)

    # Extract features from filtered data
    extracted_features = extract_features(filtered_raw, sfreq=raw.info['sfreq'], frequency_bands=frequency_band)

    # Plot events and get the event dictionary
    events, event_dict = plot_events(raw)

    # Example: Extract event-related data for a specific event type
    # Replace 'event_id' with a valid event label (e.g., event_dict['Stimulus/S1'])
    tmin, tmax = -0.2, 0.5  # Time range around events in seconds
    for event_label, event_id in event_dict.items():
        epochs = extract_event_related_data(filtered_raw, events, event_id, tmin, tmax)
