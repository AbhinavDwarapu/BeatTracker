import librosa
import numpy as np
from scipy.signal import find_peaks
# Removed config import - using hardcoded values


def find_peak_activations(
    beat_activations, downbeat_activations, algorithm="superflux"
):
    """
    Finds the peaks in the beat and downbeat activations using the specified algorithm.

    Args:
        beat_activations (numpy array): The activations for the beat times
        downbeat_activations (numpy array): The activations for the downbeat times
    """

    if algorithm == "superflux":
        return (
            find_peaks_superflux(beat_activations),
            find_peaks_superflux(
                downbeat_activations, combination_w=1, pre_m=2, post_m=2
            ),
        )
    elif algorithm == "local_optima":
        return (
            find_peaks_local_optima(beat_activations),
            find_peaks_local_optima(downbeat_activations, distance=180, height=0.18),
        )
    else:
        raise ValueError(f"Invalid algorithm: {algorithm}")


def find_peaks_superflux(beat_activations, combination_w=0.2, pre_m=2, post_m=2):
    sample_rate = 44100
    hop_length = 441
    # Parameters fine tuned manually
    pre_max = int(pre_m * sample_rate / hop_length)
    post_max = int(post_m * sample_rate / hop_length)
    pre_avg = int(0.3 * sample_rate / hop_length)
    post_avg = int(0.3 * sample_rate / hop_length)
    delta = 0.1
    combination_width = int(combination_w * sample_rate / hop_length)

    possible_onsets = np.zeros(len(beat_activations))

    for peak in range(len(beat_activations)):
        # Condition 1:
        start = max(0, peak - pre_max)
        end = min(len(beat_activations), peak + post_max + 1)
        if beat_activations[peak] == np.max(beat_activations[start:end]):
            possible_onsets[peak] = 1

        # Condition 2:
        avg_start = max(0, peak - pre_avg)
        avg_end = min(len(beat_activations), peak + post_avg + 1)
        mean_value = np.mean(beat_activations[avg_start:avg_end])

        if beat_activations[peak] >= mean_value + delta:
            possible_onsets[peak] = 1

    final_peaks = np.zeros(len(beat_activations))

    onset_indices = np.where(possible_onsets == 1)[0]

    if len(onset_indices) > 0:
        strongest_peak = onset_indices[0]
        final_peaks[strongest_peak] = 1

        # Condition 3:
        for i in range(1, len(onset_indices)):
            if onset_indices[i] - strongest_peak >= combination_width:
                strongest_peak = onset_indices[i]
                final_peaks[strongest_peak] = 1

    beat_times = librosa.frames_to_time(
        np.where(final_peaks == 1)[0], sr=sample_rate, hop_length=hop_length
    )

    return beat_times


def find_peaks_local_optima(beat_activations, distance=180, height=0.18):
    sample_rate = 44100
    hop_length = 441
    peaks, _ = find_peaks(beat_activations, distance=distance, height=height)
    return librosa.frames_to_time(peaks, sr=sample_rate, hop_length=hop_length)
