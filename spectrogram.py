import librosa
from matplotlib import pyplot as plt
import numpy as np
from load_files import load_audio_and_annotations_files
from config import DATA_PATHS


def compute_log_spectrograms_from_files(
    audio_files,
    sample_rate=44100,
    window_function="hann",
    n_fft=2048,
    hop_length=441,
    n_mels=81,
    fmin=30,
    fmax=17000,
    max_duration=30,
):
    """Compute the spectrogram of a wav file
    Description:
        Builds mel spectrograms from a list of audio files, parameters initialised from original paper
    Args:
        audio_files: List of audio files
    Returns:
        mel_specs: List of mel spectrograms
    """
    mel_specs = []
    for audio_file in audio_files:
        max_frames = max_duration * sample_rate // hop_length

        mel_spec = librosa.feature.melspectrogram(
            y=audio_file,
            sr=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            window=window_function,
            n_mels=n_mels,
            fmin=fmin,
            fmax=fmax,
        )
        mel_spec = librosa.power_to_db(mel_spec)

        mel_specs.append(mel_spec[:, :max_frames])

    return mel_specs


if __name__ == "__main__":
    # Load audio and beat annotations
    audio_files, annotation_files = load_audio_and_annotations_files(
        DATA_PATHS["audio_folder"], DATA_PATHS["annotation_folder"]
    )

    # Compute mel spectrograms
    mel_specs = compute_log_spectrograms_from_files(audio_files[0:5])
    print(f"Mel spectrogram shape: {mel_specs[2].shape}")

    # Select a spectrogram and corresponding beat annotations
    spectrogram = mel_specs[2]
    # Aligned beat vector (binary activations)
    beat_annotations = annotation_files[2]
    downbeat_annotations = annotation_files[2][:, 1]

    # Convert beat annotation indices to time
    sample_rate = 44100
    hop_length = 441
    beat_times = np.where(beat_annotations == 1)[0] * hop_length / sample_rate
    downbeat_times = np.where(downbeat_annotations == 1)[0] * hop_length / sample_rate

    # Plot the spectrogram
    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.specshow(
        spectrogram,
        x_axis="time",
        y_axis="mel",
        sr=sample_rate,
        fmax=8000,
        ax=ax,
        hop_length=hop_length,
    )

    ax.set(title="Mel-frequency spectrogram with Beat Annotations")

    # Plot vertical lines at beat times
    ax.vlines(
        beat_times,
        ymin=0,
        ymax=spectrogram.shape[0],
        color="r",
        linestyle="dashed",
        linewidth=2,
        label="Beats",
    )
    ax.vlines(
        downbeat_times,
        ymin=0,
        ymax=spectrogram.shape[0],
        color="b",
        linestyle="dashed",
        linewidth=2,
        label="Downbeats",
    )

    ax.legend()
    plt.show()
