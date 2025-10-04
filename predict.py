import librosa
import librosa.display
import numpy as np
import torch
import matplotlib.pyplot as plt

from scipy.signal import find_peaks

from models.ConvBlockTCN import ConvBlockTCN
from peak_find import find_peak_activations
from spectrogram import compute_log_spectrograms_from_files
from config import DATA_PATHS, get_model_path


# Load an audio file for testing, used for fine-tuning peak finding algorithms
import os

max_duration = 30
sample_rate = 44100
hop_length = 441

max_frames = max_duration * sample_rate // hop_length
audio_file = DATA_PATHS["test_audio_file"]
annotation_file = DATA_PATHS["test_annotation_file"]
y, sr = librosa.load(audio_file, sr=sample_rate)

beat_target = []
downbeat_target = []

if os.path.exists(annotation_file):
    with open(annotation_file, "r") as f:
        beat_target = [list(map(float, line.strip().split())) for line in f.readlines()]
        beat_target = np.array(beat_target)
        downbeat_target = beat_target[beat_target[:, 1] == 1, 0]

beat_target = beat_target[:, 0]


spectrogram = compute_log_spectrograms_from_files([y], sample_rate=sr)

log_spectrogram = torch.tensor(spectrogram[0], dtype=torch.float32)
log_spectrogram = log_spectrogram.unsqueeze(0).unsqueeze(0)

print(f"Input spectrogram shape: {log_spectrogram.shape}")  # Debugging


tcn = ConvBlockTCN(num_filters=16)
tcn.load_state_dict(torch.load(get_model_path("best_model")))
tcn.eval()

# Extract activations from TCN
with torch.no_grad():
    activations = tcn(log_spectrogram)  # Shape: (T,)
    activations = activations.squeeze(0).numpy()  # Shape: (2, 3005)
    print(f"Activations shape after TCN: {activations.shape}")
    print(f"Activations: {activations[0].shape}")
    print(f"Activations: {activations[1].shape}")

    beat_predicted = activations[0]
    downbeat_predicted = activations[1]

    sample_rate = 44100
    hop_length = 441

    fig, ax = plt.subplots(figsize=(10, 4))
    img = librosa.display.waveshow(y, sr=sr, alpha=0.6)

    ax.set(title="Waveform with Beat Annotations for Prediction and Ground Truth")

    time_axis = np.arange(len(activations[0])) * (441 / sr)

    beat_predicted, downbeat_predicted = find_peak_activations(
        beat_predicted, downbeat_predicted
    )

    print(beat_predicted)
    print(downbeat_predicted)
    print(beat_target)
    print(downbeat_target)

    plt.vlines(
        beat_predicted,
        ymin=-1,
        ymax=0,
        color="b",
        linewidth=1,
        linestyle="dashed",
        label="Beat Predicted",
    )

    plt.vlines(
        downbeat_predicted,
        ymin=-1,
        ymax=0,
        color="r",
        linestyle="dashed",
        linewidth=1,
        label="Downbeat Predicted",
    )

    plt.vlines(beat_target, ymin=0, ymax=1, color="b", linewidth=1, label="Beat Target")

    plt.vlines(
        downbeat_target, ymin=0, ymax=1, color="r", linewidth=1, label="Downbeat Target"
    )

    ax.legend()
    plt.show()
