import librosa
import numpy as np
import torch
from models.ConvBlockTCN import ConvBlockTCN
from peak_find import find_peak_activations
from spectrogram import compute_log_spectrograms_from_files
from config import get_model_path


def beatTracker(file_path):
    y, sr = librosa.load(file_path, sr=44100)

    spectrogram = compute_log_spectrograms_from_files([y], sample_rate=sr)

    log_spectrogram = torch.tensor(spectrogram[0], dtype=torch.float32)
    log_spectrogram = log_spectrogram.unsqueeze(0).unsqueeze(0)

    conv_block_tcn = ConvBlockTCN(num_filters=32)
    conv_block_tcn.load_state_dict(torch.load(get_model_path("ConvBlockTCN_32")))
    conv_block_tcn.eval()

    with torch.no_grad():
        activations = conv_block_tcn(log_spectrogram)
        activations = activations.squeeze(0).numpy()

        print(f"Activations shape: {activations.shape}")

        beat_annotations = activations[0]
        downbeat_annotations = activations[1]

        beat_times, downbeat_times = find_peak_activations(
            beat_annotations, downbeat_annotations
        )

        return beat_times, downbeat_times


# if __name__ == "__main__":
#     import os

#     base_dir = os.path.dirname(os.path.abspath(__file__))
#     audio_file = os.path.join(
#         base_dir, os.path.join("..", "wav", "Jive", "Albums-Cafe_Paradiso-14.wav"))

#     beat_times, downbeat_times = beatTracker(audio_file)
#     print(beat_times)
#     print(downbeat_times)
