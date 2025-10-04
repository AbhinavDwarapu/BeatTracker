import mir_eval
import numpy as np
import torch

from models.ConvBlockMiniTCN import ConvBlockMiniTCN
from models.ConvBlockTCN import ConvBlockTCN
from models.CausalConvBlockTCN import CausalConvBlockTCN
from load_files import load_audio_and_timestamps_files
from peak_find import find_peak_activations
from spectrogram import compute_log_spectrograms_from_files
from config import DATA_PATHS, get_model_path


def evaluate_beat_tracking(ground_truth_beats, predicted_beats):
    """
    Evaluates beat tracking performance using mir_eval.

    Args:
        ground_truth_beats (numpy array): Ground truth beat timestamps (in seconds).
        predicted_beats (numpy array): Predicted beat timestamps (in seconds).

    Returns:
        List of evaluation metrics.
    """

    f_measure = mir_eval.beat.f_measure(ground_truth_beats, predicted_beats)

    cmlc, cmlt, amlc, amlt = mir_eval.beat.continuity(
        ground_truth_beats, predicted_beats
    )

    return [f_measure, cmlc, cmlt, amlc, amlt]


def evaluate_all_models(
    models,
    model_names,
    audio_files,
    beat_timestamps,
    downbeat_timestamps,
    algorithm="superflux",
):
    for model, model_name in zip(models, model_names):
        model.load_state_dict(torch.load(get_model_path(model_name)))
        model.eval()

        beat_metrics = []
        downbeat_metrics = []
        print(f"Evaluating {model_name}")

        with torch.no_grad():
            for i, audio_file in enumerate(audio_files):
                # Compute log spectrogram
                log_spectrogram = compute_log_spectrograms_from_files(
                    [audio_file], sample_rate=44100
                )
                log_spectrogram = torch.tensor(log_spectrogram[0], dtype=torch.float32)
                log_spectrogram = log_spectrogram.unsqueeze(0).unsqueeze(0)

                activations = model(log_spectrogram)
                activations = activations.squeeze(0).numpy()

                beat_times, downbeat_times = find_peak_activations(
                    activations[0], activations[1], algorithm=algorithm
                )

                beat_metrics.append(
                    evaluate_beat_tracking(beat_timestamps[i], beat_times)
                )
                downbeat_metrics.append(
                    evaluate_beat_tracking(downbeat_timestamps[i], downbeat_times)
                )

        average_beat_metrics = np.mean(beat_metrics, axis=0)
        average_downbeat_metrics = np.mean(downbeat_metrics, axis=0)

        # Print results in latex table format for convenience
        print("--------------------------------")
        print(
            f"Average Beat Tracking Metrics: Algorithm: {algorithm}: & {average_beat_metrics[0]:.3f} & {average_beat_metrics[1]:.3f} & {average_beat_metrics[2]:.3f} & {average_beat_metrics[3]:.3f} & {average_beat_metrics[4]:.3f}"
        )
        print("--------------------------------")
        print(
            f"Average Downbeat Tracking Metrics: Algorithm: {algorithm}: & {average_downbeat_metrics[0]:.3f} & {average_downbeat_metrics[1]:.3f} & {average_downbeat_metrics[2]:.3f} & {average_downbeat_metrics[3]:.3f} & {average_downbeat_metrics[4]:.3f}"
        )
        print("--------------------------------")


if __name__ == "__main__":
    import os

    models = [
        ConvBlockTCN(num_filters=16),
        CausalConvBlockTCN(num_filters=16),
        ConvBlockMiniTCN(num_filters=16),
        ConvBlockTCN(num_filters=12),
        ConvBlockTCN(num_filters=8),
        ConvBlockTCN(num_filters=32),
    ]
    model_names = [
        "ConvBlockTCN_16",
        "CausalConvBlockTCN",
        "ConvBlockMiniTCN",
        "ConvBlockTCN_12",
        "ConvBlockTCN_8",
        "ConvBlockTCN_32",
    ]

    audio_folder = DATA_PATHS["audio_folder"]
    annotation_folder = DATA_PATHS["annotation_folder"]

    audio_files, beat_timestamps, downbeat_timestamps = load_audio_and_timestamps_files(
        audio_folder, annotation_folder
    )

    print("--------------------------------")
    print("Local Optima:")
    print("--------------------------------")

    evaluate_all_models(
        models,
        model_names,
        audio_files,
        beat_timestamps,
        downbeat_timestamps,
        algorithm="local_optima",
    )

    print("--------------------------------")
    print("Superflux:")
    print("--------------------------------")

    evaluate_all_models(
        models, model_names, audio_files, beat_timestamps, downbeat_timestamps
    )
