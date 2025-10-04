import os
import glob
import librosa
import numpy as np


def load_audio_and_timestamps_files(
    audio_folder,
    annotation_folder,
    max_duration=30,
    sample_rate=44100,
    load_sample=False,
):
    """Load all audio files and corresponding beat timestamps
    Args:
        audio_folder: Path to the folder containing subdirectories of wav files
        timestamp_folder: Path to the folder containing .timestamps files

    Returns:
        List of audio files
        List of beat timestamps
        List of downbeat timestamps
    """
    audio_files = []
    beat_timestamps = []
    downbeat_timestamps = []

    print("Loading audio files and timestamps...")
    for genre in os.listdir(audio_folder):
        genre_path = os.path.join(audio_folder, genre)

        counter = 0
        if os.path.isdir(genre_path):
            for file in glob.glob(os.path.join(genre_path, "*.wav")):
                y, _ = librosa.load(file, sr=sample_rate)
                # Trim audio to max_duration
                y = y[: max_duration * sample_rate]
                audio_files.append(y)
                counter += 1
                # Load only 4 samples for prototyping
                if load_sample and counter > 4:
                    break

                # Load corresponding beat timestamps
                beat_file = os.path.join(
                    annotation_folder, os.path.basename(file).replace(".wav", ".beats")
                )
                if os.path.exists(beat_file):
                    with open(beat_file, "r") as f:
                        beats = [
                            list(map(float, line.strip().split()))
                            for line in f.readlines()
                        ]
                        beats = np.array(beats)
                        beat_timestamps.append(beats[:, 0])
                        downbeat_timestamps.append(beats[beats[:, 1] == 1, 0])

    return audio_files, beat_timestamps, downbeat_timestamps


def load_audio_and_annotations_files(
    audio_folder,
    annotation_folder,
    max_duration=30,
    sample_rate=44100,
    hop_length=441,
    load_sample=False,
):
    """Load all audio files and corresponding beat annotations

    Args:
        audio_folder: Path to the folder containing wav files (in subdirectories)
        annotation_folder: Path to the folder containing .beats files
    Returns:
        List of audio files
        List of beat annotation files
    """

    audio_files = []
    annotation_files = []

    print("Loading audio files and annotations...")
    max_frames = max_duration * sample_rate // hop_length

    for genre in os.listdir(audio_folder):
        genre_path = os.path.join(audio_folder, genre)

        counter = 0
        if os.path.isdir(genre_path):
            for file in glob.glob(os.path.join(genre_path, "*.wav")):
                y, _ = librosa.load(file, sr=sample_rate)
                # Trim audio to max_duration
                y = y[: max_duration * sample_rate]
                audio_files.append(y)
                counter += 1
                # Load only 4 samples for prototyping
                if load_sample and counter > 4:
                    break

                # Load corresponding beat annotation
                beat_file = os.path.join(
                    annotation_folder, os.path.basename(file).replace(".wav", ".beats")
                )
                if os.path.exists(beat_file):
                    with open(beat_file, "r") as f:
                        beats = [
                            list(map(float, line.strip().split()))
                            for line in f.readlines()
                        ]

                    beat_array = np.zeros((max_frames, 2))
                    for beat_time, beat_index in beats:
                        frame_index = int(beat_time * sample_rate / hop_length)
                        if frame_index < max_frames:
                            # Widen temporal activation region by setting 2 adjacent frames to 0.5 as mentioned in the paper
                            for n in range(-2, 3):
                                frame_to_update = frame_index + n
                                if frame_to_update < 0 or frame_to_update >= max_frames:
                                    continue
                                # Regular beat (column 0)
                                if beat_index != 1:
                                    beat_array[frame_to_update, 0] = (
                                        1.0 if n == 0 else 0.5
                                    )
                                # Downbeat (column 1)
                                else:
                                    beat_array[frame_to_update, 0] = (
                                        1.0 if n == 0 else 0.5
                                    )
                                    beat_array[frame_to_update, 1] = (
                                        1.0 if n == 0 else 0.5
                                    )
                    annotation_files.append(beat_array)
                else:
                    print(f"Beat file {beat_file} does not exist")
                    audio_files.pop()

    return audio_files, annotation_files


if __name__ == "__main__":
    from config import DATA_PATHS

    audio_files, annotation_files = load_audio_and_annotations_files(
        DATA_PATHS["audio_folder"], DATA_PATHS["annotation_folder"]
    )
    print(f"len(audio_files): {len(audio_files)}")
    print(f"len(annotation_files): {len(annotation_files)}")
    print(f"audio_files[0].shape: {audio_files[0].shape}")
    print(f"annotation_files[0] number of beats: {annotation_files[0][:, 0].sum()}")
    print(f"annotation_files[0] number of downbeats: {annotation_files[0][:, 1].sum()}")
