import os

# Base directory configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_PATHS = {
    "audio_folder": os.path.join(BASE_DIR, "wav"),
    "annotation_folder": os.path.join(BASE_DIR, "beatTrack"),
    "test_audio_file": os.path.join(
        BASE_DIR, "wav", "Rumba-International", "Albums-Fire-03.wav"
    ),
    "test_annotation_file": os.path.join(BASE_DIR, "beatTrack", "Albums-Fire-03.beats"),
}

# Model paths
MODEL_PATHS = {
    "pretrained_32": "ConvBlockTCN_32.pth",
    "pretrained_16": "ConvBlockTCN_16.pth",
    "pretrained_12": "ConvBlockTCN_12.pth",
    "pretrained_8": "ConvBlockTCN_8.pth",
    "causal_model": "CausalConvBlockTCN.pth",
    "mini_model": "ConvBlockMiniTCN.pth",
    "best_model": "best_model.pth",
}


def get_model_path(model_name):
    """Get the full path for a model file."""
    if model_name in MODEL_PATHS:
        return os.path.join(BASE_DIR, MODEL_PATHS[model_name])
    else:
        return os.path.join(BASE_DIR, f"{model_name}.pth")


def get_audio_path(relative_path):
    """Get the full path for an audio file."""
    return os.path.join(DATA_PATHS["audio_folder"], relative_path)


def get_annotation_path(relative_path):
    """Get the full path for an annotation file."""
    return os.path.join(DATA_PATHS["annotation_folder"], relative_path)


def get_base_dir():
    """Get the base directory of the project."""
    return BASE_DIR
