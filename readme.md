# Beat Tracking with Temporal Convolutional Networks

This project implements beat tracking algorithm using Temporal Convolutional Networks (TCNs). This implementation is based on the work by [Davies & Bock (2019)](https://www.eurasip.org/Proceedings/Eusipco/eusipco2019/Proceedings/papers/1570533824.pdf) and extends it with various model adaptations for real-time beat inference and computational efficiency.

## Project Overview

This beat tracking system uses a combination of Convolutional Neural Networks (CNNs) and Temporal Convolutional Networks (TCNs) to predict beat and downbeats in audio files. The model processes log magnitude spectrograms and outputs beat activation probabilities, which are then processed using peak-finding algorithms to determine the final beat and downbeat timestamps.

## File Structure

```
project/
├── beatTracker.py              # Main entry point for beat detection
├── config.py                   # Configuration file for all paths
├── ConvBlockTCN_32.pth         # Pre-trained model weights
├── evaluate.py                 # Model evaluation
├── load_files.py               # Audio and annotation file loading
├── peak_find.py                # Peak finding algorithms (local optima and SuperFlux)
├── predict.py                  # Used for prediction  
├── spectrogram.py              # Preprocessing utils
├── train_model.py              # Model training with k-fold cross-validation
├── models/                     # Neural network models
│   ├── CausalConvBlockTCN.py   # Causal TCN (for real-time applications)
│   ├── ConvBlockMiniTCN.py     # Reduced TCN with fewer layers
│   └── ConvBlockTCN.py         # Standard TCN architecture
└── requirements.txt            # Python dependencies
```

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Configure paths in `config.py`:
   - Update `DATA_PATHS` to point to your audio and annotation folders
   - Modify `MODEL_PATHS` if you have different model file names

## Usage

### Basic Beat Tracking

The main function for beat tracking is located in `beatTracker.py`:

```python
from beatTracker import beatTracker

# Track beats in an audio file
beat_times, downbeat_times = beatTracker("path/to/audio/file.wav")
```

### Configuration

All hardcoded file paths are centralized in `config.py`. You can:

- Update data paths in `DATA_PATHS`
- Modify model paths in `MODEL_PATHS`

### Training Models

To train your own models:

```python
from train_model import train_model
from models.ConvBlockTCN import ConvBlockTCN

# Train a standard TCN model
model = ConvBlockTCN(num_filters=32)
train_model(model, "ConvBlockTCN_32", audio_folder, annotation_folder)
```

### Evaluation

To evaluate model performance:

```python
from evaluate import evaluate_all_models

# Evaluate multiple models
models = [ConvBlockTCN(32), CausalConvBlockTCN(32)]
model_names = ["ConvBlockTCN_32", "CausalConvBlockTCN_32"]
results = evaluate_all_models(models, model_names, audio_files, beat_timestamps, downbeat_timestamps)
```

## QMUL Coursework

This project was originally submitted as coursework for ECS7006P Music Informatics, investigating beat tracking approaches using TCNs and various adaptations to the original implementation.
