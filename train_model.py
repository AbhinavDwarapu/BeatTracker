from load_files import load_audio_and_annotations_files
from spectrogram import compute_log_spectrograms_from_files
from models.CausalConvBlockTCN import CausalConvBlockTCN
from models.ConvBlockTCN import ConvBlockTCN
from models.ConvBlockMiniTCN import ConvBlockMiniTCN
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import KFold
import numpy as np

# import matplotlib.pyplot as plt  # Unused import
from config import DATA_PATHS

print(torch.__version__)


def train_model(
    model,
    model_name,
    audio_folder,
    annotation_folder,
    epochs=60,
    learning_rate=0.001,
    n_folds=5,
):
    # Get device
    print(f"Training model: {model_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    audio_files, annotations = load_audio_and_annotations_files(
        audio_folder, annotation_folder, max_duration=28
    )

    # Compute spectrograms
    spectrograms = compute_log_spectrograms_from_files(audio_files, max_duration=28)

    # Convert to numpy arrays for splitting
    spectrograms = np.array(spectrograms)
    annotations = np.array(annotations)

    # Initialize K-fold cross validation
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=39)
    fold_results = []
    best_val_loss = float("inf")
    best_model = None
    best_fold = -1

    # K-fold cross validation loop
    for fold, (train_index, val_index) in enumerate(kfold.split(spectrograms)):
        print(f"\nFold {fold + 1}/{n_folds}")

        model.to(device)
        criterion = nn.BCELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        model.train()

        for epoch in range(epochs):
            epoch_loss = 0.0

            # Training loop
            for i in train_index:
                optimizer.zero_grad()

                spec = spectrograms[i]
                annotation = annotations[i]

                # Move tensors to device, batch size 1 leads to the unsqueeze(0) calls
                spec = (
                    torch.tensor(spec, dtype=torch.float32)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )
                # Bug, annotations return in the wrong shape and need to be transposed
                annotation = (
                    torch.tensor(annotation, dtype=torch.float32)
                    .transpose(0, 1)
                    .unsqueeze(0)
                    .to(device)
                )

                output = model(spec)
                loss = criterion(output, annotation)
                epoch_loss += loss.item()
                loss.backward()
                optimizer.step()

            avg_epoch_loss = epoch_loss / len(train_index)
            print(
                f"Fold {fold + 1}, Epoch {epoch + 1}/{epochs}, Loss: {avg_epoch_loss:.4f}"
            )

        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for i in val_index:
                spec = (
                    torch.tensor(spectrograms[i], dtype=torch.float32)
                    .unsqueeze(0)
                    .unsqueeze(0)
                    .to(device)
                )
                annotation = (
                    torch.tensor(annotations[i], dtype=torch.float32)
                    .transpose(0, 1)
                    .unsqueeze(0)
                    .to(device)
                )

                output = model(spec)
                loss = criterion(output, annotation)
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_index)
        fold_results.append(avg_val_loss)
        print(f"Fold {fold + 1} Validation Loss: {avg_val_loss:.4f}")

        # Save model only if it's the best so far
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model = model.state_dict()
            best_fold = fold + 1

    # Save only the best model
    torch.save(best_model, f"{model_name}.pth")

    # Print final results
    print(f"Average validation loss across folds: {np.mean(fold_results):.4f}")
    print(f"Standard deviation of validation loss: {np.std(fold_results):.4f}")


if __name__ == "__main__":
    # import os  # Unused import

    train_model(
        model=ConvBlockTCN(num_filters=32),
        model_name="ConvBlockTCN_32",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )

    train_model(
        model=ConvBlockTCN(num_filters=16),
        model_name="ConvBlockTCN_16",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )

    train_model(
        model=CausalConvBlockTCN(num_filters=16),
        model_name="CausalConvBlockTCN",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )

    train_model(
        model=ConvBlockMiniTCN(num_filters=16),
        model_name="ConvBlockMiniTCN",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )

    train_model(
        model=ConvBlockTCN(num_filters=12),
        model_name="ConvBlockTCN_12",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )

    train_model(
        model=ConvBlockTCN(num_filters=8),
        model_name="ConvBlockTCN_8",
        audio_folder=DATA_PATHS["audio_folder"],
        annotation_folder=DATA_PATHS["annotation_folder"],
    )
