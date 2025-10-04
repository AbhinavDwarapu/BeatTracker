import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConvBlockTCN(nn.Module):
    def __init__(self, num_filters=16):
        super(CausalConvBlockTCN, self).__init__()
        # Convolutional blocks
        # First conv block
        self.conv1 = nn.Conv2d(1, num_filters, kernel_size=(3, 3), padding=(1, 1))
        self.elu1 = nn.ELU()
        self.dropout1 = nn.Dropout(0.1)
        self.maxpool1 = nn.MaxPool2d((3, 1))

        # Second conv block
        self.conv2 = nn.Conv2d(
            num_filters, num_filters, kernel_size=(3, 3), padding=(1, 1)
        )
        self.elu2 = nn.ELU()
        self.dropout2 = nn.Dropout(0.1)
        self.maxpool2 = nn.MaxPool2d((3, 1))

        # Third conv block
        self.conv3 = nn.Conv2d(num_filters, num_filters, kernel_size=(8, 1))
        self.elu3 = nn.ELU()
        self.dropout3 = nn.Dropout(0.1)

        # Temporal Convolutional Network (TCN)
        tcn_layers = []
        # Exponential dilation rates: 2^0, 2^1, ..., 2^10
        dilation_rates = [2**i for i in range(11)]

        for dilation in dilation_rates:
            tcn_layers.append(nn.ConstantPad1d(((5 - 1) * dilation, 0), 0))
            tcn_layers.append(
                nn.Conv1d(
                    num_filters,
                    num_filters,
                    kernel_size=5,
                    dilation=dilation,
                    padding=0,
                )
            )
            tcn_layers.append(nn.ELU())
            tcn_layers.append(nn.Dropout(0.1))
        self.tcn = nn.Sequential(*tcn_layers)

        self.fc = nn.Conv1d(num_filters, 2, kernel_size=1)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # print(f"Input shape: {x.shape}")  # (batch, 1, freq, time)

        # First conv block
        x = self.conv1(x)
        x = self.elu1(x)
        x = self.dropout1(x)
        x = self.maxpool1(x)
        # print(f"After first conv block shape: {x.shape}")

        # Second conv block
        x = self.conv2(x)
        x = self.elu2(x)
        x = self.dropout2(x)
        x = self.maxpool2(x)
        # print(f"After second conv block shape: {x.shape}")
        # Third conv block
        x = self.conv3(x)
        x = self.elu3(x)
        x = self.dropout3(x)
        # print(f"After Conv Block shape: {x.shape}")

        x = x[:, :, 0, :]
        # print(f"Reshaped for TCN shape: {x.shape}")

        x = self.tcn(x)
        # print(f"After TCN shape: {x.shape}")

        x = self.fc(x)
        # print(f"After fc shape: {x.shape}")

        x = self.sigmoid(x)
        # print(f"Final output shape: {x.shape}")

        return x


if __name__ == "__main__":
    from load_files import load_audio_and_annotations_files
    from spectrogram import compute_log_spectrograms_from_files
    from config import DATA_PATHS

    audio_files, annotation_files = load_audio_and_annotations_files(
        DATA_PATHS["audio_folder"], DATA_PATHS["annotation_folder"], load_sample=True
    )

    files_to_load = 5
    audio_files = audio_files[0:files_to_load]

    spectrograms = compute_log_spectrograms_from_files(audio_files)

    print(f"spectrograms[0] shape: {spectrograms[0].shape}")
    x = torch.tensor(spectrograms[0], dtype=torch.float32)
    x = x.unsqueeze(0).unsqueeze(0)
    print(f"x shape: {x.shape}")

    conv_block_tcn = CausalConvBlockTCN(num_filters=16)

    print(f"conv_block_tcn input shape: {conv_block_tcn(x).shape}")
