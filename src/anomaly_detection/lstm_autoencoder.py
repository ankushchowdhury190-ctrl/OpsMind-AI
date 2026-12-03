
import torch
import torch.nn as nn


class Encoder(nn.Module):

    def __init__(
        self,
        input_dim=12,
        hidden_dim=64,
        latent_dim=16
    ):
        super().__init__()

        # LSTM encoder
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # Compress hidden representation
        self.fc = nn.Linear(
            hidden_dim,
            latent_dim
        )

    def forward(self, x):

        # LSTM output
        _, (hidden, _) = self.lstm(x)

        # Get final hidden state
        hidden = hidden[-1]

        # Compress into latent vector
        latent = self.fc(hidden)

        return latent


class Decoder(nn.Module):

    def __init__(
        self,
        output_dim=12,
        hidden_dim=64,
        latent_dim=16
    ):
        super().__init__()

        # LSTM decoder
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True
        )

        # Convert hidden output into original features
        self.fc = nn.Linear(
            hidden_dim,
            output_dim
        )

    def forward(self, latent, sequence_length):

        # Repeat latent vector across time steps
        repeated = latent.unsqueeze(1).repeat(
            1,
            sequence_length,
            1
        )

        # Reconstruct sequence
        output, _ = self.lstm(repeated)

        # Project to original feature dimensions
        reconstructed = self.fc(output)

        return reconstructed


class LSTMAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim=12,
        hidden_dim=64,
        latent_dim=16
    ):
        super().__init__()

        self.encoder = Encoder(
            input_dim,
            hidden_dim,
            latent_dim
        )

        self.decoder = Decoder(
            input_dim,
            hidden_dim,
            latent_dim
        )

    def forward(self, x):

        # Get sequence length
        sequence_length = x.size(1)

        # Encode
        latent = self.encoder(x)

        # Decode
        reconstructed = self.decoder(
            latent,
            sequence_length
        )

        return reconstructed


if __name__ == "__main__":

    # Create model
    model = LSTMAutoencoder(
        input_dim=12,
        hidden_dim=64,
        latent_dim=16
    )

    # Dummy input
    sample_input = torch.randn(4, 10, 12)

    # Forward pass
    output = model(sample_input)

    print("LSTM Autoencoder Test")
    print("----------------------------")

    print("Input shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    print("----------------------------")
    print("Model architecture working!")

