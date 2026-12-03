
import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path

from lstm_autoencoder import LSTMAutoencoder


# -----------------------------
# 1. Configuration
# -----------------------------

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001

INPUT_FILE = "data/processed/sequences.npz"
MODEL_PATH = "models/lstm_autoencoder.pth"


# -----------------------------
# 2. Select device
# -----------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")

elif torch.cuda.is_available():
    device = torch.device("cuda")

else:
    device = torch.device("cpu")

print("Training device:", device)


# -----------------------------
# 3. Load prepared sequences
# -----------------------------

data = torch.load if False else None

import numpy as np

dataset = np.load(INPUT_FILE)

X_train = torch.tensor(
    dataset["X_train"],
    dtype=torch.float32
)

X_val = torch.tensor(
    dataset["X_val"],
    dtype=torch.float32
)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


# -----------------------------
# 4. Create DataLoaders
# -----------------------------

train_dataset = TensorDataset(X_train)
val_dataset = TensorDataset(X_val)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# -----------------------------
# 5. Initialize model
# -----------------------------

model = LSTMAutoencoder(
    input_dim=12,
    hidden_dim=64,
    latent_dim=16
).to(device)


# -----------------------------
# 6. Loss and optimizer
# -----------------------------

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# -----------------------------
# 7. Training loop
# -----------------------------

best_val_loss = float("inf")

history = []

for epoch in range(EPOCHS):

    # Training mode
    model.train()

    train_loss = 0.0

    for (batch,) in train_loader:

        batch = batch.to(device)

        # Clear previous gradients
        optimizer.zero_grad()

        # Forward pass
        reconstructed = model(batch)

        # Calculate reconstruction loss
        loss = criterion(reconstructed, batch)

        # Backpropagation
        loss.backward()

        # Update model weights
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    val_loss = 0.0

    with torch.no_grad():

        for (batch,) in val_loader:

            batch = batch.to(device)

            reconstructed = model(batch)

            loss = criterion(reconstructed, batch)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss
    })


    # Save best model
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        Path("models").mkdir(
            parents=True,
            exist_ok=True
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "input_dim": 12,
                "hidden_dim": 64,
                "latent_dim": 16,
                "best_val_loss": best_val_loss
            },
            MODEL_PATH
        )


    # Display progress
    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.6f} "
        f"Val Loss: {val_loss:.6f}"
    )


# -----------------------------
# 8. Save training history
# -----------------------------

history_df = pd.DataFrame(history)

history_df.to_csv(
    "data/processed/training_history.csv",
    index=False
)

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("Model saved at:", MODEL_PATH)
print("Training history saved!")
