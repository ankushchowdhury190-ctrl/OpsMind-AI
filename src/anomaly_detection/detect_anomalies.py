
import torch
import numpy as np
import pandas as pd

from pathlib import Path

from lstm_autoencoder import LSTMAutoencoder


# -----------------------------
# 1. Configuration
# -----------------------------

MODEL_PATH = "models/lstm_autoencoder.pth"
DATA_PATH = "data/processed/sequences.npz"

OUTPUT_PATH = "data/processed/anomaly_results.csv"

THRESHOLD_PERCENTILE = 95


# -----------------------------
# 2. Select device
# -----------------------------

if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Detection device:", device)


# -----------------------------
# 3. Load model checkpoint
# -----------------------------

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

model = LSTMAutoencoder(
    input_dim=checkpoint["input_dim"],
    hidden_dim=checkpoint["hidden_dim"],
    latent_dim=checkpoint["latent_dim"]
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

print("Trained model loaded successfully!")


# -----------------------------
# 4. Load sequences
# -----------------------------

dataset = np.load(DATA_PATH)

X_train = torch.tensor(
    dataset["X_train"],
    dtype=torch.float32
).to(device)

X_val = torch.tensor(
    dataset["X_val"],
    dtype=torch.float32
).to(device)


# -----------------------------
# 5. Calculate reconstruction errors
# -----------------------------

def calculate_anomaly_scores(data):

    with torch.no_grad():

        reconstructed = model(data)

        # Calculate MSE for each sequence
        errors = torch.mean(
            (data - reconstructed) ** 2,
            dim=(1, 2)
        )

    return errors.cpu().numpy()


train_scores = calculate_anomaly_scores(X_train)

val_scores = calculate_anomaly_scores(X_val)


# -----------------------------
# 6. Calculate threshold
# -----------------------------

threshold = np.percentile(
    train_scores,
    THRESHOLD_PERCENTILE
)

print("\nAnomaly threshold:", threshold)


# -----------------------------
# 7. Detect anomalies
# -----------------------------

results = []

# Validation sequences begin at global window 80.
VALIDATION_START_WINDOW = 80
SEQUENCE_LENGTH = 10

for i, score in enumerate(val_scores):

    is_anomaly = score > threshold

    results.append({

        "sequence_id": i,

        "start_window_id": (
            VALIDATION_START_WINDOW + i
        ),

        "end_window_id": (
            VALIDATION_START_WINDOW
            + i
            + SEQUENCE_LENGTH - 1
        ),

        "anomaly_score": float(score),

        "threshold": float(threshold),

        "status": (
            "ANOMALY"
            if is_anomaly
            else "NORMAL"
        )

    })


# -----------------------------
# 8. Save results
# -----------------------------

results_df = pd.DataFrame(results)

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# -----------------------------
# 9. Display summary
# -----------------------------

anomaly_count = (
    results_df["status"] == "ANOMALY"
).sum()

normal_count = (
    results_df["status"] == "NORMAL"
).sum()

print("\nAnomaly Detection Results")
print("--------------------------------")

print("Total sequences:", len(results_df))
print("Normal sequences:", normal_count)
print("Anomalous sequences:", anomaly_count)

print("\nDetailed Results:")
print(results_df.to_string(index=False))

print("\nResults saved to:", OUTPUT_PATH)
print("--------------------------------")
