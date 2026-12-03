
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler


# Configuration
INPUT_FILE = "data/processed/linux_features.csv"
OUTPUT_DIR = Path("data/processed")

SEQUENCE_LENGTH = 10
TRAIN_RATIO = 0.80


def create_sequences(data, sequence_length):

    sequences = []

    for i in range(len(data) - sequence_length + 1):

        sequence = data[i:i + sequence_length]

        sequences.append(sequence)

    return np.array(sequences, dtype=np.float32)


def prepare_data():

    # Load processed dataset
    df = pd.read_csv(INPUT_FILE)

    # Remove window_id because it is an identifier,
    # not a meaningful model feature.
    feature_columns = [
        col for col in df.columns
        if col != "window_id"
    ]

    data = df[feature_columns].values.astype(np.float32)

    # Chronological split before scaling
    split_index = int(len(data) * TRAIN_RATIO)

    train_data = data[:split_index]
    val_data = data[split_index:]

    # Fit scaler ONLY on training data
    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_data)
    val_scaled = scaler.transform(val_data)

    # Create sequences separately to prevent
    # sequences from crossing the train/validation boundary.
    X_train = create_sequences(
        train_scaled,
        SEQUENCE_LENGTH
    )

    X_val = create_sequences(
        val_scaled,
        SEQUENCE_LENGTH
    )

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save processed sequences
    np.savez(
        OUTPUT_DIR / "sequences.npz",
        X_train=X_train,
        X_val=X_val
    )

    # Save scaler for future inference
    joblib.dump(
        scaler,
        OUTPUT_DIR / "scaler.pkl"
    )

    print("Sequence preparation completed!")
    print("----------------------------------")

    print("Original rows:", len(data))
    print("Training rows:", len(train_data))
    print("Validation rows:", len(val_data))

    print("Training sequences:", len(X_train))
    print("Validation sequences:", len(X_val))

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)

    print("Number of features:", len(feature_columns))

    print("----------------------------------")

if __name__ == "__main__":
    prepare_data()

