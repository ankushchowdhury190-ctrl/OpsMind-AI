
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]

history_path = PROJECT_ROOT / "data/processed/training_history.csv"
output_path = (
    PROJECT_ROOT
    / "data/processed/visualizations/training_loss.png"
)

history = pd.read_csv(history_path)

plt.figure(figsize=(10, 5))

plt.plot(history["epoch"], history["train_loss"], label="Training Loss")
plt.plot(history["epoch"], history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LSTM Autoencoder Training")

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(output_path, dpi=150)
plt.close()

print("Training loss graph saved:", output_path)
print("File exists:", output_path.exists())
