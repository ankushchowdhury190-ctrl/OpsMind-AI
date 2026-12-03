from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_FILE = (
    PROJECT_ROOT / "data" / "processed" / "anomaly_results.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "visualizations"
    / "anomaly_detection.png"
)
REQUIRED_COLUMNS = {
    "sequence_id",
    "anomaly_score",
    "threshold",
    "status",
}


def visualize_results() -> None:
    results = pd.read_csv(RESULTS_FILE)
    missing_columns = REQUIRED_COLUMNS.difference(results.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"{RESULTS_FILE} is missing required columns: {missing}")
    if results.empty:
        raise ValueError(f"No anomaly results found in {RESULTS_FILE}")

    normal = results[results["status"] == "NORMAL"]
    anomalies = results[results["status"] == "ANOMALY"]
    threshold = results["threshold"].iloc[0]

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.scatter(
        normal["sequence_id"],
        normal["anomaly_score"],
        color="green",
        label="Normal",
        marker="o",
        s=80,
    )
    axis.scatter(
        anomalies["sequence_id"],
        anomalies["anomaly_score"],
        color="red",
        label="Anomaly",
        marker="x",
        s=100,
    )
    axis.axhline(
        y=threshold,
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Threshold = {threshold:.4f}",
    )
    axis.set_xlabel("Sequence ID")
    axis.set_ylabel("Reconstruction Error")
    axis.set_title("OpsMind AI - Anomaly Detection Results")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save graph
    figure.savefig(
        OUTPUT_FILE,
        format="png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(figure)

    # Verify actual file creation
    if OUTPUT_FILE.exists():
        print("\nSUCCESS: Graph created!")
        print("Location:", OUTPUT_FILE)
        print("File size:", OUTPUT_FILE.stat().st_size, "bytes")
    else:
        raise RuntimeError("Graph was not created!")

    print("\nAnomaly Visualization Summary")
    print("--------------------------------")
    print("Total sequences:", len(results))
    print("Normal sequences:", len(normal))
    print("Anomalies detected:", len(anomalies))
    print("Detection threshold:", threshold)
    print("Graph saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    visualize_results()
