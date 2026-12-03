
import re
import numpy as np
import pandas as pd
from pathlib import Path


# Number of log lines in each group
WINDOW_SIZE = 20


def extract_features(log_lines):

    text = " ".join(log_lines).lower()

    # Count different types of log messages
    error_count = sum(
        bool(re.search(r"\berror\b|\berr\b|\bfatal\b", line, re.I))
        for line in log_lines
    )

    warning_count = sum(
        bool(re.search(r"\bwarn(?:ing)?\b", line, re.I))
        for line in log_lines
    )

    critical_count = sum(
        bool(re.search(r"\bcritical\b", line, re.I))
        for line in log_lines
    )

    # Count important operational keywords
    timeout_count = len(re.findall(r"\btimeout\b", text))

    failure_count = len(
        re.findall(r"\bfailed\b|\bfailure\b", text)
    )

    restart_count = len(
        re.findall(r"\brestart(?:ed|ing)?\b", text)
    )

    connection_count = len(
        re.findall(r"\bconnection\b|\bconnect(?:ed|ing)?\b", text)
    )

    # Extract words
    tokens = re.findall(r"\b[a-zA-Z0-9_]+\b", text)

    unique_token_count = len(set(tokens))

    # Message length statistics
    lengths = [len(line) for line in log_lines]

    avg_message_length = np.mean(lengths)
    max_message_length = max(lengths)

    # Ratio of numeric characters
    total_chars = max(len(text), 1)

    digit_ratio = sum(char.isdigit() for char in text) / total_chars

    return {
        "log_count": len(log_lines),
        "error_count": error_count,
        "warning_count": warning_count,
        "critical_count": critical_count,
        "timeout_count": timeout_count,
        "failure_count": failure_count,
        "restart_count": restart_count,
        "connection_count": connection_count,
        "unique_token_count": unique_token_count,
        "avg_message_length": avg_message_length,
        "max_message_length": max_message_length,
        "digit_ratio": digit_ratio
    }


def process_log_file(input_path, output_path):

    input_path = Path(input_path)
    output_path = Path(output_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Log file not found: {input_path}"
        )

    # Read original logs
    with open(input_path, "r", encoding="utf-8", errors="replace") as file:
        lines = [line.strip() for line in file if line.strip()]

    if not lines:
        raise ValueError("The log file contains no usable lines.")

    all_features = []

    # Divide logs into groups
    for start in range(0, len(lines), WINDOW_SIZE):

        log_window = lines[start:start + WINDOW_SIZE]

        features = extract_features(log_window)

        features["window_id"] = len(all_features)

        all_features.append(features)

    # Convert features into a DataFrame
    df = pd.DataFrame(all_features)

    # Save processed dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("Log preprocessing completed!")
    print("--------------------------------")
    print("Total log lines:", len(lines))
    print("Total windows:", len(df))
    print("Features per window:", len(df.columns) - 1)
    print("Saved to:", output_path)

    return df


if __name__ == "__main__":

    process_log_file(
        input_path="data/raw/linux/Linux_2k.log",
        output_path="data/processed/linux_features.csv"
    )
