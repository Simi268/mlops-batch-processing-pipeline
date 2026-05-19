import argparse
import json
import logging
import time
import csv
import numpy as np
import pandas as pd
import yaml

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--log-file", required=True)

    return parser.parse_args()

def setup_logging(log_file):
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

def load_config(config_path):
    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    required_fields = ["seed", "window", "version"]

    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing config field: {field}")

    return config

def load_dataset(input_path):
    df = pd.read_csv(input_path)

    df.columns = df.columns.str.lower().str.strip()

    if df.empty:
        raise ValueError("Dataset is empty")

    if "close" not in df.columns:
        raise ValueError(
            f"Missing required column: close. Found columns: {list(df.columns)}"
        )

    return df

def process_data(df, window):
    df["rolling_mean"] = (
        df["close"]
        .rolling(window=window, min_periods=window)
        .mean()
    )

    df["signal"] = np.where(
        df["close"] > df["rolling_mean"],
        1,
        0
    )

    df["signal"] = df["signal"].fillna(0)

    return df

def write_metrics(output_path, metrics):
    with open(output_path, "w") as file:
        json.dump(metrics, file, indent=2)

def main():
    start_time = time.time()

    args = parse_args()

    setup_logging(args.log_file)

    logging.info("Job started")

    try:
        config = load_config(args.config)

        np.random.seed(config["seed"])

        logging.info("Config loaded successfully")

        df = load_dataset(args.input)

        logging.info(f"Dataset loaded with {len(df)} rows")

        df = process_data(df, config["window"])

        signal_rate = float(df["signal"].mean())

        latency_ms = int((time.time() - start_time) * 1000)

        metrics = {
            "version": config["version"],
            "rows_processed": len(df),
            "signal_rate": signal_rate,
            "latency_ms": latency_ms,
            "status": "success"
        }

        write_metrics(args.output, metrics)

        logging.info("Processing completed successfully")

    except Exception as e:
        logging.error(str(e))

        metrics = {
            "version": "v1",
            "status": "failure",
            "error_message": str(e)
        }

        write_metrics(args.output, metrics)

        raise

    finally:
        logging.info("Job ended")

if __name__ == "__main__":
    main()