"""Load a trained checkpoint and forecast the next traffic speeds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv

from .data import create_time_features, load_speed_matrix, normalize_speeds
from .model import TrafficForecaster


def parse_args(argv=None):
    """Parse forecast input options."""
    parser = argparse.ArgumentParser(description="Forecast sensor speeds from a saved model.")
    parser.add_argument("--model", default="models/best_model.pt")
    parser.add_argument("--data", required=True, help="Recent CSV file or directory of CSV files.")
    parser.add_argument("--output", help="Optional CSV output path.")
    return parser.parse_args(argv)


def load_checkpoint(path, device):
    """Load checkpoint metadata and reconstruct its model."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)
    config = checkpoint["model_config"]
    sensor_count = len(checkpoint["sensor_ids"])
    model = TrafficForecaster(
        sensor_count=sensor_count,
        horizon_count=len(checkpoint["horizon_steps"]),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return checkpoint, model


def forecast_latest(model, speeds, checkpoint, device):
    """Forecast each configured horizon for the latest available input window."""
    input_steps = checkpoint["input_steps"]
    if len(speeds) < input_steps:
        raise ValueError(
            f"Need at least {input_steps} resampled rows for a forecast; got {len(speeds)}."
        )
    means = np.asarray(checkpoint["means"], dtype=np.float32)
    scales = np.asarray(checkpoint["scales"], dtype=np.float32)
    normalized = normalize_speeds(speeds, means, scales)
    time_features = create_time_features(speeds.index)
    features = np.concatenate(
        (normalized[-input_steps:], time_features[-input_steps:]), axis=1
    )
    input_tensor = torch.from_numpy(features).unsqueeze(0).to(device)
    with torch.no_grad():
        prediction = model(input_tensor).squeeze(0).cpu().numpy()
    prediction = prediction * scales.reshape(1, -1) + means.reshape(1, -1)
    timestamps = speeds.index[-1] + pd.to_timedelta(
        checkpoint["horizons_minutes"], unit="m"
    )
    return pd.DataFrame(
        prediction,
        index=timestamps,
        columns=speeds.columns,
    ).clip(lower=0)


def predict(args):
    """Load input data and model, then write and return the forecast table."""
    load_dotenv()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint, model = load_checkpoint(args.model, device)
    speeds = load_speed_matrix(
        args.data,
        interval=checkpoint["interval"],
        sensor_ids=checkpoint["sensor_ids"],
    )
    forecast = forecast_latest(model, speeds, checkpoint, device)
    forecast.index.name = "forecast_timestamp"
    forecast.columns.name = "sensor_id"
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        forecast.to_csv(output_path)
        print(f"Forecast written to {output_path.resolve()}")
    print(forecast.to_string())
    return forecast


def main(argv=None):
    """Run forecasting from command-line arguments."""
    args = parse_args(argv)
    predict(args)


if __name__ == "__main__":
    main()
