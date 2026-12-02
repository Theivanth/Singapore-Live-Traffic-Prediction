"""Command-line training entry point."""

import argparse
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader

from .data import (
    TrafficWindowDataset,
    create_time_features,
    fit_normalization,
    load_speed_matrix,
    normalize_speeds,
)
from .model import TrafficForecaster


def parse_args(argv=None):
    """Parse training and data-source options."""
    parser = argparse.ArgumentParser(description="Train a Singapore traffic speed forecaster.")
    parser.add_argument(
        "--data",
        required=True,
        help="CSV file or directory of historical CSV files.",
    )
    parser.add_argument("--output", default="models/best_model.pt")
    parser.add_argument("--interval", default="5min")
    parser.add_argument("--input-minutes", type=int, default=60)
    parser.add_argument("--horizons-minutes", type=int, nargs="+", default=[15, 30, 45, 60])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args(argv)


def seed_everything(seed):
    """Set random seeds for repeatable model initialization and data order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_datasets(speeds, input_steps, horizons):
    """Create normalized chronological train, validation, and test datasets."""
    row_count = len(speeds)
    train_end = int(row_count * 0.70)
    validation_end = int(row_count * 0.80)
    if train_end <= input_steps + max(horizons) or row_count - validation_end <= max(horizons):
        raise ValueError(
            "Not enough resampled rows for chronological train/validation/test windows. "
            f"Got {row_count}; collect more history or reduce the input/horizon lengths."
        )

    means, scales = fit_normalization(speeds, train_end)
    normalized = normalize_speeds(speeds, means, scales)
    time_features = create_time_features(speeds.index)
    datasets = (
        TrafficWindowDataset(normalized, time_features, input_steps, horizons, 0, train_end),
        TrafficWindowDataset(
            normalized, time_features, input_steps, horizons, train_end, validation_end
        ),
        TrafficWindowDataset(
            normalized, time_features, input_steps, horizons, validation_end, row_count
        ),
    )
    for name, dataset in zip(("training", "validation", "test"), datasets):
        if len(dataset) == 0:
            raise ValueError(f"The {name} split has no complete forecast windows.")
    return datasets, means, scales, train_end, validation_end


def run_epoch(model, loader, loss_function, device, optimizer=None):
    """Run one training or validation epoch and return mean batch loss."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    sample_count = 0
    for features, targets in loader:
        features = features.to(device)
        targets = targets.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(features)
            loss = loss_function(predictions, targets)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        batch_size = features.shape[0]
        total_loss += loss.item() * batch_size
        sample_count += batch_size
    return total_loss / sample_count


def evaluate_mae(model, loader, device, means, scales, horizons):
    """Calculate per-horizon test MAE in km/h."""
    model.eval()
    absolute_errors = np.zeros(len(horizons), dtype=np.float64)
    sample_count = 0
    sensor_means = torch.as_tensor(means, device=device).view(1, 1, -1)
    sensor_scales = torch.as_tensor(scales, device=device).view(1, 1, -1)
    with torch.no_grad():
        for features, targets in loader:
            predictions = model(features.to(device))
            targets = targets.to(device)
            errors = torch.abs(
                (predictions * sensor_scales + sensor_means)
                - (targets * sensor_scales + sensor_means)
            )
            absolute_errors += errors.sum(dim=(0, 2)).cpu().numpy()
            sample_count += targets.shape[0] * targets.shape[2]
    return {
        minutes: float(error / sample_count)
        for minutes, error in zip(horizons, absolute_errors)
    }


def save_checkpoint(path, checkpoint):
    """Atomically save the selected checkpoint to its destination."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        torch.save(checkpoint, temporary_path)
        os.replace(temporary_path, destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise


def train_model(args):
    """Load data, train with validation-based selection, and save the best model."""
    load_dotenv()
    seed_everything(args.seed)
    speeds = load_speed_matrix(args.data, interval=args.interval)
    interval_minutes = pd_interval_minutes(args.interval)
    if args.input_minutes <= 0 or args.input_minutes % interval_minutes:
        raise ValueError("--input-minutes must be a positive multiple of the resampling interval.")
    if any(horizon <= 0 or horizon % interval_minutes for horizon in args.horizons_minutes):
        raise ValueError("Every forecast horizon must be a positive multiple of the data interval.")
    input_steps = args.input_minutes // interval_minutes
    horizons = tuple(horizon // interval_minutes for horizon in args.horizons_minutes)
    datasets, means, scales, train_end, validation_end = build_datasets(
        speeds, input_steps, horizons
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(args.seed)
    training_loader = DataLoader(
        datasets[0],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=generator,
    )
    validation_loader = DataLoader(datasets[1], batch_size=args.batch_size)
    test_loader = DataLoader(datasets[2], batch_size=args.batch_size)

    model = TrafficForecaster(
        sensor_count=speeds.shape[1],
        horizon_count=len(horizons),
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_function = torch.nn.MSELoss()
    best_validation_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    print(
        f"Loaded {len(speeds):,} time steps across {speeds.shape[1]:,} sensors; "
        f"device={device}; interval={args.interval}."
    )
    print(
        f"Windows: train={len(datasets[0]):,}, validation={len(datasets[1]):,}, "
        f"test={len(datasets[2]):,}."
    )
    for epoch in range(1, args.epochs + 1):
        training_loss = run_epoch(model, training_loader, loss_function, device, optimizer)
        validation_loss = run_epoch(model, validation_loader, loss_function, device)
        print(
            f"Epoch {epoch:03d}/{args.epochs}: "
            f"train_mse={training_loss:.5f} val_mse={validation_loss:.5f}"
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch} epochs.")
                break

    if best_state is None:
        raise RuntimeError("Training completed without a finite validation checkpoint.")
    model.load_state_dict(best_state)
    test_mae = evaluate_mae(
        model, test_loader, device, means, scales, args.horizons_minutes
    )
    checkpoint = {
        "state_dict": best_state,
        "sensor_ids": [str(sensor_id) for sensor_id in speeds.columns],
        "means": means.tolist(),
        "scales": scales.tolist(),
        "interval": args.interval,
        "input_steps": input_steps,
        "horizon_steps": list(horizons),
        "horizons_minutes": list(args.horizons_minutes),
        "model_config": {
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
        },
        "best_validation_mse": best_validation_loss,
        "test_mae_kmh": test_mae,
        "train_end": train_end,
        "validation_end": validation_end,
    }
    save_checkpoint(args.output, checkpoint)
    print(f"Best model saved to {Path(args.output).resolve()}")
    for minutes, mae in test_mae.items():
        print(f"Test MAE at +{minutes} min: {mae:.2f} km/h")
    return checkpoint


def pd_interval_minutes(interval):
    """Convert a Pandas fixed-frequency interval to an integer minute count."""
    try:
        minutes = pd.Timedelta(interval).total_seconds() / 60
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid fixed resampling interval: {interval}") from error
    if minutes <= 0 or not minutes.is_integer():
        raise ValueError("The resampling interval must be a positive whole number of minutes.")
    return int(minutes)


def main(argv=None):
    """Run training from command-line arguments."""
    args = parse_args(argv)
    train_model(args)


if __name__ == "__main__":
    main()
