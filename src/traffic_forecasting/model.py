"""Multivariate recurrent model for simultaneous sensor forecasts."""

import torch
from torch import nn


class TrafficForecaster(nn.Module):
    """Encode recent network-wide speeds and decode multiple forecast horizons."""

    def __init__(self, sensor_count, horizon_count, hidden_size=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.sensor_count = sensor_count
        self.horizon_count = horizon_count
        self.encoder = nn.GRU(
            input_size=sensor_count + 4,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon_count * sensor_count),
        )

    def forward(self, inputs):
        _, hidden = self.encoder(inputs)
        forecasts = self.head(hidden[-1])
        return forecasts.reshape(-1, self.horizon_count, self.sensor_count)
