"""Reusable traffic status and evidence summaries for the dashboard."""

import numpy as np
import pandas as pd


def classify_speed(speed_kmh, slow_threshold_kmh=55.0, congested_threshold_kmh=30.0):
    """Classify a forecast speed using the dashboard's configurable heuristic bands."""
    if pd.isna(speed_kmh):
        return "No recent data"
    if speed_kmh < congested_threshold_kmh:
        return "Congested"
    if speed_kmh < slow_threshold_kmh:
        return "Slow"
    return "Moving"


def build_forecast_summary(
    forecast, slow_threshold_kmh=55.0, congested_threshold_kmh=30.0
):
    """Summarize forecast speed and slow/congested sensors by horizon."""
    summaries = []
    for timestamp, speeds in forecast.iterrows():
        valid = speeds.dropna()
        statuses = valid.map(
            lambda value: classify_speed(
                value, slow_threshold_kmh, congested_threshold_kmh
            )
        )
        slow = int(statuses.isin(["Slow", "Congested"]).sum())
        congested = int(statuses.eq("Congested").sum())
        summaries.append(
            {
                "forecast_timestamp": timestamp,
                "sensors_reporting": int(len(valid)),
                "average_speed_kmh": float(valid.mean()) if len(valid) else np.nan,
                "slow_or_congested": slow,
                "congested": congested,
                "slow_or_congested_pct": (
                    100.0 * slow / len(valid) if len(valid) else np.nan
                ),
                "status": (
                    "Insufficient data"
                    if not len(valid)
                    else "Congested"
                    if congested / len(valid) >= 0.25
                    else "Slow"
                    if slow / len(valid) >= 0.25
                    else "Moving"
                ),
            }
        )
    return pd.DataFrame(summaries).set_index("forecast_timestamp")


def singapore_period(timestamp):
    """Describe a Singapore local time-of-day window without claiming causation."""
    local = pd.Timestamp(timestamp).tz_convert("Asia/Singapore")
    is_weekday = local.dayofweek < 5
    if not is_weekday:
        return "weekend"
    if 7 <= local.hour < 10:
        return "weekday morning peak window"
    if 17 <= local.hour < 20:
        return "weekday evening peak window"
    return "weekday off-peak window"


def build_impact_factors(
    speeds,
    forecast,
    interval_minutes,
    slow_threshold_kmh=55.0,
    congested_threshold_kmh=30.0,
):
    """Return descriptive input evidence for each horizon, not causal attributions."""
    if forecast.empty:
        return {}

    latest = speeds.iloc[-1].dropna()
    if latest.empty:
        current_average = np.nan
    else:
        current_average = float(latest.mean())

    lookback_steps = max(1, round(30 / interval_minutes))
    earlier = (
        speeds.iloc[-1 - lookback_steps].dropna()
        if len(speeds) > lookback_steps
        else pd.Series(dtype=float)
    )
    earlier_average = float(earlier.mean()) if not earlier.empty else np.nan
    if np.isfinite(current_average) and np.isfinite(earlier_average):
        recent_change = current_average - earlier_average
    else:
        recent_change = np.nan

    factors = {}
    for timestamp, predicted_speeds in forecast.iterrows():
        valid = predicted_speeds.dropna()
        slow_sensors = valid[valid < slow_threshold_kmh].sort_values()
        factor_rows = []

        if np.isfinite(recent_change):
            direction = "down" if recent_change < -0.5 else "up" if recent_change > 0.5 else "roughly steady"
            factor_rows.append(
                {
                    "factor": "Recent network speed trend",
                    "evidence": (
                        f"Observed network average is {abs(recent_change):.1f} km/h "
                        f"{direction} over the last 30 minutes "
                        f"({earlier_average:.1f} to {current_average:.1f} km/h)."
                    ),
                    "interpretation": (
                        "A falling observed average can indicate emerging slowdowns; "
                        "an improving average may indicate traffic is recovering."
                    ),
                }
            )

        factor_rows.append(
            {
                "factor": "Network-wide forecast",
                "evidence": (
                    f"{len(slow_sensors)} of {len(valid)} reporting sensors are forecast "
                    f"below {slow_threshold_kmh:.0f} km/h at this horizon."
                    if len(valid)
                    else "No sensor forecasts are available."
                ),
                "interpretation": (
                    "A larger share points to a broader slowdown; isolated low-speed "
                    "sensors are more consistent with localized hotspots."
                ),
            }
        )

        if np.isfinite(current_average) and len(valid):
            average_change = float(valid.mean()) - current_average
            direction = (
                "below"
                if average_change < -0.5
                else "above"
                if average_change > 0.5
                else "close to"
            )
            factor_rows.append(
                {
                    "factor": "Change from the latest observations",
                    "evidence": (
                        f"Forecast network average is {valid.mean():.1f} km/h, "
                        f"{abs(average_change):.1f} km/h {direction} the latest observed "
                        f"average of {current_average:.1f} km/h."
                    ),
                    "interpretation": (
                        "This compares the model's forecast with current sensor readings; "
                        "it is a summary, not a causal explanation."
                    ),
                }
            )

        factor_rows.append(
            {
                "factor": "Forecast time window",
                "evidence": f"Forecast timestamp falls in the Singapore {singapore_period(timestamp)}.",
                "interpretation": (
                    "The model receives hour-of-day and day-of-week signals. This label "
                    "is calendar context, not evidence that the time window caused the forecast."
                ),
            }
        )

        if not slow_sensors.empty:
            hotspots = ", ".join(
                f"{sensor} ({speed:.0f} km/h)"
                for sensor, speed in slow_sensors.head(5).items()
            )
            factor_rows.append(
                {
                    "factor": "Lowest-speed forecast sensors",
                    "evidence": hotspots,
                    "interpretation": (
                        "These are the lowest predicted sensor speeds for this horizon; "
                        "confirm sensor locations and conditions before taking action."
                    ),
                }
            )
        elif len(valid):
            factor_rows.append(
                {
                    "factor": "Lowest-speed forecast sensors",
                    "evidence": "No reporting sensor is below the selected slow-speed threshold.",
                    "interpretation": "Review the full sensor table for localized variation.",
                }
            )

        factors[timestamp] = factor_rows
    return factors


def recent_sensor_speeds(speeds, interval_minutes, max_age_intervals=2):
    """Return each sensor's latest observation if it is recent relative to the feed."""
    observed_times = [
        speeds[column].last_valid_index() for column in speeds.columns
    ]
    latest_feed_time = max(
        (timestamp for timestamp in observed_times if timestamp is not None),
        default=None,
    )
    if latest_feed_time is None:
        return pd.Series(index=speeds.columns, dtype=float)
    cutoff = latest_feed_time - pd.Timedelta(
        minutes=interval_minutes * max_age_intervals
    )
    result = {}
    for column, observed_time in zip(speeds.columns, observed_times):
        if observed_time is None or observed_time < cutoff:
            result[column] = np.nan
        else:
            result[column] = float(speeds.at[observed_time, column])
    return pd.Series(result, dtype=float)


def mask_stale_sensor_forecasts(speeds, forecast, interval_minutes, max_age_intervals=2):
    """Hide predictions for sensors whose latest input is stale or absent."""
    recent = recent_sensor_speeds(speeds, interval_minutes, max_age_intervals)
    available = recent.notna()
    masked = forecast.copy()
    for sensor in masked.columns:
        if sensor not in available.index or not available[sensor]:
            masked[sensor] = np.nan
    return masked


def generate_demo_speeds(sensor_count=18, days=4, now=None):
    """Generate an explicitly synthetic Singapore-time speed matrix for preview mode."""
    if sensor_count < 1 or days < 1:
        raise ValueError("Demo sensor_count and days must both be positive.")
    end = pd.Timestamp.now(tz="Asia/Singapore") if now is None else pd.Timestamp(now)
    if end.tzinfo is None:
        end = end.tz_localize("Asia/Singapore")
    end = end.floor("5min")
    index = pd.date_range(end=end, periods=days * 24 * 12, freq="5min")
    local = index.tz_convert("Asia/Singapore")
    minute = local.hour * 60 + local.minute
    sensors = [f"DEMO_EXPRESSWAY_{number:02d}" for number in range(1, sensor_count + 1)]
    values = np.empty((len(index), sensor_count), dtype=np.float32)
    for sensor_index in range(sensor_count):
        morning_peak = 12 * np.exp(-((minute - 8 * 60) / 95) ** 2)
        evening_peak = 16 * np.exp(-((minute - 18 * 60) / 110) ** 2)
        sensor_offset = 7 * np.sin(sensor_index * 0.75)
        recurring_pattern = 3.5 * np.sin(
            2 * np.pi * minute / 1440 + sensor_index * 0.35
        )
        daily_variation = 2 * np.sin(
            2 * np.pi * local.dayofweek.to_numpy() / 7 + sensor_index * 0.2
        )
        short_term_variation = 1.8 * np.sin(
            np.arange(len(index)) * (0.045 + sensor_index * 0.001) + sensor_index
        )
        values[:, sensor_index] = np.clip(
            76
            - morning_peak
            - evening_peak
            + sensor_offset
            + recurring_pattern
            + daily_variation
            + short_term_variation,
            12,
            100,
        )
    return pd.DataFrame(values, index=index, columns=sensors)


def generate_demo_forecast(speeds, horizons_minutes=(15, 30, 45, 60)):
    """Make a transparent damped-trend preview, not a trained model prediction."""
    if speeds.empty:
        raise ValueError("Cannot create a demo forecast without synthetic input speeds.")
    latest = speeds.iloc[-1]
    lookback = speeds.iloc[-min(7, len(speeds)) :].mean()
    recent_trend = latest - lookback
    horizon_fractions = np.array(horizons_minutes, dtype=np.float32) / max(
        horizons_minutes
    )
    forecasts = []
    for fraction in horizon_fractions:
        damping = np.exp(-1.5 * fraction)
        forecasts.append((latest + recent_trend * damping).clip(lower=0))
    timestamps = speeds.index[-1] + pd.to_timedelta(horizons_minutes, unit="m")
    return pd.DataFrame(forecasts, index=timestamps, columns=speeds.columns)
