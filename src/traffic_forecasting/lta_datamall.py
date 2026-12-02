"""Client and normalization helpers for LTA DataMall live traffic feeds."""

import math
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import pandas as pd
import requests


DATAMALL_BASE_URL = "https://datamall2.mytransport.sg/ltaodataservice"
DATAMALL_ENDPOINTS = {
    "speed_bands": "v4/TrafficSpeedBands",
    "incidents": "TrafficIncidents",
    "cameras": "Traffic-Imagesv2",
}
PAGE_SIZE = 500
MAX_PAGES = 400
REQUEST_TIMEOUT_SECONDS = 20
TRANSIENT_RETRIES = 2


def fetch_datamall_endpoint(endpoint, account_key, session=None):
    """Fetch every paginated record from a DataMall endpoint."""
    if not account_key or not account_key.strip():
        raise ValueError(
            "LTA DataMall API key is missing. Set LTA_ACCOUNT_KEY in the project .env file."
        )
    if endpoint not in DATAMALL_ENDPOINTS.values():
        raise ValueError(f"Invalid DataMall endpoint name: {endpoint}")

    client = session or requests
    headers = {
        "AccountKey": account_key.strip(),
        "Accept": "application/json",
    }
    results = []
    for page in range(MAX_PAGES):
        response = None
        for attempt in range(TRANSIENT_RETRIES + 1):
            try:
                response = client.get(
                    f"{DATAMALL_BASE_URL}/{endpoint}",
                    headers=headers,
                    params={"$skip": page * PAGE_SIZE},
                    timeout=REQUEST_TIMEOUT_SECONDS,
                )
            except requests.RequestException as error:
                if attempt < TRANSIENT_RETRIES:
                    time.sleep(attempt + 1)
                    continue
                raise RuntimeError(
                    f"Could not connect to LTA DataMall {endpoint}. "
                    "Check your network connection and try the refresh again."
                ) from error
            response_text = response.text.lower()
            quota_exceeded = "rate limit quota violation" in response_text
            if (
                response.status_code >= 500
                and not quota_exceeded
                and attempt < TRANSIENT_RETRIES
            ):
                time.sleep(attempt + 1)
                continue
            break
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            status = response.status_code
            if status in (401, 403):
                detail = "Check that the DataMall AccountKey is valid and active."
            elif status == 429:
                detail = "The DataMall request quota was reached; wait before refreshing."
            elif "rate limit quota violation" in response.text.lower():
                detail = "The DataMall request quota was reached; wait before refreshing."
            else:
                detail = "Check DataMall service availability and try again."
            raise RuntimeError(
                f"LTA DataMall {endpoint} request failed (HTTP {status}). {detail}"
            ) from error

        try:
            payload = response.json()
        except ValueError as error:
            raise RuntimeError(
                f"LTA DataMall {endpoint} returned invalid JSON."
            ) from error
        if not isinstance(payload, dict) or not isinstance(payload.get("value"), list):
            raise RuntimeError(
                f"LTA DataMall {endpoint} response did not contain a 'value' record list."
            )
        records = payload["value"]
        results.extend(records)
        if len(records) < PAGE_SIZE:
            return results

    raise RuntimeError(
        f"LTA DataMall {endpoint} exceeded the safe pagination limit "
        f"of {MAX_PAGES * PAGE_SIZE:,} records."
    )


def fetch_lta_live_data(account_key, session=None):
    """Fetch live feeds independently, preserving data when any feed fails."""
    feeds = {}
    errors = {}
    for name in ("speed_bands", "incidents", "cameras"):
        endpoint = DATAMALL_ENDPOINTS[name]
        try:
            feeds[name] = fetch_datamall_endpoint(
                endpoint, account_key, session=session
            )
        except RuntimeError as error:
            errors[name] = str(error)

    feeds.setdefault("speed_bands", [])
    feeds.setdefault("incidents", [])
    feeds.setdefault("cameras", [])
    feeds["errors"] = errors
    feeds["fetched_at"] = datetime.now(timezone.utc)
    return feeds


def _number(record, field):
    """Return a finite numeric value from a source record."""
    try:
        value = float(record[field])
    except (KeyError, TypeError, ValueError):
        return math.nan
    return value if math.isfinite(value) else math.nan


def normalize_speed_bands(records):
    """Normalize DataMall speed-band records without inventing exact speeds."""
    rows = []
    for record in records:
        if not isinstance(record, dict):
            continue
        link_id = record.get("LinkID")
        if link_id is None:
            continue
        minimum_speed = _number(record, "MinimumSpeed")
        maximum_speed = _number(record, "MaximumSpeed")
        if not (
            math.isfinite(minimum_speed)
            and math.isfinite(maximum_speed)
            and 0 <= minimum_speed <= maximum_speed
        ):
            continue
        midpoint = (minimum_speed + maximum_speed) / 2
        rows.append(
            {
                "sensor_id": str(link_id),
                "road_name": str(record.get("RoadName") or "Unknown road"),
                "road_category": str(record.get("RoadCategory") or "Unknown"),
                "speed_band": record.get("SpeedBand"),
                "minimum_speed_kmh": minimum_speed,
                "maximum_speed_kmh": maximum_speed,
                "speed_kmh": midpoint,
                "start_latitude": _number(record, "StartLat"),
                "start_longitude": _number(record, "StartLon"),
                "end_latitude": _number(record, "EndLat"),
                "end_longitude": _number(record, "EndLon"),
            }
        )
    return pd.DataFrame(rows)


def append_live_speed_snapshot(history, speed_bands, timestamp, interval_minutes):
    """Append/update a fixed-interval row of approximate speed-band midpoints."""
    timestamp = pd.Timestamp(timestamp)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")
    interval = pd.Timedelta(minutes=interval_minutes)
    if interval_minutes <= 0:
        raise ValueError("Snapshot interval must be a positive number of minutes.")
    timestamp = timestamp.floor(interval)

    snapshot = speed_bands.groupby("sensor_id")["speed_kmh"].mean()
    row = pd.DataFrame([snapshot.to_dict()], index=pd.DatetimeIndex([timestamp]))
    row.index.name = "timestamp"
    if history is not None and not history.empty:
        history = pd.concat((history, row), axis=0)
        history = history[~history.index.duplicated(keep="last")].sort_index()
    else:
        history = row
    return history.tail(288)


def build_forecast_history(history, sensor_ids, input_steps, interval_minutes):
    """Return a complete, regularly spaced model input window if one is available."""
    if history is None or history.empty:
        return None
    interval = pd.Timedelta(minutes=interval_minutes)
    latest = history.index.max()
    required_index = pd.date_range(
        end=latest, periods=input_steps, freq=interval, tz=latest.tz
    )
    window = history.reindex(required_index).reindex(columns=list(sensor_ids))
    if window.shape[0] != input_steps or window.isna().any().any():
        return None
    return window


def normalize_incidents(records):
    """Normalize incident descriptions and locations when fields are available."""
    rows = []
    for record in records:
        if not isinstance(record, dict):
            continue
        rows.append(
            {
                "type": record.get("Type") or record.get("IncidentType") or "Road incident",
                "road": record.get("RoadName") or record.get("Road") or "Road not specified",
                "message": record.get("Message") or record.get("Description") or "",
                "created_at": record.get("CreateTime") or record.get("StartTime") or "",
                "latitude": _number(record, "Latitude"),
                "longitude": _number(record, "Longitude"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["type", "road", "message", "created_at", "latitude", "longitude"],
    )


def normalize_cameras(records):
    """Normalize image links, labels, and camera locations."""
    rows = []
    for record in records:
        if not isinstance(record, dict):
            continue
        image_url = record.get("ImageLink") or record.get("ImageURL")
        if not isinstance(image_url, str):
            continue
        if urlparse(image_url).scheme not in {"https", "http"}:
            continue
        rows.append(
            {
                "camera_id": str(record.get("CameraID") or "Unknown camera"),
                "image_url": image_url,
                "latitude": _number(record, "Latitude"),
                "longitude": _number(record, "Longitude"),
                "image_metadata": record.get("ImageMetadata", ""),
            }
        )
    return pd.DataFrame(rows)


def summarize_speed_status(speed_bands, slow_threshold=55.0, congested_threshold=30.0):
    """Summarize the lower/upper live bands, preserving uncertainty in each band."""
    if speed_bands.empty:
        return {
            "links": 0,
            "average_midpoint": math.nan,
            "slow_links": 0,
            "congested_links": 0,
            "coverage_percent": 0.0,
        }
    midpoint = speed_bands["speed_kmh"]
    slow = speed_bands["minimum_speed_kmh"] < slow_threshold
    congested = speed_bands["maximum_speed_kmh"] < congested_threshold
    return {
        "links": len(speed_bands),
        "average_midpoint": float(midpoint.mean()),
        "slow_links": int(slow.sum()),
        "congested_links": int(congested.sum()),
    }
