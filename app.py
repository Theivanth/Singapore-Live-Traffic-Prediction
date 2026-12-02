"""Simple Streamlit dashboard for live Singapore traffic conditions."""

import math
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from traffic_forecasting.lta_datamall import (
    fetch_lta_live_data,
    normalize_cameras,
    normalize_incidents,
    normalize_speed_bands,
    summarize_speed_status,
)


SLOW_SPEED_KMH = 55.0
CONGESTED_SPEED_KMH = 30.0
CAMERA_ROAD_MATCH_KM = 0.3
MAX_ROAD_CAMERAS = 5

load_dotenv()

st.set_page_config(
    page_title="Singapore Live Traffic",
    page_icon="🚦",
    layout="wide",
)


def build_heavy_traffic_feed(speed_bands):
    """Rank roads with congested speed bands for the live hotspot feed."""
    congested = speed_bands[
        speed_bands["maximum_speed_kmh"] < CONGESTED_SPEED_KMH
    ].copy()
    columns = ["Road", "Congested links", "Slowest speed band"]
    if congested.empty:
        return pd.DataFrame(
            columns=columns
        )

    congested["affected_links"] = congested.groupby("road_name")[
        "sensor_id"
    ].transform("count")
    summary = congested.sort_values("minimum_speed_kmh").drop_duplicates(
        "road_name"
    )
    summary = summary.sort_values(
        ["affected_links", "minimum_speed_kmh"],
        ascending=[False, True],
    ).head(15)
    summary["slowest_band"] = summary.apply(
        lambda row: (
            f"{row['minimum_speed_kmh']:.0f}–"
            f"{row['maximum_speed_kmh']:.0f} km/h"
        ),
        axis=1,
    )
    return summary.rename(
        columns={
            "road_name": "Road",
            "affected_links": "Congested links",
            "slowest_band": "Slowest speed band",
        }
    )[columns]


def build_congestion_map(speed_bands, road_names):
    """Map only congested link locations for roads in the heavy-traffic feed."""
    congested = speed_bands[
        speed_bands["maximum_speed_kmh"].lt(CONGESTED_SPEED_KMH)
        & speed_bands["road_name"].isin(road_names)
    ].dropna(subset=["start_latitude", "start_longitude"])
    points = congested[["start_latitude", "start_longitude"]].rename(
        columns={"start_latitude": "latitude", "start_longitude": "longitude"}
    )
    if len(points) > 2500:
        points = points.iloc[:: max(1, len(points) // 2500)].head(2500)
    return points


def build_major_road_camera_feed(cameras, speed_bands):
    """Match LTA cameras to nearby monitored roads and select five distinct roads."""
    columns = ["road_name", "camera_id", "image_url", "distance_km"]
    if cameras.empty or speed_bands.empty:
        return pd.DataFrame(columns=columns)

    links = speed_bands.dropna(
        subset=["start_latitude", "start_longitude", "road_name"]
    ).copy()
    camera_points = cameras.dropna(subset=["latitude", "longitude"]).copy()
    if links.empty or camera_points.empty:
        return pd.DataFrame(columns=columns)

    links["road_link_count"] = links.groupby("road_name")["sensor_id"].transform(
        "nunique"
    )
    camera_rows = []
    for camera in camera_points.itertuples(index=False):
        latitude_delta = (links["start_latitude"] - camera.latitude) * 111.32
        longitude_delta = (
            (links["start_longitude"] - camera.longitude)
            * 111.32
            * abs(math.cos(math.radians(camera.latitude)))
        )
        distances = (latitude_delta.pow(2) + longitude_delta.pow(2)).pow(0.5)
        closest_link_index = distances.idxmin()
        distance_km = float(distances.loc[closest_link_index])
        if distance_km > CAMERA_ROAD_MATCH_KM:
            continue
        link = links.loc[closest_link_index]
        camera_rows.append(
            {
                "road_name": link["road_name"],
                "camera_id": camera.camera_id,
                "image_url": camera.image_url,
                "distance_km": distance_km,
                "road_category": link["road_category"],
                "road_link_count": link["road_link_count"],
            }
        )

    if not camera_rows:
        return pd.DataFrame(columns=columns)
    matched = pd.DataFrame(camera_rows)
    categories = matched["road_category"].str.lower()
    matched["road_class_priority"] = 3
    matched.loc[categories.str.contains("arterial", na=False), "road_class_priority"] = 2
    matched.loc[categories.str.contains("major arterial", na=False), "road_class_priority"] = 1
    matched.loc[categories.str.contains("expressway", na=False), "road_class_priority"] = 0
    matched = matched.sort_values(
        ["road_class_priority", "road_link_count", "distance_km"],
        ascending=[True, False, True],
    ).drop_duplicates("road_name")
    return matched.head(MAX_ROAD_CAMERAS)[columns].reset_index(drop=True)


def build_incident_table(incidents):
    """Format LTA incidents with readable locations and accident labels."""
    if incidents.empty:
        return incidents
    display = incidents.copy()

    def format_location(row):
        road = row["road"]
        if pd.notna(road) and road != "Road not specified":
            return road
        if pd.notna(row["latitude"]) and pd.notna(row["longitude"]):
            return f"{row['latitude']:.5f}, {row['longitude']:.5f}"
        return "Location not provided"

    display["Location"] = display.apply(format_location, axis=1)
    display["Type"] = display["type"].fillna("Road incident")
    display.loc[
        display["Type"].str.contains("accident", case=False, na=False), "Type"
    ] = "Accident"
    display["Details"] = display["message"].replace("", "No additional details")
    return display[["Type", "Details", "Location"]]


@st.cache_data(ttl=300, show_spinner=False)
def cached_live_data(account_key):
    """Share a refreshed snapshot of speed, incident, and camera feeds."""
    return fetch_lta_live_data(account_key)


@st.fragment(run_every="300s")
def render_live_traffic():
    """Refresh and display live traffic speeds, congested roads, and incidents."""
    st.title("Singapore Live Traffic")
    st.caption("Live road speeds, congestion hotspots, and reported incidents")

    account_key = os.getenv("LTA_ACCOUNT_KEY", "").strip()
    if not account_key:
        st.error(
            "Live traffic is not configured. Add your LTA DataMall AccountKey "
            "as LTA_ACCOUNT_KEY in the project .env file, then restart the app."
        )
        st.link_button("Open LTA DataMall", "https://datamall.lta.gov.sg/")
        return

    try:
        with st.spinner("Getting the latest traffic update from LTA..."):
            live_data = cached_live_data(account_key)
    except (RuntimeError, ValueError, OSError) as error:
        st.error(f"Could not load live LTA traffic: {error}")
        return

    speed_bands = normalize_speed_bands(live_data["speed_bands"])
    incidents = normalize_incidents(live_data["incidents"])
    cameras = normalize_cameras(live_data.get("cameras", []))
    updated = pd.Timestamp(live_data["fetched_at"]).tz_convert("Asia/Singapore")
    feed_errors = live_data["errors"]
    speed_error = feed_errors.get("speed_bands")
    incident_error = feed_errors.get("incidents")
    camera_error = feed_errors.get("cameras")
    summary = summarize_speed_status(
        speed_bands,
        slow_threshold=SLOW_SPEED_KMH,
        congested_threshold=CONGESTED_SPEED_KMH,
    )
    incident_table = build_incident_table(incidents)
    accident_count = (
        int(incidents["type"].str.contains("accident", case=False, na=False).sum())
        if not incident_error
        else None
    )

    st.caption(
        f"Checked {updated.strftime('%d %b %Y, %H:%M SGT')} · "
        "Automatically refreshes every 5 minutes"
    )

    metrics = st.columns(3)
    metrics[0].metric(
        "Average speed",
        f"{summary['average_midpoint']:.0f} km/h"
        if not speed_error and not speed_bands.empty
        else "Unavailable",
        "Estimated from LTA speed-band midpoints"
        if not speed_error and not speed_bands.empty
        else "Speed feed unavailable",
    )
    metrics[1].metric(
        "Congested links",
        f"{summary['congested_links']:,}"
        if not speed_error and not speed_bands.empty
        else "Unavailable",
        f"Below {CONGESTED_SPEED_KMH:.0f} km/h"
        if not speed_error and not speed_bands.empty
        else "Speed feed unavailable",
    )
    metrics[2].metric(
        "Incidents / accidents",
        f"{len(incidents)} total" if not incident_error else "Unavailable",
        f"{accident_count} accidents"
        if accident_count is not None
        else "Incident feed unavailable",
    )

    st.subheader("Heavy traffic areas")
    if speed_error:
        st.error(f"Could not load LTA road speeds: {speed_error}")
    elif speed_bands.empty:
        st.error("LTA did not return usable live road-speed data.")
    else:
        heavy_traffic_feed = build_heavy_traffic_feed(speed_bands)
        table_roads = heavy_traffic_feed["Road"].tolist()
        map_column, roads_column = st.columns((1, 1))
        with map_column:
            congestion_map = build_congestion_map(speed_bands, table_roads)
            if congestion_map.empty:
                st.info("No heavy-traffic hotspots with map coordinates right now.")
            else:
                st.map(congestion_map, latitude="latitude", longitude="longitude")
                st.caption("Map and feed highlight links below 30 km/h.")
        with roads_column:
            if heavy_traffic_feed.empty:
                st.success("No heavy-traffic hotspots in the latest LTA update.")
            else:
                st.dataframe(
                    heavy_traffic_feed,
                    width="stretch",
                    hide_index=True,
                    height=min(450, 38 + 35 * len(heavy_traffic_feed)),
                )

    st.subheader("Road incidents and accidents")
    if incident_error:
        st.error(f"Could not load LTA road incidents: {incident_error}")
    elif incident_table.empty:
        st.success("LTA reports no active road incidents.")
    else:
        st.dataframe(
            incident_table,
            width="stretch",
            hide_index=True,
        )

    st.subheader("Live camera snapshots — major roads")
    if camera_error:
        st.error(f"Could not load LTA traffic cameras: {camera_error}")
    elif cameras.empty:
        st.info("LTA did not return any live traffic-camera images.")
    elif speed_bands.empty:
        st.info("Road names cannot be matched until the live speed feed is available.")
    else:
        camera_feed = build_major_road_camera_feed(cameras, speed_bands)
        if camera_feed.empty:
            st.info("No camera images could be matched to a nearby monitored road.")
        else:
            st.caption(
                "Up to five distinct roads, prioritizing expressways, major "
                "arterials, then roads with the most monitored links. Labels match cameras to "
                "speed sensors within 300 m."
            )
            for start in range(0, len(camera_feed), 3):
                image_columns = st.columns(3)
                for column, camera in zip(
                    image_columns, camera_feed.iloc[start : start + 3].itertuples()
                ):
                    with column:
                        st.image(
                            camera.image_url,
                            caption=f"{camera.road_name} · Camera {camera.camera_id}",
                            width="stretch",
                        )

    with st.expander("About the speed estimate"):
        st.write(
            "LTA reports speed ranges rather than exact speeds. The network average "
            "is estimated from those ranges' midpoints. A road is marked congested "
            "when the top of its reported speed band is below 30 km/h."
        )
    st.caption(
        "Contains information from [LTA DataMall]"
        "(https://datamall.lta.gov.sg/) traffic feeds accessed on "
        f"{updated.strftime('%d %b %Y')}, made available under the "
        "[Singapore Open Data Licence v1.0]"
        "(https://datamall.lta.gov.sg/content/datamall/en/SingaporeOpenDataLicence.html). "
        "[OneMotoring traffic updates and road closures]"
        "(https://onemotoring.lta.gov.sg/content/onemotoring/home/driving/traffic_information/"
        "traffic_updates_and_road_closures.html). This project is not endorsed by LTA."
    )


def main():
    """Run the live-only traffic dashboard."""
    st.markdown(
        "<style>[data-testid='stSidebar']{display:none}</style>",
        unsafe_allow_html=True,
    )
    render_live_traffic()


if __name__ == "__main__":
    main()
