import io
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests


# ============================================================
# STATIONS
# ============================================================

STATIONS = {
    "SER_B": {
        "name": "SER_B",
        "description": "Sermilik Research Station",
        "latitude": 65.6797,
        "longitude": -37.9174,
        "elevation_m": 28,
    },
    "MIT_B": {
        "name": "MIT_B",
        "description": "Mittivakkat bedrock station",
        "latitude": 65.7061,
        "longitude": -37.8115,
        "elevation_m": 519,
    },
    "MIT": {
        "name": "MIT",
        "description": "Mittivakkat Glacier",
        "latitude": 65.6919,
        "longitude": -37.8303,
        "elevation_m": 422,
    },
}


# Level 2 station products: hourly.
HOURLY_THREDDS_BASES = [
    "https://thredds.geus.dk/thredds/fileServer/aws/l2stations/csv/hour",
    "https://thredds01.geus.dk/thredds/fileServer/aws/l2stations/csv/hour",
]

# Level 3 site products: daily.
DAILY_THREDDS_BASES = [
    "https://thredds.geus.dk/thredds/fileServer/aws/l3sites/csv/day",
    "https://thredds01.geus.dk/thredds/fileServer/aws/l3sites/csv/day",
]

# Curated archive used when THREDDS is temporarily unavailable.
DATAVERSE_DATASET_API = (
    "https://dataverse.geus.dk/api/datasets/:persistentId/"
    "?persistentId=doi:10.22008/FK2/IW73UU"
)
DATAVERSE_FILE_API = "https://dataverse.geus.dk/api/access/datafile/{file_id}"

OUTFILE = Path(__file__).with_name("weather.json")


# ============================================================
# TEN VARIABLES USED BY THE DASHBOARD
# ============================================================

VARIABLES = {
    "temperature": {
        "label": "Air temperature",
        "unit": "°C",
        "digits": 1,
        "candidates": ["t_u", "t_i", "t_l", "air_temperature", "temperature"],
    },
    "wind_speed": {
        "label": "Wind speed",
        "unit": "m/s",
        "digits": 1,
        "candidates": ["wspd_u", "wspd_i", "wspd_l", "wind_speed"],
    },
    "wind_direction": {
        "label": "Wind direction",
        "unit": "°",
        "digits": 0,
        "candidates": ["wdir_u", "wdir_i", "wdir_l", "wind_direction"],
    },
    "humidity": {
        "label": "Relative humidity",
        "unit": "%",
        "digits": 0,
        "candidates": [
            "rh_u_wrt_ice_or_water",
            "rh_i_wrt_ice_or_water",
            "rh_l_wrt_ice_or_water",
            "rh_u",
            "rh_i",
            "rh_l",
            "relative_humidity",
            "humidity",
        ],
    },
    "pressure": {
        "label": "Air pressure",
        "unit": "hPa",
        "digits": 0,
        "candidates": ["p_u", "p_i", "p_l", "air_pressure", "pressure"],
    },
    "precipitation": {
        "label": "Precipitation",
        "unit": "mm",
        "digits": 1,
        "candidates": ["precip_u", "precip_i", "precip_l", "precipitation"],
    },
    "boom_height": {
        "label": "Boom height",
        "unit": "m",
        "digits": 2,
        "candidates": ["z_boom_u", "z_boom_i", "z_boom_l", "boom_height"],
    },
    "downward_radiation": {
        "label": "Downward radiation",
        "unit": "W/m²",
        "digits": 0,
        "candidates": ["dsr", "downward_shortwave_radiation", "shortwave_down"],
    },
    "upward_radiation": {
        "label": "Upward radiation",
        "unit": "W/m²",
        "digits": 0,
        "candidates": ["usr", "upward_shortwave_radiation", "shortwave_up"],
    },
    "albedo": {
        "label": "Albedo",
        "unit": "",
        "digits": 2,
        "candidates": ["albedo", "alb"],
    },
}

VARIABLE_KEYS = list(VARIABLES.keys())


# ============================================================
# HTTP / DOWNLOAD HELPERS
# ============================================================

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "sermilik-weather-dashboard/3.0",
})

_DATAVERSE_FILES = None


def parse_csv(content: bytes, filename: str) -> pd.DataFrame:
    """Read a GEUS CSV and reject HTML/error responses."""

    stripped = content.lstrip().lower()
    if stripped.startswith(b"<html") or stripped.startswith(b"<!doctype html"):
        preview = content[:200].decode("utf-8", errors="replace")
        raise RuntimeError(f"{filename} returned HTML instead of CSV: {preview}")

    try:
        df = pd.read_csv(io.BytesIO(content), low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"Could not parse {filename} as CSV: {exc}") from exc

    if df.empty:
        raise RuntimeError(f"{filename} contained no rows.")

    return df


def download_from_thredds(station_id: str, resolution: str):
    """Try both THREDDS hostnames."""

    if resolution == "hourly":
        bases = HOURLY_THREDDS_BASES
        suffix = "hour"
    elif resolution == "daily":
        bases = DAILY_THREDDS_BASES
        suffix = "day"
    else:
        raise ValueError(f"Unsupported resolution: {resolution}")

    filename = f"{station_id}_{suffix}.csv"
    errors = []

    for base in bases:
        url = f"{base}/{filename}"
        print(f"Trying THREDDS: {url}")

        try:
            response = SESSION.get(
                url,
                timeout=(20, 120),
                allow_redirects=True,
            )
            response.raise_for_status()

            if len(response.content) < 100:
                raise RuntimeError("Downloaded file was unexpectedly small.")

            df = parse_csv(response.content, filename)
            print(
                f"THREDDS OK: {filename}: "
                f"{len(df)} rows, {len(df.columns)} columns"
            )
            return df, url, f"GEUS THREDDS {resolution}"

        except Exception as exc:
            print(f"THREDDS failed for {url}: {exc}")
            errors.append(f"{url}: {exc}")

    raise RuntimeError(" | ".join(errors))


def get_dataverse_file_index():
    """Load the latest GEUS Dataverse file list once per workflow run."""

    global _DATAVERSE_FILES

    if _DATAVERSE_FILES is not None:
        return _DATAVERSE_FILES

    print("Loading GEUS Dataverse metadata for fallback...")

    response = SESSION.get(
        DATAVERSE_DATASET_API,
        timeout=(20, 120),
        allow_redirects=True,
    )
    response.raise_for_status()

    payload = response.json()
    files = payload["data"]["latestVersion"]["files"]

    index = {}
    for item in files:
        data_file = item.get("dataFile", {})
        filename = data_file.get("filename")
        file_id = data_file.get("id")
        if filename and file_id is not None:
            index[filename] = file_id

    _DATAVERSE_FILES = index
    print(f"Dataverse metadata OK: {len(index)} files indexed")
    return index


def download_from_dataverse(station_id: str, resolution: str):
    """Download the matching current CSV from GEUS Dataverse."""

    suffix = "hour" if resolution == "hourly" else "day"
    filename = f"{station_id}_{suffix}.csv"

    index = get_dataverse_file_index()
    file_id = index.get(filename)

    if file_id is None:
        raise RuntimeError(f"{filename} was not found in the latest Dataverse version.")

    url = DATAVERSE_FILE_API.format(file_id=file_id)
    print(f"Trying Dataverse fallback: {filename} (file ID {file_id})")

    response = SESSION.get(
        url,
        timeout=(20, 300),
        allow_redirects=True,
    )
    response.raise_for_status()

    df = parse_csv(response.content, filename)
    print(
        f"Dataverse OK: {filename}: "
        f"{len(df)} rows, {len(df.columns)} columns"
    )
    return df, url, f"GEUS Dataverse {resolution} fallback"


def download_csv(station_id: str, resolution: str):
    """THREDDS first, Dataverse second."""

    try:
        return download_from_thredds(station_id, resolution)
    except Exception as thredds_error:
        print(
            f"{station_id} {resolution} THREDDS unavailable; "
            f"switching to Dataverse. Reason: {thredds_error}"
        )

    try:
        return download_from_dataverse(station_id, resolution)
    except Exception as dataverse_error:
        raise RuntimeError(
            f"Both THREDDS and Dataverse failed for "
            f"{station_id} {resolution}: {dataverse_error}"
        ) from dataverse_error


# ============================================================
# DATA PREPARATION
# ============================================================


def find_time_column(df: pd.DataFrame):
    possible = ["time", "timestamp", "datetime", "date"]
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible:
        if name in lookup:
            return lookup[name]

    for column in df.columns[:10]:
        parsed = pd.to_datetime(
            df[column],
            errors="coerce",
            utc=True,
        )
        if parsed.notna().sum() > len(df) * 0.8:
            return column

    raise RuntimeError(
        f"Could not identify time column. Columns: {list(df.columns)}"
    )


def clean_number(value):
    try:
        number = float(value)
        if np.isfinite(number):
            return number
    except (TypeError, ValueError):
        pass
    return None


def iso_time(value):
    if value is None or pd.isna(value):
        return None

    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")

    return stamp.isoformat()


def get_numeric_series(df: pd.DataFrame, candidates):
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        column = lookup.get(candidate.lower())
        if column is None:
            continue

        series = pd.to_numeric(df[column], errors="coerce")
        if series.notna().any():
            return series, str(column)

    return pd.Series(np.nan, index=df.index, dtype=float), None


def prepare_source(raw: pd.DataFrame, resolution: str):
    """Convert an hourly or daily GEUS file to the ten dashboard fields."""

    time_column = find_time_column(raw)
    df = raw.copy()

    df["_time"] = pd.to_datetime(
        df[time_column],
        errors="coerce",
        utc=True,
    )

    df = (
        df[df["_time"].notna()]
        .sort_values("_time")
        .drop_duplicates(subset="_time", keep="last")
        .reset_index(drop=True)
    )

    if df.empty:
        raise RuntimeError(f"The {resolution} file contained no valid rows.")

    output = pd.DataFrame({
        "_time": df["_time"],
        "_resolution": resolution,
    })
    source_columns = {}

    for key, config in VARIABLES.items():
        series, source_column = get_numeric_series(df, config["candidates"])
        output[key] = series.to_numpy()
        source_columns[key] = source_column

    pressure_values = output["pressure"].dropna()
    if not pressure_values.empty and pressure_values.median() > 2000:
        output["pressure"] = output["pressure"] / 100.0

    if not output["albedo"].notna().any():
        with np.errstate(divide="ignore", invalid="ignore"):
            albedo = output["upward_radiation"] / output["downward_radiation"]

        albedo = albedo.where(output["downward_radiation"] > 5)
        albedo = albedo.where((albedo >= 0) & (albedo <= 1.2))
        output["albedo"] = albedo
        source_columns["albedo"] = "calculated from upward/downward radiation"

    return output, source_columns


def rows_with_measurements(df: pd.DataFrame):
    return df[VARIABLE_KEYS].notna().any(axis=1)


# ============================================================
# MIT: HOURLY TO DAILY TRANSITION
# ============================================================


def merge_hourly_and_daily(hourly: pd.DataFrame, daily: pd.DataFrame):
    """
    Use hourly MIT data while it exists, then use daily MIT values.

    If the final hourly day is incomplete, the daily value replaces the
    partial hourly day. If it is complete through 23:00 UTC, daily data begin
    on the following day.
    """

    hourly = hourly[rows_with_measurements(hourly)].copy()
    daily = daily[rows_with_measurements(daily)].copy()

    if hourly.empty and daily.empty:
        raise RuntimeError("Neither hourly nor daily MIT data contained values.")

    if hourly.empty:
        return daily.reset_index(drop=True), {
            "hourly_end": None,
            "last_complete_hourly_day": None,
            "daily_start": iso_time(daily["_time"].min()),
            "first_daily_row_used": iso_time(daily["_time"].min()),
        }

    if daily.empty:
        return hourly.reset_index(drop=True), {
            "hourly_end": iso_time(hourly["_time"].max()),
            "last_complete_hourly_day": None,
            "daily_start": None,
            "first_daily_row_used": None,
        }

    hourly_end = hourly["_time"].max()
    last_hourly_day = hourly_end.normalize()

    final_day_rows = hourly[hourly["_time"].dt.normalize() == last_hourly_day]
    final_day_hours = set(final_day_rows["_time"].dt.hour.tolist())

    # Require the late evening value and most of the day before treating the
    # last hourly day as complete.
    final_day_complete = (
        23 in final_day_hours
        and len(final_day_hours) >= 20
    )

    if final_day_complete:
        last_complete_hourly_day = last_hourly_day
        daily_start_day = last_hourly_day + pd.Timedelta(days=1)
    else:
        last_complete_hourly_day = last_hourly_day - pd.Timedelta(days=1)
        daily_start_day = last_hourly_day

    hourly_keep = hourly[
        hourly["_time"].dt.normalize() < daily_start_day
    ].copy()

    daily_keep = daily[
        daily["_time"].dt.normalize() >= daily_start_day
    ].copy()

    combined = pd.concat(
        [hourly_keep, daily_keep],
        ignore_index=True,
    )

    combined = (
        combined
        .sort_values("_time")
        .drop_duplicates(subset="_time", keep="last")
        .reset_index(drop=True)
    )

    transition = {
        "hourly_end": iso_time(hourly_end),
        "last_complete_hourly_day": iso_time(last_complete_hourly_day),
        "daily_start": iso_time(daily_start_day),
        "first_daily_row_used": (
            iso_time(daily_keep["_time"].min())
            if not daily_keep.empty
            else None
        ),
    }

    print(
        "MIT transition: "
        f"last hourly value={transition['hourly_end']}; "
        f"daily rows used from={transition['first_daily_row_used']}"
    )

    return combined, transition


# ============================================================
# OUTPUT
# ============================================================


def last_valid(df: pd.DataFrame, key: str):
    valid = df[key].notna()
    if not valid.any():
        return None, None, None

    index = df.index[valid][-1]
    return (
        clean_number(df.loc[index, key]),
        iso_time(df.loc[index, "_time"]),
        str(df.loc[index, "_resolution"]),
    )


def build_station_output(
    station_id,
    metadata,
    combined,
    source_label,
    source_urls,
    freshness_hours,
    transition=None,
):
    if combined is None or combined.empty:
        raise RuntimeError(f"{station_id}: combined series is empty.")

    combined = (
        combined
        .sort_values("_time")
        .drop_duplicates(subset="_time", keep="last")
        .reset_index(drop=True)
    )

    newest_time = combined["_time"].max()
    latest_measurements = {}

    for key, config in VARIABLES.items():
        value, timestamp, resolution = last_valid(combined, key)
        latest_measurements[key] = {
            "label": config["label"],
            "unit": config["unit"],
            "digits": config["digits"],
            "value": value,
            "time": timestamp,
            "resolution": resolution,
        }

    valid_times = [
        item["time"]
        for item in latest_measurements.values()
        if item["time"] is not None
    ]

    latest_time = (
        max(valid_times, key=lambda x: pd.Timestamp(x))
        if valid_times
        else iso_time(newest_time)
    )

    month_start = newest_time - pd.Timedelta(days=30)
    history_df = combined[combined["_time"] >= month_start]

    history = []
    for _, row in history_df.iterrows():
        item = {
            "time": iso_time(row["_time"]),
            "resolution": str(row["_resolution"]),
        }
        for key in VARIABLE_KEYS:
            item[key] = clean_number(row[key])
        history.append(item)

    output = {
        "id": station_id,
        "name": metadata["name"],
        "description": metadata["description"],
        "latitude": metadata["latitude"],
        "longitude": metadata["longitude"],
        "elevation_m": metadata["elevation_m"],
        "source": source_label,
        "source_urls": source_urls,
        "freshness_hours": freshness_hours,
        "latest": {"time": latest_time},
        "latest_measurements": latest_measurements,
        "history": history,
    }

    if transition is not None:
        output["resolution_transition"] = transition

    return output


# ============================================================
# STATION PROCESSING
# ============================================================


def process_hourly_station(station_id, metadata):
    raw, url, source = download_csv(station_id, "hourly")
    hourly, _ = prepare_source(raw, "hourly")

    return build_station_output(
        station_id=station_id,
        metadata=metadata,
        combined=hourly,
        source_label=source,
        source_urls={"hourly": url},
        freshness_hours=5,
    )


def process_mit_station(metadata):
    hourly = None
    daily = None
    hourly_url = None
    daily_url = None
    hourly_source = None
    daily_source = None
    errors = []

    try:
        raw_hourly, hourly_url, hourly_source = download_csv("MIT", "hourly")
        hourly, _ = prepare_source(raw_hourly, "hourly")
    except Exception as exc:
        errors.append(f"hourly: {exc}")
        print(f"MIT hourly source failed: {exc}")

    try:
        raw_daily, daily_url, daily_source = download_csv("MIT", "daily")
        daily, _ = prepare_source(raw_daily, "daily")
    except Exception as exc:
        errors.append(f"daily: {exc}")
        print(f"MIT daily source failed: {exc}")

    if hourly is None and daily is None:
        raise RuntimeError(
            "MIT hourly and daily sources both failed: " + " | ".join(errors)
        )

    if hourly is None:
        combined = daily
        transition = {
            "hourly_end": None,
            "last_complete_hourly_day": None,
            "daily_start": iso_time(daily["_time"].min()),
            "first_daily_row_used": iso_time(daily["_time"].min()),
        }
        source_label = daily_source
    elif daily is None:
        combined = hourly
        transition = {
            "hourly_end": iso_time(hourly["_time"].max()),
            "last_complete_hourly_day": None,
            "daily_start": None,
            "first_daily_row_used": None,
        }
        source_label = hourly_source
    else:
        combined, transition = merge_hourly_and_daily(hourly, daily)
        source_label = f"{hourly_source} + {daily_source}"

    source_urls = {}
    if hourly_url:
        source_urls["hourly"] = hourly_url
    if daily_url:
        source_urls["daily"] = daily_url

    return build_station_output(
        station_id="MIT",
        metadata=metadata,
        combined=combined,
        source_label=source_label,
        source_urls=source_urls,
        freshness_hours=48,
        transition=transition,
    )


# ============================================================
# PREVIOUS-DATA SAFETY NET
# ============================================================


def load_previous_weather():
    if not OUTFILE.exists():
        return None

    try:
        with OUTFILE.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if isinstance(payload, dict) and isinstance(payload.get("stations"), dict):
            return payload
    except Exception as exc:
        print(f"Could not read previous weather.json: {exc}")

    return None


# ============================================================
# MAIN
# ============================================================


def main():
    previous = load_previous_weather()
    previous_stations = previous.get("stations", {}) if previous else {}

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stations": {},
        "failures": [],
    }

    updated_count = 0

    for station_id, metadata in STATIONS.items():
        print()
        print("=" * 60)
        print(f"Processing {station_id}")
        print("=" * 60)

        try:
            if station_id == "MIT":
                station_result = process_mit_station(metadata)
            else:
                station_result = process_hourly_station(station_id, metadata)

            result["stations"][station_id] = station_result
            updated_count += 1
            print(f"{station_id}: SUCCESS")

        except Exception as exc:
            error_text = str(exc)
            print(f"{station_id}: FAILED: {error_text}")
            result["failures"].append({
                "station": station_id,
                "error": error_text,
            })

            # Keep the dashboard working during a temporary GEUS outage.
            if station_id in previous_stations:
                cached = previous_stations[station_id]
                cached["update_warning"] = error_text
                result["stations"][station_id] = cached
                print(f"{station_id}: using previous weather.json data")

    if not result["stations"]:
        raise RuntimeError(
            "No station could be downloaded and no previous weather.json was available."
        )

    # If absolutely nothing was refreshed, preserve the old generation time so
    # the dashboard does not pretend that stale data were newly generated.
    if updated_count == 0 and previous and previous.get("generated_at"):
        result["generated_at"] = previous["generated_at"]

    with OUTFILE.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print()
    print("weather.json successfully written")
    print("Fresh stations:", updated_count)
    print("Stations delivered:", ", ".join(result["stations"].keys()))

    if result["failures"]:
        print("Failures handled with fallback/cache:", result["failures"])


if __name__ == "__main__":
    main()
