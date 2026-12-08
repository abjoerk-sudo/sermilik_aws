import io
import json
from datetime import datetime, timezone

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


# Level 2 station products are hourly.
HOURLY_BASES = [
    "https://thredds.geus.dk/thredds/fileServer/aws/l2stations/csv/hour",
    "https://thredds01.geus.dk/thredds/fileServer/aws/l2stations/csv/hour",
]

# Level 3 site products are available at daily resolution.
DAILY_BASES = [
    "https://thredds.geus.dk/thredds/fileServer/aws/l3sites/csv/day",
    "https://thredds01.geus.dk/thredds/fileServer/aws/l3sites/csv/day",
]


# ============================================================
# TEN VARIABLES USED BY THE DASHBOARD
# ============================================================

VARIABLES = {
    "temperature": {
        "label": "Air temperature",
        "unit": "°C",
        "digits": 1,
        "candidates": [
            "t_u",
            "t_i",
            "t_l",
            "air_temperature",
            "temperature",
        ],
    },
    "wind_speed": {
        "label": "Wind speed",
        "unit": "m/s",
        "digits": 1,
        "candidates": [
            "wspd_u",
            "wspd_i",
            "wspd_l",
            "wind_speed",
        ],
    },
    "wind_direction": {
        "label": "Wind direction",
        "unit": "°",
        "digits": 0,
        "candidates": [
            "wdir_u",
            "wdir_i",
            "wdir_l",
            "wind_direction",
        ],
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
        "candidates": [
            "p_u",
            "p_i",
            "p_l",
            "air_pressure",
            "pressure",
        ],
    },
    "precipitation": {
        "label": "Precipitation",
        "unit": "mm",
        "digits": 1,
        "candidates": [
            "precip_u",
            "precip_i",
            "precip_l",
            "precipitation",
        ],
    },
    "boom_height": {
        "label": "Boom height",
        "unit": "m",
        "digits": 2,
        "candidates": [
            "z_boom_u",
            "z_boom_i",
            "z_boom_l",
            "boom_height",
        ],
    },
    "downward_radiation": {
        "label": "Downward radiation",
        "unit": "W/m²",
        "digits": 0,
        "candidates": [
            "dsr",
            "downward_shortwave_radiation",
            "shortwave_down",
        ],
    },
    "upward_radiation": {
        "label": "Upward radiation",
        "unit": "W/m²",
        "digits": 0,
        "candidates": [
            "usr",
            "upward_shortwave_radiation",
            "shortwave_up",
        ],
    },
    "albedo": {
        "label": "Albedo",
        "unit": "",
        "digits": 2,
        "candidates": [
            "albedo",
            "alb",
        ],
    },
}

VARIABLE_KEYS = list(VARIABLES.keys())


# ============================================================
# DOWNLOAD
# ============================================================

SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": "sermilik-weather-dashboard/2.0",
})


def download_csv(station_id, bases, suffix):
    """Download one GEUS CSV, trying both THREDDS hostnames."""

    errors = []

    for base in bases:
        url = f"{base}/{station_id}_{suffix}.csv"
        print(f"Trying: {url}")

        try:
            response = SESSION.get(
                url,
                timeout=(20, 180),
                allow_redirects=True,
            )
            response.raise_for_status()

            if len(response.content) < 100:
                raise RuntimeError("Downloaded file was unexpectedly small.")

            df = pd.read_csv(
                io.BytesIO(response.content),
                low_memory=False,
            )

            if df.empty:
                raise RuntimeError("CSV contained no rows.")

            print(
                f"Downloaded {station_id}_{suffix}.csv: "
                f"{len(df)} rows, {len(df.columns)} columns"
            )
            return df, url

        except Exception as exc:
            print(f"Failed from {url}: {exc}")
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        f"All download attempts for {station_id}_{suffix}.csv failed: "
        + " | ".join(errors)
    )


# ============================================================
# PREPARATION HELPERS
# ============================================================


def find_time_column(df):
    possible = ["time", "timestamp", "datetime", "date"]
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible:
        if name in lookup:
            return lookup[name]

    # Fallback: inspect the first few columns.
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
        value = float(value)
        if np.isfinite(value):
            return value
    except Exception:
        pass
    return None


def iso_time(value):
    if value is None or pd.isna(value):
        return None

    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")

    return stamp.isoformat()


def get_numeric_series(df, candidates):
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        column = lookup.get(candidate.lower())
        if column is None:
            continue

        series = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if series.notna().any():
            return series, str(column)

    return (
        pd.Series(np.nan, index=df.index, dtype=float),
        None,
    )


def prepare_source(raw, resolution):
    """Convert a GEUS hourly or daily CSV to the dashboard's ten fields."""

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
        series, source_column = get_numeric_series(
            df,
            config["candidates"],
        )
        output[key] = series.to_numpy()
        source_columns[key] = source_column

    # Some sources may provide pressure in Pa rather than hPa.
    pressure_values = output["pressure"].dropna()
    if not pressure_values.empty and pressure_values.median() > 2000:
        output["pressure"] = output["pressure"] / 100.0

    # If albedo is not explicitly present, derive it from shortwave radiation.
    if not output["albedo"].notna().any():
        with np.errstate(divide="ignore", invalid="ignore"):
            albedo = (
                output["upward_radiation"]
                / output["downward_radiation"]
            )

        albedo = albedo.where(output["downward_radiation"] > 5)
        albedo = albedo.where((albedo >= 0) & (albedo <= 1.2))
        output["albedo"] = albedo
        source_columns["albedo"] = "calculated from upward/downward radiation"

    return output, source_columns


def rows_with_measurements(df):
    return df[VARIABLE_KEYS].notna().any(axis=1)


# ============================================================
# MIT: HOURLY TO DAILY TRANSITION
# ============================================================


def merge_hourly_and_daily(hourly, daily):
    """
    Keep hourly data through the last complete hourly day.

    If the final hourly day is incomplete, discard that partial day and use
    the daily value for the same date. Daily rows are then appended from the
    first day without complete hourly coverage.
    """

    hourly_valid = rows_with_measurements(hourly)
    daily_valid = rows_with_measurements(daily)

    hourly = hourly[hourly_valid].copy()
    daily = daily[daily_valid].copy()

    if hourly.empty and daily.empty:
        raise RuntimeError("Neither hourly nor daily MIT data contained values.")

    if hourly.empty:
        combined = daily.copy()
        transition = {
            "hourly_end": None,
            "daily_start": iso_time(daily["_time"].min()),
            "last_complete_hourly_day": None,
        }
        return combined, transition

    if daily.empty:
        combined = hourly.copy()
        transition = {
            "hourly_end": iso_time(hourly["_time"].max()),
            "daily_start": None,
            "last_complete_hourly_day": None,
        }
        return combined, transition

    hourly_end = hourly["_time"].max()

    # Hourly timestamps indicate the start of the averaging hour. A day with
    # a 23:00 record is treated as complete. Otherwise the final day is
    # considered partial and is replaced by the corresponding daily average.
    if hourly_end.hour >= 23:
        last_complete_hourly_day = hourly_end.normalize()
    else:
        last_complete_hourly_day = (
            hourly_end.normalize() - pd.Timedelta(days=1)
        )

    daily_start = last_complete_hourly_day + pd.Timedelta(days=1)

    hourly_keep = hourly[
        hourly["_time"] < daily_start
    ].copy()

    daily_keep = daily[
        daily["_time"] >= daily_start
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
        "daily_start": iso_time(daily_start),
        "first_daily_row_used": (
            iso_time(daily_keep["_time"].min())
            if not daily_keep.empty
            else None
        ),
    }

    print(
        "MIT transition: "
        f"last hourly value={transition['hourly_end']}, "
        f"daily series starts={transition['first_daily_row_used']}"
    )

    return combined, transition


# ============================================================
# OUTPUT HELPERS
# ============================================================


def last_valid(df, key):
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
    if combined.empty:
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
        "latest": {
            "time": latest_time,
        },
        "latest_measurements": latest_measurements,
        "history": history,
    }

    if transition is not None:
        output["resolution_transition"] = transition

    return output


# ============================================================
# PROCESS STATIONS
# ============================================================


def process_hourly_station(station_id, metadata):
    raw_hourly, hourly_url = download_csv(
        station_id,
        HOURLY_BASES,
        "hour",
    )
    hourly, _ = prepare_source(raw_hourly, "hourly")

    return build_station_output(
        station_id=station_id,
        metadata=metadata,
        combined=hourly,
        source_label="GEUS THREDDS L2 hourly",
        source_urls={"hourly": hourly_url},
        freshness_hours=5,
    )


def process_mit_station(metadata):
    hourly = None
    daily = None
    hourly_url = None
    daily_url = None
    errors = []

    try:
        raw_hourly, hourly_url = download_csv(
            "MIT",
            HOURLY_BASES,
            "hour",
        )
        hourly, _ = prepare_source(raw_hourly, "hourly")
    except Exception as exc:
        errors.append(f"hourly: {exc}")
        print(f"MIT hourly download failed: {exc}")

    try:
        raw_daily, daily_url = download_csv(
            "MIT",
            DAILY_BASES,
            "day",
        )
        daily, _ = prepare_source(raw_daily, "daily")
    except Exception as exc:
        errors.append(f"daily: {exc}")
        print(f"MIT daily download failed: {exc}")

    if hourly is None and daily is None:
        raise RuntimeError("MIT hourly and daily downloads both failed: " + " | ".join(errors))

    if hourly is None:
        combined = daily
        transition = {
            "hourly_end": None,
            "last_complete_hourly_day": None,
            "daily_start": iso_time(daily["_time"].min()),
            "first_daily_row_used": iso_time(daily["_time"].min()),
        }
        source_label = "GEUS THREDDS L3 daily"
    elif daily is None:
        combined = hourly
        transition = {
            "hourly_end": iso_time(hourly["_time"].max()),
            "last_complete_hourly_day": None,
            "daily_start": None,
            "first_daily_row_used": None,
        }
        source_label = "GEUS THREDDS L2 hourly"
    else:
        combined, transition = merge_hourly_and_daily(hourly, daily)
        source_label = "GEUS THREDDS L2 hourly + L3 daily"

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
        # A daily average can naturally be more than 24 hours old before the
        # next complete daily value is published. Forty-eight hours avoids a
        # false DELAYED warning while still detecting a genuine interruption.
        freshness_hours=48,
        transition=transition,
    )


# ============================================================
# MAIN
# ============================================================


def main():
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "stations": {},
        "failures": [],
    }

    for station_id, metadata in STATIONS.items():
        print()
        print("=" * 60)
        print(f"Processing {station_id}")
        print("=" * 60)

        try:
            if station_id == "MIT":
                station_result = process_mit_station(metadata)
            else:
                station_result = process_hourly_station(
                    station_id,
                    metadata,
                )

            result["stations"][station_id] = station_result
            print(f"{station_id}: SUCCESS")

        except Exception as exc:
            print(f"{station_id}: FAILED: {exc}")
            result["failures"].append({
                "station": station_id,
                "error": str(exc),
            })

    if not result["stations"]:
        raise RuntimeError("No stations could be downloaded from GEUS.")

    with open("weather.json", "w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print()
    print("weather.json successfully written")
    print("Stations:", ", ".join(result["stations"].keys()))

    if result["failures"]:
        print("Failures:", result["failures"])


if __name__ == "__main__":
    main()
