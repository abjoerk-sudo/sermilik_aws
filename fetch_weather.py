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
