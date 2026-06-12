# -*- coding: utf-8 -*-
"""
Setup configuration for data paths, datasets, variables, and seasonal settings.
"""

import string
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import tools as tls
from paths import shared_drive

version = "4.1"
tres_list = ["original", "24h"]
carra2 = False  # Set to True to use CARRA2 in the comparison for 2023

# ========== PLOTTING CONFIGURATION ==========
dpi = 300
SMALL_SIZE = 12
myFmt = mdates.DateFormatter("%d-%b")
letters = list(string.ascii_lowercase)

# ========== FILE SYSTEM PATHS ==========

basefol = {
    "c1": {
        "base": shared_drive / "Reanalysis" / "carra1",
        "parquets": shared_drive / "Reanalysis" / "carra1" / "parquets",
        "raw": shared_drive / "Reanalysis" / "carra1" / "raw",
    },
    "c2": {
        "base": shared_drive / "Reanalysis" / "carra2",
        "parquets": shared_drive / "Reanalysis" / "carra2" / "parquets",
        "raw": shared_drive / "Reanalysis" / "carra2" / "raw",
    },
    "e5": {
        "base": shared_drive / "Reanalysis" / "era5",
        "parquets": shared_drive / "Reanalysis" / "era5" / "parquets",
        "raw": shared_drive / "Reanalysis" / "era5" / "raw",
    },
    "t": {
        "base": shared_drive / "Dati_THAAO",
        "arcsix": shared_drive / "Dati_THAAO" / "thaao_arcsix",
    },
    "t2": {
        "base": shared_drive / "Dati_THAAO",
        "arcsix": shared_drive / "Dati_THAAO" / "thaao_arcsix",
    },
    "t1": {
        "base": shared_drive / "Dati_THAAO",
        "arcsix": shared_drive / "Dati_THAAO" / "thaao_arcsix",
    },
    "h": {
        "base": shared_drive / "dati_MarioGrafo@TH01",
        "arcsix": shared_drive,
    },
    "out": {
        "base": shared_drive / "Dati_elab_docs" / "thaao_reanalysis",
        "parquets": shared_drive / "Dati_elab_docs" / "thaao_reanalysis" / "parquets",
    },
}

# ========== DATASET CONFIGURATION ==========
DATASET = {
    "name": "THAAO",
}

location = DATASET["name"]

# ========== VARIABLE GROUPS ==========
met_vars = [
    "spec_hum",
    "temp",

    "rh",
    "windu",
    "windv",
    "iwv",
]
rad_comps_vars = [
    "sw_down",
    "lw_down",
    "lw_up",
    "lw_net",
    "sw_up",
    "sw_net",

]
rad_flux_vars = ["alb"]
cloud_vars = ["cbh"]
technical_vars = [
    "winds",
    "windd",
    "dewpt",
    "rh",
    "temp",
    "surf_pres",
    "sw_net",
    "lw_net",
    "orog",
    "tcc",
]

# Variables requiring custom handling during resampling
cumulative_vars = {
    "alb",
    "lw_net",
    "sw_net",
    "sw_up",
    "sw_down",
    "lw_up",
    "lw_down",
    "sw_lw_net",
}

# Primary list of variables to analyze
list_var = cloud_vars + rad_flux_vars + rad_comps_vars + met_vars

tres = ""
var = ""

if carra2:
    years = [2023]
    tres_list = ["original"]
    version = f"{version}_carra2"
else:
    years = np.arange(2016, 2025)
    version = f"{version}_carra1"

# ========== RESAMPLING THRESHOLDS ==========
min_frac = 0.75
sza_thresh = 90
rad_thresh = 5.0
cbh_high_thresh = 10000
cbh_low_thresh = 225.0
pres_low_thresh = 900.0
pres_high_thresh = 1050.0
ground_elev: dict[str, float | None] = {
    "t": None,
    "t1": None,
    "t2": None,
    "c1": None,
    "c2": None,
    "e5": None,
}
thaao_hatpro_iwv_std_thresh = 0.1
thaao_hatpro_iwv_N_thresh = 384  # (max in 15 minutes is 512)

# ========== DATE RANGES TO EXCLUDE FOR SURF PRESS ==========
surf_press_exclusions = [
    (pd.Timestamp("2018-09-07"), pd.Timestamp("2018-09-08")),
    (pd.Timestamp("2021-10-11"), pd.Timestamp("2021-10-19")),
    (pd.Timestamp("2024-04-26"), pd.Timestamp("2024-05-04")),
]

# ========== DATE RANGES AVAILABILITY ==========
dr = {
    "aws_ecapac": pd.date_range(start="2023-05-01", end="2024-12-31"),
    "aws_vespa": pd.date_range(start="2017-10-01", end="2024-12-31"),
    "ceilometer": pd.date_range(start="2019-12-01", end="2024-12-31"),
    "rad": pd.date_range(start="2016-08-01", end="2024-12-31"),
    "hatpro": pd.date_range(start="2016-09-01", end="2024-10-30"),
    "vespa": pd.date_range(start="2016-08-01", end="2024-12-30"),
    "orograhpy": pd.date_range(start="2016-01-01", end="2024-12-31"),
}

dateranges = {
    "temp": dr["aws_vespa"],
    "surf_pres": dr["aws_vespa"],
    "rh": dr["aws_vespa"],
    "dewpt": dr["aws_vespa"],
    "orog": dr["orograhpy"],
    "spec_hum": dr["aws_vespa"],
    "windu": dr["aws_ecapac"],
    "windv": dr["aws_ecapac"],
    "windd": dr["aws_ecapac"],
    "winds": dr["aws_ecapac"],
    "cbh": dr["ceilometer"],
    "tcc": dr["ceilometer"],
    "alb": dr["rad"],
    "lw_down": dr["rad"],
    "lw_up": dr["rad"],
    "lw_net": dr["rad"],
    "sw_down": dr["rad"],
    "sw_up": dr["rad"],
    "sw_net": dr["rad"],
    "lwp": dr["hatpro"],
    "iwv": dr["vespa"],
}

# ========== SEASONAL DEFINITIONS ==========
all_seasons = {"all": {"months": list(range(1, 13))}}

seasons = {
    "DJF": {"months": [12, 1, 2], "col": "blue"},
    "MAM": {"months": [3, 4, 5], "col": "green"},
    "JJA": {"months": [6, 7, 8], "col": "orange"},
    "SON": {"months": [9, 10, 11], "col": "brown"},
}

for s in seasons:
    seasons[s]["cmap_hexbin"] = tls.make_cmap(seasons[s]["col"])


meteorological_seasons = ["DJF", "MAM", "JJA", "SON"]

# Dictionary comprehension to filter the seasons dictionary
seasons_subset = {k: v for k,
                  v in seasons.items() if k in meteorological_seasons}

ground_sites = {
    "THAAO": {"lon": -68.7477, "lat": 76.5149, "elev": 225.0, "color": "red"}
}

# ========== VARIABLE METADATA ==========
var_dict = {
    "c1": {
        "nanval": np.nan,
        "col": "red",
        "col_ori": "indianred",
        "col_distr": "salmon",
        "label": "CARRA1",
        "cmap": "jet",
        "cmap_conf": "Reds",
        "cmap_pos": (0.2, 0.85, 0.6, 0.1),
        "label_uom": "",
    },
    "c2": {
        "nanval": np.nan,
        "col": "green",
        "col_ori": "seagreen",
        "col_distr": "mediumseagreen",
        "label": "CARRA2",
        "cmap": "plasma",
        "cmap_conf": "Greens",
        "cmap_pos": (0.2, 0.85, 0.6, 0.1),
        "label_uom": "",
    },
    "e5": {
        "nanval": -32767.0,
        "col": "blue",
        "col_ori": "dodgerblue",
        "col_distr": "skyblue",
        "label": "ERA5",
        "cmap": "viridis",
        "cmap_conf": "Blues",
        "cmap_pos": (0.2, 0.65, 0.6, 0.1),
        "label_uom": "",
    },
    "t": {
        "nanval": -9999.9,
        "col": "black",
        "col_ori": "dimgray",
        "col_distr": "slategray",
        "label": location,
        "cmap": "Greys",
        "cmap_pos": (0.2, 0.05, 0.6, 0.1),
        "label_uom": "",
    },
    "t1": {
        "nanval": np.nan,
        "col": "orange",
        "col_ori": "peachpuff",
        "col_distr": "peachpuff",
        "label": "HATPRO",
        "cmap": "plasma",
        "cmap_pos": (0.2, 0.45, 0.6, 0.1),
        "label_uom": "",
    },
    "t2": {
        "nanval": np.nan,
        "col": "purple",
        "col_ori": "darkorchid",
        "col_distr": "orchid",
        "label": "THAAO-NW",
        "cmap": "cividis",
        "cmap_pos": (0.2, 0.25, 0.6, 0.1),
        "label_uom": "",
    },
    "h": {
        "nanval": np.nan,
        "col": "black",
        "col_ori": "dimgray",
        "col_distr": "slategray",
        "label": location,
        "cmap": "Greys",
        "cmap_pos": (0.2, 0.05, 0.6, 0.1),
        "label_uom": "",
    },
}

# ========== LOAD VARIABLE CONFIGURATION FILES ==========
config_dir = Path("config")
extr = {}

for var_name in met_vars + rad_flux_vars + rad_comps_vars + cloud_vars + technical_vars:
    cfg_path = config_dir / f"{var_name}.yaml"
    cfg = tls.load_and_process_yaml(cfg_path)
    if cfg is not None:
        extr[var_name] = cfg
