# -*- coding: utf-8 -*-
"""Shared utilities: YAML loading, derived variables, parquet I/O, path helpers."""


import warnings
import os
import time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import inputs as inpt
import re
import metpy.calc as mpcalc
from metpy.units import units
import yaml
from matplotlib.colors import LinearSegmentedColormap


def replace_none_with_nan(obj):
    """
    Recursively replace None values with np.nan in nested dicts/lists.

    :param obj: The object to process (dict, list, or scalar).
    :return: The object with None replaced by np.nan.
    """
    if isinstance(obj, dict):
        return {k: replace_none_with_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_none_with_nan(v) for v in obj]
    return np.nan if obj is None else obj


def load_and_process_yaml(path: Path):
    if not path.exists():
        print(f"⚠️ Config file not found: {path.stem}")
        return None

    with open(path, "r") as f:
        cfg = yaml.safe_load(f)

    cfg = replace_none_with_nan(cfg)
    cfg["ref_x"] = cfg["ref_x_thaao"]

    all_sources = ["c1", "c2", "e5", "t", "t1", "t2"]

    for key in all_sources:
        if key in cfg:
            # Guard: if the source value is a plain string, wrap it in a dict
            if isinstance(cfg[key], str):
                existing_val = cfg[key]
                cfg[key] = {"fn": existing_val}

            if "fn" in cfg[key]:
                cfg[key]["fn"] = (
                    cfg[key]["fn"]
                    .replace("thaao_c1", "carra1")
                    .replace("thaao_c2", "carra2")
                    .replace("thaao_e5", "era5_NG")
                )

            cfg[key]["data_res"] = {}
            if "data" not in cfg[key]:
                cfg[key]["data"] = pd.DataFrame()

    return cfg


def get_common_paths(vr, y, prefix):
    """
    Generate common input and output paths for parquet files.

    :param vr: Variable name.
    :param y: Year.
    :param prefix: Prefix for the filename.
    :return: Tuple of (output_path, input_base_path).
    """
    base_out = Path(
        *inpt.basefol["out"]["parquets"].parts[:-1],
        inpt.location,  # type: ignore
        inpt.basefol["out"]["parquets"].parts[-1],
    )

    ref_x_name = inpt.extr[inpt.var]["ref_x_thaao"]
    base_input = Path(inpt.basefol[ref_x_name]["arcsix"])

    filename = f"{inpt.location}_{prefix}_{vr}_{y}.parquet"
    return base_out / filename, base_input


def check_empty_df(data, vr):
    """
    Check if data is empty and return a standardized empty DataFrame if so.

    :param data: Data to check (DataFrame, Series, or None).
    :param vr: Variable name for column creation.
    :return: Tuple of (data, is_empty).
    """
    try:
        if data is None:
            print("Empty DataFrame or Series")
            return pd.DataFrame(columns=[vr]), True

        # Check if it"s an empty string (in case)
        if isinstance(data, str) and data.strip() == "":
            print("Empty DataFrame or Series")
            return pd.DataFrame(columns=[vr]), True

        # Check if it"s a DataFrame and empty
        if isinstance(data, pd.DataFrame) and data.empty:
            print("Empty DataFrame")
            return pd.DataFrame(columns=[vr]), True

        # Check if it"s a Series and empty
        if isinstance(data, pd.Series) and data.empty:
            print("Empty Series")
            return pd.DataFrame(columns=[vr]), True

        # If it"s none of the above, return as is
        return data, False

    except TypeError as e:
        if "string indices must be integers" in str(e):
            print(
                "Caught TypeError - likely due to incorrect type (e.g. string used as dict/DataFrame)"
            )
            return pd.DataFrame(columns=[vr]), False
        else:
            raise  # re-raise unexpected TypeErrors


def plot_vars_cleanup(p_vars, v_data):
    """Return the subset of p_vars whose 'data' entry is a non-empty DataFrame with valid values."""
    cleaned_p_vars = []
    vr = inpt.var

    for comp in p_vars:
        raw_df = v_data.get(comp, {}).get("data")

        if isinstance(raw_df, pd.DataFrame) and not raw_df.empty:
            if vr in raw_df.columns and raw_df[vr].dropna().shape[0] > 0:
                cleaned_p_vars.append(comp)
            else:
                print(
                    f"[DEBUG] {comp} discarded: column '{vr}' is absent or contains only NaN.")
        else:
            actual_type = type(raw_df)
            print(
                f"[DEBUG] {comp} discarded: 'data' is empty or of incorrect type ({actual_type})")

    return cleaned_p_vars


def calc_spec_hum(data_typ):
    """
    Calculate specific humidity.

    :return: None
    """
    dewpoint = inpt.extr["dewpt"][data_typ]["data"]["dewpt"]
    pressure = inpt.extr["surf_pres"][data_typ]["data"]["surf_pres"]

    pres_unit = units.hPa  # all sources stored in hPa after read_surf_pres()

    spechum = mpcalc.specific_humidity_from_dewpoint(
        pressure.values * pres_unit, dewpoint.values * units.K, phase="auto"
    ).to("g/kg")

    inpt.extr["spec_hum"][data_typ]["data"] = pd.DataFrame(
        {"spec_hum": spechum.magnitude}, index=dewpoint.index
    )

    return


def calc_dewpt(data_typ):
    """
    Calculate dew point temperature.

    :return: None
    """

    temperature = inpt.extr["temp"][data_typ]["data"]["temp"]
    relh = inpt.extr["rh"][data_typ]["data"]["rh"]

    dewpt = mpcalc.dewpoint_from_relative_humidity(
        temperature.values * units.degC, relh.values * units.percent
    ).to("K")

    inpt.extr["dewpt"][data_typ]["data"] = pd.DataFrame(
        {"dewpt": dewpt.magnitude}, index=relh.index
    )

    return


def calc_rh(data_typ):
    """
    Calculate relative humidity from dew point temperature.

    This function processes input data by removing specific columns and adjusting
    the column structure for calculated data. It appears to use dew point
    temperature and environmental temperature to determine relative humidity, but
    the main functionality has been commented out and requires implementation.

    :return: None
    """
    dewpoint = inpt.extr["dewpt"][data_typ]["data"]["dewpt"]
    temperature = inpt.extr["temp"][data_typ]["data"]["temp"]

    relh = mpcalc.relative_humidity_from_dewpoint(
        temperature.values * units.degC, dewpoint.values * units.K
    ).to("percent")

    inpt.extr["rh"][data_typ]["data"] = pd.DataFrame(
        {"rh": relh.magnitude}, index=dewpoint.index
    )

    return


def get_tres(data_typ, tres=None):
    """
    Return a valid frequency string and a tolerance string for resampling.

    Parameters:
    -----------
    data_typ : str
        Data component type ("c1", "c2", "e5", "t", etc.)
    tres : str, optional
        Desired time resolution (default: inpt.tres)

    Returns:
    --------
    freq_str : str
        Resampling frequency (pandas offset alias)
    tolerance : str
        Maximum tolerance for nearest-neighbor matching (for pd.Timedelta)
    """
    if tres is None:
        tres = inpt.tres

    if tres != "original":
        tres_up = tres.upper()

        freq_str = tres
        tolerance = None
        try:
            td = pd.Timedelta(freq_str)
            tolerance = pd.tseries.frequencies.to_offset(
                td / 6).freqstr  # type: ignore
        except ValueError:
            warnings.warn(
                f"[WARN] Unknown frequency '{tres}', falling back to 1h/10min (freq/tolerance)."
            )
            freq_str = "1h"
            tolerance = "10min"

        # ✅ Final safety: make sure tolerance is valid
        try:
            pd.Timedelta(tolerance)  # type: ignore
        except Exception:
            warnings.warn(
                # type: ignore
                # type: ignore
                f"[WARN] Invalid tolerance '{tolerance}', replaced with 1h."
            )
            tolerance = "1h"

        return freq_str, tolerance  # type: ignore

    # --- "original" case ---
    freq_str = (
        "1h"
        if inpt.var in inpt.cumulative_vars
        else ("3h" if data_typ in ("c1", "c2") else "1h")
    )
    td = pd.Timedelta(freq_str)
    tolerance = pd.tseries.frequencies.to_offset(
        td / 6).freqstr  # type: ignore

    return freq_str, tolerance


def wait_for_complete_download(file_path, timeout=600, interval=5):
    """Wait until the file is fully downloaded by monitoring file size."""
    print(f"Waiting for file to be ready: {file_path}")
    start_time = time.time()
    prev_size = -1

    while True:
        try:
            current_size = os.path.getsize(file_path)
        except FileNotFoundError:
            current_size = -1

        # Check if file size has stabilized
        if current_size == prev_size and current_size > 0:
            print("File download appears complete.")
            break

        if time.time() - start_time > timeout:
            raise TimeoutError(
                f"File did not complete downloading in {timeout} seconds: {file_path}.\n Increase timeout or download it manually."
            )

        prev_size = current_size
        time.sleep(interval)


def mask_low_count_intervals(df, data_typ, min_frac):
    """
    Mask intervals with low data count by setting values to NaN.

    :param df: DataFrame to process.
    :param data_typ: Data type.
    :param min_frac: Minimum fraction required.
    :return: Masked DataFrame.
    """
    originalres = df.index[1] - df.index[0]
    if isinstance(originalres, str) and not re.match(r"^\d+", originalres):
        originalres = "1" + originalres
    if isinstance(originalres, str):
        originalres = pd.to_timedelta(originalres)

    freq_str, _ = get_tres(data_typ)
    group_labels = df.index.floor(freq_str)
    counts = group_labels.value_counts()

    def fallback_thresh():
        return int(pd.Timedelta(freq_str) / originalres * min_frac)

    # Custom thresholds for "iwv" var
    thresholds = {
        "1h": {"e5": 1, "t": 1, "t2": 1},
        "3h": {"c1": 1, "c2": 1, "e5": 2, "t": 2, "t2": 2},
        "24h": {"t": 10},
    }

    if inpt.var == "iwv":
        tres_dict = thresholds.get(freq_str, {})
        threshold = tres_dict.get(data_typ, fallback_thresh())
    else:
        threshold = fallback_thresh()

    valid = counts[counts >= threshold].index
    df_masked = df.copy()
    df_masked[~group_labels.isin(valid)] = np.nan
    return df_masked


def process_rean(vr, data_typ, y):
    """
    Process reanalysis data for a given variable, data type, and year.

    :param vr: Variable name.
    :param data_typ: Data type (e.g., "c1", "e5").
    :param y: Year.
    """
    raw_dir = inpt.basefol[data_typ]["raw"]
    filename = f"{inpt.extr[vr][data_typ]["fn"]}{y}.nc"
    ds_path = os.path.join(raw_dir, filename)

    if path_exists_with_retry(ds_path):
        wait_for_complete_download(ds_path)
        ds = xr.open_dataset(ds_path, decode_timedelta=True, engine="netcdf4")
        print(f"OK: {ds_path}")

    else:
        print(f"NOT FOUND: {ds_path}")
        return

    if data_typ in ["c1", "c2"]:
        ds["longitude"] = ds["longitude"] % 360

    filenam_grid = f"{data_typ}_grid_index_for_{inpt.location}_loc.txt"
    grid_path = os.path.join("txt_locations", filenam_grid)

    if not path_exists_with_retry(grid_path):
        print(
            f"File with reference grid point for {data_typ} NOT found: {filenam_grid}.\n"
            f"You should cleanup folder txt_locations and then run sondes_buoys_flights.py again \n"
            f"Now exiting"
        )
        sys.exit()

    coords = pd.read_csv(grid_path)

    data_list = []
    y_idx = coords["y_idx"].to_numpy()
    x_idx = coords["x_idx"].to_numpy()
    time_dim = "valid_time" if "valid_time" in ds.dims else "time"
    if data_typ in ["c1", "c2"]:
        lat_vals = np.array([ds["latitude"].values[y, x]
                            for y, x in zip(y_idx, x_idx)])
        lon_vals = np.array(
            [ds["longitude"].values[y, x] for y, x in zip(y_idx, x_idx)]
        )
        lat_dim, lon_dim = "y", "x"
    elif data_typ == "e5":
        lat_vals = ds["latitude"].isel(latitude=y_idx).values
        lon_vals = ds["longitude"].isel(longitude=x_idx).values
        lat_dim, lon_dim = "latitude", "longitude"
    else:
        raise ValueError(f"Unknown dataset_type: {data_typ}")

    print(f"Selected grid point at indices (y={y_idx[0]}, x={x_idx[0]}):")
    print(f"(First out of {len(lat_vals)}) Latitude = {lat_vals[0]:.4f}")
    print(
        f"(First out of {len(lon_vals)}) Longitude = {lon_vals[0]:.4f}", end="")
    if data_typ in ["c1", "c2"]:
        print(f" (also {lon_vals[0]-360:.4f})")
    else:
        print()

    var_name = inpt.extr[vr][data_typ]["var_name"]

    for i in range(len(y_idx)):
        da = ds[var_name].isel({lat_dim: y_idx[i], lon_dim: x_idx[i]})

        da_small = da.drop_vars(
            ["step", "surface", "expver", "number", "latitude", "longitude"],
            errors="ignore"
        )

        df = da_small.to_dataframe()

        # Reset index: xarray may have created a MultiIndex or kept valid_time as a column
        df = df.reset_index()

        if time_dim in df.columns:
            df.set_index(time_dim, inplace=True)
            df.rename(columns={var_name: vr}, inplace=True)
            cols_to_keep = [vr]
            df = df[cols_to_keep]

            data_list.append(df)

    full_df = pd.concat(data_list)
    if full_df.empty:
        print(f"Warning: Empty DataFrame for {filename}, skipping write.")
        return
    out_path = os.path.join(
        inpt.basefol[data_typ]["parquets"],
        f"{inpt.extr[vr][data_typ]["fn"]}{inpt.location}_{y}.parquet",
    )
    full_df.to_parquet(out_path)
    print(f"Saved processed data to {out_path}")


def filter_based_upon_thaao_avail(var_dict, data_typ, vr):
    """
    Filter data based on THAAO availability date range.

    :param var_dict: Variable dictionary.
    :param data_typ: Data type.
    :param vr: Variable name.
    """
    # Get the start and end of the range
    start_date = inpt.dateranges[vr][0]  # first day in the range
    end_date = inpt.dateranges[vr][-1]  # last day in the range

    # Slice the series to keep all timestamps within the range
    _, nonempty = check_empty_df(var_dict[vr][data_typ]["data"], vr)
    if not nonempty:
        df = var_dict[vr][data_typ]["data"]
        var_dict[vr][data_typ]["data"] = df[
            (df.index >= start_date) & (df.index <= end_date)
        ]
    return


def create_output_dirs():
    """
    Create necessary output directories if they don't exist.
    Includes retry logic and error handling for cloud storage timeouts.
    """
    base_out = os.path.join(
        str(inpt.basefol["out"]["base"]), str(
            inpt.location), f"v{inpt.version}"
    )

    max_retries = 3
    retry_delay = 2  # seconds
    
    # stats folder
    dir_path = os.path.join(base_out, "stats")
    _make_dir_with_retry(dir_path, max_retries, retry_delay)

    # folders for each tres
    for tres in inpt.tres_list:
        dir_path = os.path.join(base_out, tres)
        _make_dir_with_retry(dir_path, max_retries, retry_delay)


def _make_dir_with_retry(dir_path, max_retries=3, retry_delay=2):
    """
    Create a directory with retry logic for cloud storage timeouts.
    
    :param dir_path: Path to directory to create
    :param max_retries: Number of retry attempts
    :param retry_delay: Seconds to wait between retries
    """
    for attempt in range(max_retries):
        try:
            os.makedirs(dir_path, exist_ok=True)
            return
        except TimeoutError as e:
            if attempt < max_retries - 1:
                print(f"⚠️ Timeout creating {dir_path} (attempt {attempt + 1}/{max_retries})")
                print(f"   Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
            else:
                print(f"❌ Failed to create {dir_path} after {max_retries} attempts")
                raise
        except OSError as e:
            print(f"❌ Error creating {dir_path}: {e}")
            raise


def path_exists_with_retry(path, max_retries=3, retry_delay=1):
    """
    Check if a path exists with retry logic for cloud storage timeouts.
    
    :param path: Path to check
    :param max_retries: Number of retry attempts
    :param retry_delay: Seconds to wait between retries
    :return: True if path exists, False otherwise
    """
    for attempt in range(max_retries):
        try:
            return os.path.exists(path)
        except TimeoutError:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
            else:
                print(f"⚠️ Timeout checking path after {max_retries} attempts: {path}")
                return False
        except OSError:
            return False


def make_cmap(color):
    return LinearSegmentedColormap.from_list(
        f"{color}_cmap", ["white", color]  # light → solid color
    )
