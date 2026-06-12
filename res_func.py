# -*- coding: utf-8 -*-
"""
Functions for resampling and temporal alignment of climate reanalysis datasets.
"""


import inputs as inpt
import tools as tls
import pandas as pd
import numpy as np


def get_closest_subset_with_tolerance(df, freq, tol_minutes):
    """
    Select the subset of df closest to a regular time grid, auto-detecting
    any fixed offset from midnight (e.g. 01, 04, 07 for CARRA1 radiation).
    """
    if df.empty:
        return pd.DataFrame(columns=df.columns)

    # Detect time offset from midnight using the first non-null timestamp
    first_time = df.index[0]
    offset_min = first_time.minute + \
        (first_time.hour % (int(pd.Timedelta(freq).total_seconds() / 3600) or 1)) * 60

    start_grid = first_time.normalize() + pd.Timedelta(minutes=offset_min)
    target_times = pd.date_range(
        start=start_grid, end=df.index.max(), freq=freq)

    indexer = df.index.get_indexer(target_times, method="nearest")

    valid = indexer != -1
    matched_times = df.index[indexer[valid]]
    diffs = np.abs((matched_times - target_times[valid]).total_seconds()) / 60

    within_tol = diffs <= tol_minutes
    final_mask = np.zeros(len(target_times), dtype=bool)
    final_mask[valid] = within_tol

    result = pd.DataFrame(index=target_times, columns=df.columns)

    # Preserve integer dtypes (e.g. Int64 for flag columns)
    dtype_dict = {col: ("Int64" if pd.api.types.is_integer_dtype(dt) else dt)
                  for col, dt in df.dtypes.items()}
    result = result.astype(dtype_dict)

    if final_mask.any():
        result.iloc[final_mask] = df.iloc[indexer[final_mask]]

    return result


def data_resampling():
    """Resample all active components for the current variable, handling offset time grids."""
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    plot_comps = ["c1", "c2", "e5"] + \
        [ref_x] if inpt.carra2 else var_data["plot_comps"] + [ref_x]
    plot_vars = tls.plot_vars_cleanup(plot_comps, var_data)

    for data_typ in plot_vars:
        data = inpt.extr[vr][data_typ]["data"]
        data, chk = tls.check_empty_df(data, inpt.var)

        if not chk:
            data = data[~data.index.duplicated(keep="first")]
            resampled_data = {"original": data}

            # Mask intervals with insufficient data coverage (QC)
            masked = tls.mask_low_count_intervals(
                data, data_typ, min_frac=inpt.min_frac)

            if inpt.tres != "original":
                resampled_data[inpt.tres] = (masked.resample(inpt.tres).median()
                                             if inpt.var == "cbh" else
                                             masked.resample(inpt.tres).mean())

            # VESPA IWV has irregular clearsky timestamps; resample to regular grids
            # so that reindex alignment in the scatter plot works correctly.
            if inpt.var == "iwv" and data_typ == "t":
                resampled_data.update({
                    "1h": data.resample("1h").mean(),
                    "3h": data.resample("3h").mean(),
                })
            else:
                # Snap to 1h and 3h grids with nearest-point tolerance
                resampled_data.update({
                    "1h": get_closest_subset_with_tolerance(data, "1h", tol_minutes=15),
                    "3h": get_closest_subset_with_tolerance(data, "3h", tol_minutes=30),
                })

            var_data[data_typ]["data_res"] = resampled_data
            print(f"[INFO] Resampling completed for {data_typ} ({vr})")
        else:
            # Always initialise the dict structure even for empty data to avoid AttributeError in plot functions
            empty_df = pd.DataFrame(columns=[inpt.var])
            var_data[data_typ]["data_res"] = {
                "original": empty_df,
                inpt.tres: empty_df,
                "1h": empty_df,
                "3h": empty_df
            }
            print(
                f"[WARN] Empty data for {data_typ}. Dictionary initialized with empty DataFrames.")

    if inpt.var == "cbh":
        cbh_clear_cloudy_flag()

    return


def cbh_clear_cloudy_flag():
    vr = "cbh"
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    if inpt.carra2:
        plot_comps = ["c1", "c2", "e5"] + [ref_x]
    else:
        plot_comps = var_data["plot_comps"] + [ref_x]

    for data_typ in plot_comps:
        for tres in var_data[data_typ]["data_res"].keys():
            var_data[data_typ]["data_res"][tres]["cbh_flag"] = np.where(
                var_data[data_typ]["data_res"][tres][vr] == 0, 0, 1)

    for tres in var_data["t"]["data_res"].keys():
        df = var_data["t"]["data_res"][tres]
        df["cbh_flag"] = np.where(df["tcc"] == 0, 0, 1)
        df = df[~((df["cbh_flag"] == 1) & (df[vr] < 0))]
        var_data["t"]["data_res"][tres] = df

    return


def cbh_select_cloudy():
    vr = "cbh"
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    if inpt.carra2:
        plot_comps = ["c1", "c2", "e5"] + [ref_x]
    else:
        plot_comps = var_data["plot_comps"] + [ref_x]

    for data_typ in plot_comps:
        for tres in var_data[data_typ]["data_res"].keys():
            df_r = var_data[data_typ]["data_res"][tres]
            df_t = var_data["t"]["data_res"][tres]

            df = df_r.join(df_t[["cbh_flag"]], rsuffix="_t", how="inner")

            df = df[
                (df["cbh_flag"] == 1) &
                (df["cbh_flag_t"] == 1) &
                (df[vr] >= inpt.cbh_low_thresh) &
                (df[vr] <= inpt.cbh_high_thresh)
            ]

            var_data[data_typ]["data_res"][tres] = df.drop(
                columns=["cbh_flag_t"]).copy()

    return
