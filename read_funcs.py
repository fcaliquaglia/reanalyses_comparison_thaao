# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd

import read_func_rean as rd_frea
import read_func_thaao as rd_ft
from metpy.calc import wind_components
from metpy.units import units
from metpy.constants import g
from scipy.constants import zero_Celsius

import inputs as inpt
import tools as tls


def get_active_sources():
    """Returns list of active reanalysis sources."""
    srcs = ["c1", "e5"]
    if getattr(inpt, 'carra2', False):
        srcs.append("c2")
    return srcs


def process_thaao_radiation(vr, label="right"):
    """Standardizes the THAAO radiation processing pipeline."""
    var_data = inpt.extr[vr]
    rd_ft.read_rad(vr)
    df, _ = tls.check_empty_df(var_data["t"]["data"], vr)

    # Energy to Power conversion
    res_sec = pd.Timedelta(var_data["t"]["time_res"]).total_seconds()
    df *= res_sec

    # Resample and scale to W/m2
    df = df.resample("1h", label=label).sum()[[vr]]
    df /= pd.Timedelta("1h").total_seconds()

    df.loc[df[vr] <= inpt.rad_thresh, vr] = np.nan
    var_data["t"]["data"] = df
    return df


def ensure_loaded(vr, src_type="c1"):
    """Ensures a dependency variable is loaded before calculation."""
    data = inpt.extr.get(vr, {}).get(src_type, {}).get("data")

    if not isinstance(data, pd.DataFrame) or data.empty:
        dependency_map = {
            "sw_down": read_sw_down,
            "sw_up": read_sw_up,
            "sw_net": read_sw_net,
            "lw_down": read_lw_down,
            "lw_up": read_lw_up,
            "lw_net": read_lw_net,
            "orog": read_orog,
            "rh": read_rh,
            "spec_hum": read_spec_hum,
            "surf_pres": read_surf_pres,
            "temp": read_temp,
            "dewpt": read_dewpt,
        }

        if vr in dependency_map:
            print(f"--- Loading dependency: {vr} ---")
            dependency_map[vr]()
        else:
            raise ValueError(
                f"Dependency '{vr}' is required but no reader is defined.")


def read_sw_down():
    """Reads raw SW Downward and converts J/m2 -> W/m2."""
    vr = "sw_down"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)

        # Unit conversion (J/m2 -> W/m2)
        df[vr] /= pd.Timedelta("1h").total_seconds()
        df.loc[df[vr] <= inpt.rad_thresh, vr] = np.nan
        inpt.extr[vr][src]["data"] = df

    process_thaao_radiation(vr)
    return


def read_sw_net():
    """Reads raw SW Net for models; calculates Down - Up for THAAO."""
    vr = "sw_net"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)

        # Unit conversion (J/m2 -> W/m2)
        df[vr] /= pd.Timedelta("1h").total_seconds()
        df.loc[df[vr] <= inpt.rad_thresh, vr] = np.nan
        inpt.extr[vr][src]["data"] = df

    ensure_loaded("sw_down", "t")
    ensure_loaded("sw_up", "t")
    down_t = inpt.extr["sw_down"]["t"]["data"]["sw_down"]
    up_t = inpt.extr["sw_up"]["t"]["data"]["sw_up"]

    df_t = pd.DataFrame({vr: down_t - up_t})
    df_t.loc[df_t[vr].abs() <= inpt.rad_thresh, vr] = np.nan
    inpt.extr[vr]["t"]["data"] = df_t
    return


def read_sw_up():
    """Calculates SW Up: Up = Down - Net."""
    vr = "sw_up"
    ensure_loaded("sw_down")
    ensure_loaded("sw_net")

    for src in get_active_sources():
        down = inpt.extr["sw_down"][src]["data"]["sw_down"]
        net = inpt.extr["sw_net"][src]["data"]["sw_net"]

        df = pd.DataFrame({vr: down - net})

        df.loc[df[vr] <= inpt.rad_thresh, vr] = np.nan
        inpt.extr[vr][src]["data"] = df

    process_thaao_radiation(vr)
    return


def read_alb():
    """Optimized Albedo: Calculates SW components and ratios in a loop."""
    ensure_loaded("sw_down")
    ensure_loaded("sw_up")

    vr = "alb"
    for src in get_active_sources() + ["t"]:
        down = inpt.extr["sw_down"][src]["data"]["sw_down"]
        up = inpt.extr["sw_up"][src]["data"]["sw_up"]

        ratio = up / down
        # Apply physical limits [0.01, 0.99]
        alb = ratio.where((ratio >= 0.01) & (ratio <= 0.99))

        inpt.extr[vr][src]["data"] = pd.DataFrame({vr: alb})
        tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
    return


def read_lw_down():
    """Reads LW Downward: Handles reanalysis loop and THAAO helper."""
    vr = "lw_down"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        df[vr] /= pd.Timedelta("1h").total_seconds()
        inpt.extr[vr][src]["data"] = df

    process_thaao_radiation(vr)
    return


def read_lw_up():
    """Calculates LW Upward: Up = Down - Net."""
    ensure_loaded("lw_down")
    ensure_loaded("lw_net")

    vr = "lw_up"
    # Reanalysis
    for src in get_active_sources():
        down = inpt.extr["lw_down"][src]["data"]["lw_down"]
        net = inpt.extr["lw_net"][src]["data"]["lw_net"]
        inpt.extr[vr][src]["data"] = pd.DataFrame({vr: down - net})

    process_thaao_radiation(vr)
    return


def read_lw_net():
    """Reads LW Net: Reanalysis files + THAAO calculation."""
    vr = "lw_net"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        df[vr] /= pd.Timedelta("1h").total_seconds()
        inpt.extr[vr][src]["data"] = df

    ensure_loaded("lw_down", "t")
    ensure_loaded("lw_up", "t")
    inpt.extr[vr]["t"]["data"] = pd.DataFrame({
        vr: inpt.extr["lw_down"]["t"]["data"]["lw_down"] -
        inpt.extr["lw_up"]["t"]["data"]["lw_up"]
    })
    return


def read_temp():
    """Optimized Temperature conversion."""
    vr = "temp"
    sources = get_active_sources() + ["t"]

    for src in sources:
        if src == "t":
            rd_ft.read_weather(vr)
        else:
            rd_frea.read_rean(vr, src)

        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        df[vr] -= zero_Celsius
        inpt.extr[vr][src]["data"] = df
    return


def read_surf_pres():
    """Optimized Surface Pressure with exclusion handling."""
    vr = "surf_pres"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df = inpt.extr[vr][src]["data"]
        df[vr] /= 100.0
        df.loc[(df[vr] <= inpt.pres_low_thresh) | (
            df[vr] >= inpt.pres_high_thresh), vr] = np.nan
        inpt.extr[vr][src]["data"] = df

    # THAAO
    rd_ft.read_weather(vr)
    df_t = inpt.extr[vr]["t"]["data"]
    df_t.loc[(df_t[vr] <= inpt.pres_low_thresh) | (
        df_t[vr] >= inpt.pres_high_thresh), vr] = np.nan
    for start, end in inpt.surf_press_exclusions:
        df_t.loc[start:end, vr] = np.nan

    rd_ft.read_aws_ecapac(vr)
    df_t2 = inpt.extr[vr]["t2"]["data"]
    df_t2.loc[(df_t[vr] <= inpt.pres_low_thresh) | (
        df_t2[vr] >= inpt.pres_high_thresh), vr] = np.nan
    for start, end in inpt.surf_press_exclusions:
        df_t2.loc[start:end, vr] = np.nan
    return


def read_cbh():
    """Optimized CBH: Handles orography and cloud base for all sources."""
    # 1. OROGRAPHY (Used to convert AGL to MSL)
    ensure_loaded("orog")
    for src in get_active_sources():
        inpt.ground_elev[src] = float(np.nanmean(
            inpt.extr["orog"][src]["data"]["orog"]))
    inpt.ground_elev["t"] = inpt.ground_sites["THAAO"]["elev"]

    vr = "cbh"
    # 2. Reanalysis Loop
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        df[vr] += inpt.ground_elev[src]
        inpt.extr[vr][src]["data"] = df.fillna(0)

    # 3. THAAO Ceilometer
    rd_ft.read_ceilometer(vr)
    df_t, _ = tls.check_empty_df(inpt.extr[vr]["t"]["data"], vr)
    df_t[vr] += inpt.ground_elev["t"]
    # Masking logic based on Total Cloud Cover (tcc)
    df_t[vr] = df_t[vr].mask(df_t["tcc"] == 9, np.nan).mask(
        df_t["tcc"] == 0, 0.0)
    inpt.extr[vr]["t"]["data"] = df_t
    return


def read_iwv():
    """Optimized IWV: Reads reanalysis and specific THAAO instruments."""
    vr = "iwv"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        if src == "c1":  # Specific cleaning for CARRA1
            df.loc[df[vr] == 0.0, vr] = np.nan
        inpt.extr[vr][src]["data"] = df

    # THAAO Instruments
    rd_ft.read_iwv_vespa(vr)  # Saves to "t"
    rd_ft.read_hatpro(vr)    # Saves to "t1"

    # HATPRO specific QC
    if not inpt.extr[vr]["t1"]["data"].empty:
        t1 = inpt.extr[vr]["t1"]["data"]
        mask = (t1.get("STD_IWV", 0) > inpt.thaao_hatpro_iwv_std_thresh) | \
               (t1.get("N", 999) <= inpt.thaao_hatpro_iwv_N_thresh)
        t1.loc[mask, vr] = np.nan
    return


def read_orog():

    vr = "orog"
    for src in get_active_sources():
        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src]["data"], vr)
        if src == "e5":
            df[vr] /= g  # Geopotential to Geopotential Height (m)
        inpt.extr[vr][src]["data"] = df
    return


def read_dewpt():
    """Reads Dew Point temperature ONLY for ERA5."""
    vr = "dewpt"
    if vr not in inpt.extr:
        inpt.extr[vr] = inpt.var_dict.get(vr, {})

    src = "e5"
    rd_frea.read_rean(vr, src)

    df, _ = tls.check_empty_df(inpt.extr[vr][src].get("data"), vr)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    inpt.extr[vr][src]["data"] = df
    return


def read_rh():
    """Reads RH for CARRA/THAAO; Calculates RH for ERA5."""
    vr = "rh"
    if vr not in inpt.extr:
        inpt.extr[vr] = inpt.var_dict.get(vr, {})

    for src in ["c1", "c2"]:
        if src == "c2" and not getattr(inpt, 'carra2', False):
            continue

        rd_frea.read_rean(vr, src)
        df, _ = tls.check_empty_df(inpt.extr[vr][src].get("data"), vr)
        inpt.extr[vr][src]["data"] = df[~df.index.duplicated(
            keep="first")].sort_index()

    rd_ft.read_weather(vr)
    df_t, _ = tls.check_empty_df(inpt.extr[vr]["t"].get("data"), vr)
    inpt.extr[vr]["t"]["data"] = df_t[~df_t.index.duplicated(
        keep="first")].sort_index()

    # --- 3. ERA5 (e5) - derived from temp + dewpt ---
    # Force-load dependencies needed to derive ERA5 RH
    ensure_loaded("temp", "e5")
    ensure_loaded("dewpt", "e5")

    tls.calc_rh("e5")

    df_e5 = inpt.extr[vr]["e5"].get("data")
    inpt.extr[vr]["e5"]["data"] = df_e5[~df_e5.index.duplicated(
        keep="first")].sort_index()

    return


def read_spec_hum():
    """
    Optimized Specific Humidity: Triggers calculations based on available data.
    ERA5: Uses dewpt + surf_pres
    CARRA/THAAO: Uses rh + temp -> calc_dewpt -> calc_spec_hum
    """
    vr = "spec_hum"

    # 1. REANALYSIS (c1, c2, e5)
    for src in get_active_sources():
        # All sources need surface pressure and temperature as dependencies
        ensure_loaded("surf_pres", src)
        ensure_loaded("temp", src)

        if src == "e5":
            # ERA5: load dewpt directly, no need to go via RH
            ensure_loaded("dewpt", src)
        else:
            # CARRA: load RH then derive dew point
            ensure_loaded("rh", src)
            tls.calc_dewpt(src)

        # Common final step: requires dewpt (loaded or computed) and surf_pres
        tls.calc_spec_hum(src)

    # 2. THAAO (t)
    sub = "t"
    ensure_loaded("rh", sub)
    ensure_loaded("surf_pres", sub)
    ensure_loaded("temp", sub)

    tls.calc_dewpt(sub)
    tls.calc_spec_hum(sub)
    return


def read_wind():
    """Optimized Wind: Handles U/V components for all sources."""
    # Reanalysis
    for src in get_active_sources():
        if src == "e5":
            rd_frea.read_rean("windu", src)
            rd_frea.read_rean("windv", src)
        else:  # CARRA uses Speed/Dir
            rd_frea.read_rean("winds", src)
            rd_frea.read_rean("windd", src)
            u, v = wind_components(
                inpt.extr["winds"][src]["data"]["winds"].values * units("m/s"),
                inpt.extr["windd"][src]["data"]["windd"].values * units("degrees")
            )
            inpt.extr["windu"][src]["data"] = pd.DataFrame(
                index=inpt.extr["winds"][src]["data"].index,
                data=u.magnitude, columns=["windu"])
            inpt.extr["windv"][src]["data"] = pd.DataFrame(
                index=inpt.extr["winds"][src]["data"].index,
                data=v.magnitude, columns=["windv"])
    # THAAO AWS — read speed/direction then derive u/v
    rd_ft.read_aws_ecapac("winds")
    rd_ft.read_aws_ecapac("windd")
    winds_t2 = inpt.extr["winds"]["t2"]["data"]
    windd_t2 = inpt.extr["windd"]["t2"]["data"]
    if not winds_t2.empty and not windd_t2.empty:
        u, v = wind_components(
            winds_t2["winds"].values * units("m/s"),
            windd_t2["windd"].values * units("degrees")
        )
        inpt.extr["windu"]["t2"]["data"] = pd.DataFrame(
            index=winds_t2.index, data=u.magnitude, columns=["windu"])
        inpt.extr["windv"]["t2"]["data"] = pd.DataFrame(
            index=winds_t2.index, data=v.magnitude, columns=["windv"])
    return


def read():
    """
    Dispatch to the appropriate reader function based on the current variable.
    """
    readers = {
        "alb": read_alb,
        "cbh": read_cbh,
        "iwv": read_iwv,
        "lw_down": read_lw_down,
        "lw_net": read_lw_net,
        "lw_up": read_lw_up,
        "orog": read_orog,
        "rh": read_rh,
        "spec_hum": read_spec_hum,
        "surf_pres": read_surf_pres,
        "sw_down": read_sw_down,
        "sw_net": read_sw_net,
        "sw_up": read_sw_up,
        "temp": read_temp,
        "windu": read_wind,
        "windv": read_wind,
    }

    reader_func = readers.get(inpt.var)
    if reader_func is None:
        raise ValueError(
            f"No reader function defined for variable '{inpt.var}'")

    return reader_func()
