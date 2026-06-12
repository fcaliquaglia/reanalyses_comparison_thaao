from pathlib import Path
import datetime as dt
import julian
import os
import numpy as np
import pandas as pd
import xarray as xr
import inputs as inpt
import tools as tls


def read_weather(vr):
    """
    Read weather data from THAAO VESPA AWS.

    :param vr: Variable name.
    """
    # Try loading from per-year parquet files
    df_all, count = load_per_year_parquets(vr, "VESPA")

    if count < len(inpt.years):
        nc_file = (
            Path(inpt.basefol["t"]["base"])
            / "thaao_aws_vespa"
            / f'{inpt.extr[vr]["t"]["fn"]}.nc'
        )
        try:
            df = xr.open_dataset(nc_file, engine="netcdf4").to_dataframe()
            print(f"OK: {nc_file.name}")
            df = df[[inpt.extr[vr]["t"]["column"]]].rename(
                columns={inpt.extr[vr]["t"]["column"]: vr}
            )
            df_all = df
        except FileNotFoundError:
            print(f"NOT FOUND: {nc_file.name}")
            df_all = pd.DataFrame(columns=[vr])

        # Save per-year data
        save_per_year_parquets(vr, df_all, "VESPA")

    # Store in global container
    inpt.extr[vr]["t"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t", vr)
    return


def read_rad(vr):
    """
    Read radiation data from THAAO.

    :param vr: Variable name.
    """
    frames = []
    missing_years = []

    # Check which years have existing parquet files
    for year in inpt.years:
        path_out, _ = tls.get_common_paths(vr, year, "RAD")
        if tls.path_exists_with_retry(path_out):
            try:
                df_tmp = pd.read_parquet(path_out)
                if not df_tmp.empty:
                    frames.append(df_tmp)
                    print(f"📥 Loaded {path_out}")
                else:
                    print(f"⚠️ Loaded EMPTY {path_out}")
            except Exception as e:
                print(f"⚠️ Failed to load {path_out}: {e}")
                missing_years.append(year)
        else:
            print(f"⚠️ File not found: {path_out}")
            missing_years.append(year)

    if missing_years:
        for year in missing_years:
            short_year = str(year)[-2:]
            if inpt.var in ["sw_up", "lw_up"]:
                rad_folder = "RAD_UP_30s"
                rad_file = f"THAAO_combined_{year}.csv"
                sep = r"\t" if rad_file.endswith(".csv") else r"\s+"
            elif inpt.var in ["sw_down", "lw_down"]:
                rad_folder = "RAD_DOWN_30s"
                rad_file = f"IRR_{short_year}0101_{short_year}1231_FIN.DAT"
                sep = r"\s+"

            file = (
                Path(inpt.basefol["t"]["base"])
                / "thaao_rad"
                / rad_folder # type: ignore
                / rad_file # type: ignore
            )

            try:
                df = pd.read_table(file, sep=sep, engine="python") # type: ignore
                jd_base = julian.to_jd(dt.datetime(year - 1, 12, 31))

                jd_col = "JDAY_UT" if "JDAY_UT" in df.columns else "JDAY"

                if jd_col in df.columns:
                    # JD 2440587.5 = Unix epoch (1970-01-01 00:00:00 UTC)
                    df.index = pd.to_datetime(
                        (jd_base + df[jd_col].to_numpy() - 2440587.5) * 86400,
                        unit="s",
                    ).round("s")
                else:
                    raise KeyError(
                        f"Neither 'JDAY_UT' nor 'JDAY' found in {rad_file}") # type: ignore

                cols = [inpt.extr[vr]["t"]["column"]]
                df = df[cols].rename(
                    columns={inpt.extr[vr]["t"]["column"]: vr})

                # Prior rounding ensures clean 1-minute bin boundaries
                df = df.resample("1min", label="right").mean()

                df_year = df[df.index.year == year].copy() # type: ignore

                path_out, _ = tls.get_common_paths(vr, year, "RAD")
                df_year.to_parquet(path_out)

                print(f"✅ OK: {file.name} -> Saved to {path_out}")

                frames.append(df_year)

            except FileNotFoundError:
                print(f"❌ NOT FOUND: {file.name}")
            except Exception as e:
                print(f"⚠️ ERROR processing {file.name}: {e}")

    # Final assignment
    df_all = pd.concat(frames) if frames else pd.DataFrame()
    df_all = df_all[~df_all.index.duplicated(keep="first")]
    inpt.extr[vr]["t"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t", vr)
    return


def read_hatpro(vr):
    """
    Read HATPRO data from THAAO.

    :param vr: Variable name.
    """
    # Try loading from per-year parquet files
    df_all, count = load_per_year_parquets(vr, "HATPRO")

    # If not all years loaded, parse .DAT file
    if count < len(inpt.years):
        new_frames = []
        for year in inpt.years:
            file = (
                Path(inpt.basefol["t"]["base"])
                / "thaao_hatpro"
                / "IWV_15min"
                / f'{inpt.extr[vr]["t1"]["fn"]}'
            )
            try:
                df = pd.read_table(file, sep=r"\s+", engine="python")
                jd_base = julian.to_jd(dt.datetime(year - 1, 12, 31))
                # JD 2440587.5 = Unix epoch (1970-01-01 00:00:00 UTC)
                df.index = pd.to_datetime(
                    (jd_base + df["JD_ave"].to_numpy() - 2440587.5) * 86400,
                    unit="s",
                ).round(inpt.extr[vr]["t1"]["time_res"])
                cols = [
                    inpt.extr[vr]["t1"]["column"],
                    "STD_IWV",
                    "N",
                    "std/med"
                ]
                df = df[cols]

                df = df.rename(columns={inpt.extr[vr]["t1"]["column"]: vr})
                df.index.name = "datetime"

                # Save to parquet
                df_year = df[df.index.year == year]  # type: ignore
                path_out, _ = tls.get_common_paths(vr, year, "HATPRO")
                df_year.to_parquet(path_out)
                print(f"✅ Saved data for year {year} to {path_out}")

                new_frames.append(df)
                print(f"OK: {file.name}")
            except FileNotFoundError:
                print(f"NOT FOUND: {file.name}")

        if new_frames:
            frames = ([] if df_all.empty else [df_all]) + new_frames
            df_all = pd.concat(frames)

    # Store in container
    df_all = df_all.sort_index()
    inpt.extr[vr]["t1"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t1", vr)
    return


def read_ceilometer(vr):
    """
    Read ceilometer data from THAAO.

    :param vr: Variable name.
    """
    # Try loading from per-year parquet files
    df_all, count = load_per_year_parquets(vr, "CEIL")

    # If not all years were loaded, parse original .txt files

    if count < len(inpt.years):
        t_all = []
        for i in inpt.dr["ceilometer"][
            inpt.dr["ceilometer"].year.isin(inpt.years)
        ]:
            date_str = i.strftime("%Y%m%d")
            file = (
                Path(inpt.basefol["t"]["base"])
                / "thaao_ceilometer"
                / "medie"
                / "10min"
                / i.strftime("%Y")
                / f'{date_str}{inpt.extr[vr]["t"]["fn"]}.txt'
            )
            try:
                df = pd.read_table(
                    file, sep=r"\s+", engine="python", skiprows=10, header=None
                )
                df_header = pd.read_table(
                    file, sep=r"\s+", engine="python", skiprows=9)
                cols = df_header.columns[1:]
                df.columns = cols

                df["datetime"] = pd.to_datetime(
                    df["date[Y-M-D]"].astype(str) +
                    " " + df["time[h:m:s]"].astype(str)
                )
                df.set_index("datetime", inplace=True)
                df.drop(columns=["date[Y-M-D]", "time[h:m:s]"], inplace=True)

                # Select relevant variable column and rename to vr
                df = (
                    df[
                        [
                            inpt.extr["cbh"]["t"]["column"],
                            inpt.extr["tcc"]["t"]["column"],
                        ]
                    ]
                    .astype(float)
                    .rename(
                        columns={
                            inpt.extr["cbh"]["t"]["column"]: "cbh",
                            inpt.extr["tcc"]["t"]["column"]: "tcc",
                        }
                    )
                )

                t_all.append(df)
                print(f"OK: {file.name}")
            except (FileNotFoundError, pd.errors.EmptyDataError, ValueError) as e:
                print(f"NOT FOUND or EMPTY or FORMAT ERROR: {file.name} - {e}")

        # concatenate all loaded dataframes
        if t_all:
            df_all = pd.concat(t_all)
        else:
            df_all = pd.DataFrame()

        # Save per-year data
        save_per_year_parquets(vr, df_all, "CEIL")

    # Final assignment
    inpt.extr[vr]["t"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t", vr)
    return


def read_aws_ecapac(vr):
    """
    Read AWS ECAPAC data from THAAO.

    :param vr: Variable name.
    """
    # Try loading from per-year parquet files
    df_all, count = load_per_year_parquets(vr, "ECAPAC")

    # If not all years found, read raw .dat files
    if count < len(inpt.years):
        t_all = []
        for i in inpt.dr["aws_ecapac"][
            inpt.dr["aws_ecapac"].year.isin(inpt.years)
        ]:
            date_str = i.strftime("%Y_%m_%d")
            file = (
                Path(inpt.basefol["t"]["base"])
                / "thaao_ecapac_aws_snow"
                / "AWS_ECAPAC"
                / i.strftime("%Y")
                / f'{inpt.extr[vr]["t2"]["fn"]}{date_str}_00_00.dat'
            )
            try:
                df = pd.read_csv(
                    file,
                    skiprows=[0, 3],
                    header=0,
                    decimal=".",
                    delimiter=",",
                    engine="python",
                    index_col="TIMESTAMP",
                ).iloc[1:]
                df.index = pd.to_datetime(df.index)
                df = (
                    df[[inpt.extr[vr]["t2"]["column"]]]
                    .astype(float)
                    .rename(columns={inpt.extr[vr]["t2"]["column"]: vr})
                )
                df.index.name = "datetime"
                t_all.append(df)
                print(f"OK: {file.name}")
            except (FileNotFoundError, pd.errors.EmptyDataError):
                print(f"NOT FOUND: {file.name}")

        if t_all:
            df_all = pd.concat(t_all)
            df_all.columns = [vr]
        else:
            df_all = pd.DataFrame()

    # Save per-year data
    save_per_year_parquets(vr, df_all, "ECAPAC")

    # Store final result
    inpt.extr[vr]["t2"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t2", vr)
    return


def read_iwv_vespa(vr):
    """
    Read IWV VESPA data from THAAO.

    :param vr: Variable name.
    """
    # Try loading from per-year parquet files
    df_all, count = load_per_year_parquets(vr, "IWV_VESPA")

    # If not all years found, read raw .dat files
    if count < len(inpt.years):
        file = (
            Path(inpt.basefol["t"]["base"])
            / "thaao_vespa"
            / "vespaPWVClearSky.txt"
        )
        try:
            df = pd.read_table(
                file, sep=r"\s+", skipfooter=1, skiprows=1, header=None, engine="python")
            df.index = pd.to_datetime(
                df[0] + " " + df[1], format="%Y-%m-%d %H:%M:%S")
            df.drop(columns=[0, 1, 3, 4, 5], inplace=True)
            df.index.name = "datetime"
            df.columns = [vr]
            df_all = df
            df_all.index = pd.to_datetime(df_all.index)
            print(f"OK: {file}")
        except FileNotFoundError:
            print(f"NOT FOUND: {file}.txt")

        # Save per-year data
        save_per_year_parquets(vr, df_all, "IWV_VESPA")

    # Store final result
    inpt.extr[vr]["t"]["data"] = df_all
    tls.filter_based_upon_thaao_avail(inpt.extr, "t", vr)
    return


def load_per_year_parquets(vr, source):
    """
    Loads and concatenates yearly Parquet files using global vr, inpt, and tls,
    with the given source string.

    Parameters:
    -----------
    source : str
        Source identifier passed to get_common_paths, e.g. "RS".

    Returns:
    --------
    pd.DataFrame
        Combined DataFrame from all available years.
    list
        List of years successfully loaded.
    """
    frames = []
    loaded_year = []

    for year in inpt.years:
        path_out, _ = tls.get_common_paths(vr, year, source)
        if tls.path_exists_with_retry(path_out):
            try:
                df_tmp = pd.read_parquet(path_out)
                loaded_year.append(year)
                if df_tmp.empty:
                    print(f"⚠️ Loaded EMPTY {path_out}!")
                else:
                    frames.append(df_tmp)
                    print(f"📥 Loaded {path_out}")
            except Exception as e:
                print(f"⚠️ Failed to load {path_out}: {e}")
        else:
            print(f"⚠️ File not found: {path_out}")

    return pd.concat(frames) if frames else pd.DataFrame(), len(loaded_year)


def save_per_year_parquets(vr, df_all, source):
    """
    Save data for each year from df_all into separate Parquet files.

    Parameters:
    -----------
    df_all : pd.DataFrame
        DataFrame with DatetimeIndex including multiple years.
    source : str, optional
        Source identifier passed to get_common_paths (default: "RS").

    Returns:
    --------
    None
    """
    for year in inpt.years:
        try:
            df_year = df_all[df_all.index.year == year]
        except AttributeError:
            df_all.index = pd.to_datetime(df_all.index, errors="coerce")
            df_year = df_all[df_all.index.year == year]
        path_out, _ = tls.get_common_paths(vr, year, source)
        df_year.to_parquet(path_out)
        if df_year.empty:
            print(f"⚠️ Saved EMPTY data for year {year} to {path_out}!")
        else:
            print(f"✅ Saved data for year {year} to {path_out}")
