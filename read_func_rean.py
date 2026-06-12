# -*- coding: utf-8 -*-
"""Load reanalysis data from parquet cache, building it from raw NetCDF on first run."""

import os

import pandas as pd
import inputs as inpt
import tools as tls


def read_rean(vr, data_typ):
    """
    Read processed reanalysis data from parquet files or generate them if missing.

    :param vr: Variable name (e.g., "temp").
    :param data_typ: Dataset type (e.g., "c1" for CARRA1, "c2" for CARRA2, "e5" for ERA5).
    """

    parquet_paths = []

    for year in inpt.years:
        output_file = f"{inpt.extr[vr][data_typ]["fn"]}{inpt.location}_{year}.parquet"
        output_path = os.path.join(
            inpt.basefol[data_typ]["parquets"], output_file)
        parquet_paths.append(output_path)

    missing_years = []
    for year in inpt.years:
        file_name = f"{inpt.extr[vr][data_typ]["fn"]}{inpt.location}_{year}.parquet"
        parquet_path = os.path.join(
            inpt.basefol[data_typ]["parquets"], file_name)
        if not tls.path_exists_with_retry(parquet_path):
            missing_years.append(year)

    if not missing_years == []:
        print("⚙️  Missing parquet files detected. Running processing...")
        for year in missing_years:
            tls.process_rean(vr, data_typ, year)

    data_all = []
    for pq in parquet_paths:
        try:
            data_tmp = pd.read_parquet(pq)
            print(f"📥 Loaded {pq}")
            if not data_tmp.empty:
                data_all.append(data_tmp)
        except Exception as e:
            print(f"⚠️  Could not read {pq}: {e}")

    inpt.extr[vr][data_typ]["data"] = (
        pd.concat(data_all) if data_all else pd.DataFrame()
    )

    tls.filter_based_upon_thaao_avail(inpt.extr, data_typ, vr)

    return
