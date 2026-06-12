#!/usr/bin/env python3
"""
extract_reanalysis.py

Standalone tool to extract a complete multi-variable timeseries from
reanalysis NetCDF files at a user-specified location.

Given target coordinates this script:
  1. Scans each dataset's raw/ folder for available NetCDF files.
  2. Finds the nearest reanalysis grid point using a KD-tree.
  3. Extracts the timeseries for every variable/year found.
  4. Saves one parquet file per variable per year.

Output parquets follow the same filename convention as the main pipeline,
so they are picked up automatically on subsequent runs of main.py.

Usage:
    python extract_reanalysis.py
    python extract_reanalysis.py --lat 76.5149 --lon -68.7477 --name THAAO
    python extract_reanalysis.py --lat 76.5149 --lon -68.7477 --name THAAO --datasets c1,e5
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml
from scipy.spatial import cKDTree

try:
    from paths import shared_drive
except ModuleNotFoundError:
    print("Error: paths.py not found. Run this script from the repository root.")
    sys.exit(1)

# ── Dataset layout ───────────────────────────────────────────────────────────

DATASETS = {
    "c1": {
        "label": "CARRA1",
        "raw": shared_drive / "Reanalysis" / "carra1" / "raw",
        "parquets": shared_drive / "Reanalysis" / "carra1" / "parquets",
        "grid_type": "2d",  # 2-D lat/lon arrays; spatial dims are "y" and "x"
    },
    "c2": {
        "label": "CARRA2",
        "raw": shared_drive / "Reanalysis" / "carra2" / "raw",
        "parquets": shared_drive / "Reanalysis" / "carra2" / "parquets",
        "grid_type": "2d",
    },
    "e5": {
        "label": "ERA5",
        "raw": shared_drive / "Reanalysis" / "era5" / "raw",
        "parquets": shared_drive / "Reanalysis" / "era5" / "parquets",
        "grid_type": "1d",  # 1-D lat/lon; spatial dims are "latitude" and "longitude"
    },
}

CONFIG_DIR = Path("config")

_FN_SUBS = [("thaao_c1", "carra1"), ("thaao_c2", "carra2"), ("thaao_e5", "era5_NG")]


def _normalise_fn(fn: str) -> str:
    for old, new in _FN_SUBS:
        fn = fn.replace(old, new)
    return fn


# ── Config ───────────────────────────────────────────────────────────────────

def load_var_configs(dataset_key: str) -> dict:
    """
    Return {var_name: {fn, var_name}} for every config/*.yaml that has
    a complete section for *dataset_key* (both 'fn' and 'var_name' set).
    """
    configs = {}
    for yaml_path in sorted(CONFIG_DIR.glob("*.yaml")):
        with open(yaml_path) as f:
            cfg = yaml.safe_load(f)
        ds_section = cfg.get(dataset_key)
        if not isinstance(ds_section, dict):
            continue
        fn_raw = ds_section.get("fn", "")
        nc_var = ds_section.get("var_name", "")
        if fn_raw and nc_var:
            configs[yaml_path.stem] = {"fn": _normalise_fn(fn_raw), "var_name": nc_var}
    return configs


# ── Grid helpers ─────────────────────────────────────────────────────────────

def _build_flat_grid(ds: xr.Dataset, grid_type: str):
    """Return (lat_2d, lon_2d, flat_lat, flat_lon) for KD-tree construction."""
    if grid_type == "2d":
        lat = ds["latitude"].values
        lon = ds["longitude"].values % 360
    else:
        lat_1d = ds["latitude"].values
        lon_1d = ds["longitude"].values % 360
        lat, lon = np.meshgrid(lat_1d, lon_1d, indexing="ij")
    return lat, lon, lat.ravel(), lon.ravel()


def find_nearest(lat_2d, lon_2d, flat_lat, flat_lon, target_lat, target_lon):
    """Return (y_idx, x_idx, dist_deg, matched_lat, matched_lon)."""
    tree = cKDTree(np.c_[flat_lat, flat_lon])
    dist, idx = tree.query([target_lat, target_lon % 360])
    y_idx, x_idx = np.unravel_index(idx, lat_2d.shape)
    return int(y_idx), int(x_idx), float(dist), float(lat_2d[y_idx, x_idx]), float(lon_2d[y_idx, x_idx])


# ── Extraction ───────────────────────────────────────────────────────────────

def extract_timeseries(
    ds: xr.Dataset,
    nc_var: str,
    out_col: str,
    y_idx: int,
    x_idx: int,
    grid_type: str,
) -> pd.DataFrame | None:
    """Return a single-column DataFrame at the given grid point, or None."""
    if nc_var not in ds:
        return None
    if grid_type == "2d":
        da = ds[nc_var].isel(y=y_idx, x=x_idx)
    else:
        da = ds[nc_var].isel(latitude=y_idx, longitude=x_idx)
    da = da.drop_vars(
        ["step", "surface", "expver", "number", "latitude", "longitude"],
        errors="ignore",
    )
    df = da.to_dataframe().reset_index()
    time_col = "valid_time" if "valid_time" in df.columns else "time"
    if time_col not in df.columns:
        return None
    return df.set_index(time_col)[[nc_var]].rename(columns={nc_var: out_col})


def process_dataset(
    key: str, info: dict, target_lat: float, target_lon: float, location: str
) -> int:
    """Process one dataset; return the number of parquet files written."""
    raw_dir: Path = info["raw"]
    parquet_dir: Path = info["parquets"]
    grid_type: str = info["grid_type"]

    nc_files = sorted(raw_dir.glob("*.nc"))
    if not nc_files:
        print(f"  No NetCDF files found in {raw_dir}")
        return 0

    print(f"\n{info['label']}: {len(nc_files)} file(s)")

    var_cfgs = load_var_configs(key)
    if not var_cfgs:
        print(f"  No variable configs for dataset '{key}'")
        return 0

    # Determine grid once from the first available file
    with xr.open_dataset(nc_files[0], decode_timedelta=True, engine="netcdf4") as ds0:
        if key in ("c1", "c2"):
            ds0["longitude"] = ds0["longitude"] % 360
        lat_2d, lon_2d, flat_lat, flat_lon = _build_flat_grid(ds0, grid_type)

    y_idx, x_idx, dist, m_lat, m_lon = find_nearest(
        lat_2d, lon_2d, flat_lat, flat_lon, target_lat, target_lon
    )
    print(f"  Nearest grid point: ({m_lat:.4f}°N, {m_lon:.4f}°E)  dist={dist:.4f}°")
    print(f"  Indices: y={y_idx}, x={x_idx}")

    os.makedirs(parquet_dir, exist_ok=True)
    written = 0

    for nc_path in nc_files:
        stem = nc_path.stem  # e.g. "carra1_2m_temperature_2023"
        year_m = re.search(r"_(\d{4})$", stem)
        if not year_m:
            continue
        year = year_m.group(1)

        for vr, vcfg in var_cfgs.items():
            fn_prefix = vcfg["fn"]  # e.g. "carra1_2m_temperature_"
            if not stem.startswith(fn_prefix):
                continue

            out_path = parquet_dir / f"{fn_prefix}{location}_{year}.parquet"
            if out_path.exists():
                print(f"  [skip] {out_path.name}")
                continue

            with xr.open_dataset(nc_path, decode_timedelta=True, engine="netcdf4") as ds:
                if key in ("c1", "c2"):
                    ds["longitude"] = ds["longitude"] % 360
                df = extract_timeseries(ds, vcfg["var_name"], vr, y_idx, x_idx, grid_type)

            if df is None or df.empty:
                print(f"  [warn] {vr} / {year}: empty result, skipped")
                continue

            df.to_parquet(out_path)
            print(f"  Saved  {out_path.name}  ({len(df)} rows)")
            written += 1

    return written


# ── CLI ──────────────────────────────────────────────────────────────────────

def _prompt_float(msg: str) -> float:
    while True:
        try:
            return float(input(msg).strip())
        except ValueError:
            print("  Please enter a valid decimal number.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--lat", type=float, help="Target latitude (°N, positive north)")
    parser.add_argument("--lon", type=float, help="Target longitude (°E, positive east)")
    parser.add_argument("--name", type=str, help="Location name used in output filenames")
    parser.add_argument(
        "--datasets",
        type=str,
        default="all",
        help="Comma-separated dataset keys: c1,c2,e5  (default: all)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print(" Reanalysis Timeseries Extraction")
    print("=" * 60)

    lat = args.lat if args.lat is not None else _prompt_float("Target latitude  (°N): ")
    lon = args.lon if args.lon is not None else _prompt_float("Target longitude (°E): ")
    name = (args.name or input("Location name: ").strip()) or "site"

    if args.datasets.lower() == "all":
        selected = list(DATASETS)
    else:
        selected = [k.strip() for k in args.datasets.split(",") if k.strip() in DATASETS]
        if not selected:
            print(f"No valid dataset keys in '{args.datasets}'. Choose from: {list(DATASETS)}.")
            sys.exit(1)

    print(f"\nTarget  : {lat:.4f}°N, {lon:.4f}°E")
    print(f"Location: {name}")
    print(f"Datasets: {', '.join(selected)}\n")

    total = sum(process_dataset(k, DATASETS[k], lat, lon, name) for k in selected)
    print(f"\nDone — {total} parquet file(s) written.")


if __name__ == "__main__":
    main()
