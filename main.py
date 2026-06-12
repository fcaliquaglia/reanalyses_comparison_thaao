#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Main script for reading, processing, and plotting climate reanalysis data.

Authors:
    Filippo Cali' Quaglia
"""

import matplotlib
matplotlib.use('Agg')
import math
import concurrent.futures
import inputs as inpt
import plot_func as plt_f
import read_funcs as rd_funcs
import res_func as rs_f
import tools as tls


def process_variable(var, tres):
    """Reads, processes, and plots data for a single variable at a given time resolution."""

    inpt.var = var
    inpt.tres = tres

    print("\n----------------------------")
    print(f"Variable:        {var}")
    print(f"Time Resolution: {tres}")
    print("----------------------------")

    try:
        rd_funcs.read()
    except ValueError as e:
        print(f"Skipping {var} at {tres}: {e}")
        return

    rs_f.data_resampling()

    # --- Special handling for CBH ---
    if var == "cbh":
        plt_f.clear_cloudy_plot()
        rs_f.cbh_select_cloudy()

    # --- Build all plot tasks (all period labels, all plot types) ---
    period_labels = ["all"] + (list(inpt.seasons) if tres == "original" else [])

    all_tasks = (
        [(plt_f.plot_ts, lbl) for lbl in period_labels]
        + [(plt_f.plot_residuals, lbl) for lbl in period_labels]
        + [(plt_f.plot_scatter_all, "all")]
        + ([(plt_f.plot_scatter_seasonal, s) for s in inpt.seasons] if tres == "original" else [])
    )

    with concurrent.futures.ThreadPoolExecutor() as ex:
        futs = {ex.submit(fn, arg): (fn.__name__, arg) for fn, arg in all_tasks}
        for fut in concurrent.futures.as_completed(futs):
            name, arg = futs[fut]
            try:
                fut.result()
            except Exception as e:
                print(f"[ERROR] {name}({arg}): {e}")


def is_valid_ref(ref_x):
    return ref_x is not None and not (isinstance(ref_x, float) and math.isnan(ref_x))


def main():
    tls.create_output_dirs()

    print(f"\n\n=== Location: {inpt.location} ===\n")

    for tres in inpt.tres_list:
        print(f"\n=== Processing Time Resolution: {tres} ===\n")

        for var in inpt.list_var:
            ref_x = inpt.extr.get(var, {}).get("ref_x")

            if is_valid_ref(ref_x):
                process_variable(var, tres)


if __name__ == "__main__":
    main()
