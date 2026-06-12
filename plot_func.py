# -*- coding: utf-8 -*-
"""
Functions for plotting time series, residuals, Bland-Altman, and scatter plots for climate reanalysis data.
"""

import matplotlib.cm as cm
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import copy

from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

import inputs as inpt
import plot_tools as plt_tls
import tools as tls
from matplotlib.gridspec import GridSpec

from matplotlib.colors import LogNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from sklearn.metrics import confusion_matrix


def _set_cbar_int_ticks(cb, vmax):
    """Set power-of-10 integer ticks on a log colorbar.
    Must use cb.set_ticks/set_ticklabels (colorbar-level API) — setting on
    cb.ax.xaxis directly is overridden by the colorbar's _update_ticks on save."""
    ticks = [10**i for i in range(int(np.floor(np.log10(max(vmax, 10)))) + 1)]
    cb.set_ticks(ticks)
    cb.set_ticklabels([str(t) for t in ticks])


def plot_ts(period_label):
    print(f"[INFO] Plotting time series: {period_label}")
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    n_years = len(inpt.years)
    fs = (18, 5 * n_years) if n_years > 1 else (16, 6)
    fig = Figure(figsize=fs, dpi=inpt.dpi, layout='constrained')
    FigureCanvasAgg(fig)
    ax_array = fig.subplots(n_years, 1, squeeze=False)
    ax = ax_array.flatten()

    plot_comps = ["c1", "c2"] if inpt.carra2 else var_data.get(
        "plot_comps", [])
    if ref_x not in plot_comps:
        plot_comps = plot_comps + [ref_x]

    plot_vars = tls.plot_vars_cleanup(plot_comps, var_data)

    str_name = f"{inpt.tres}_{period_label}_ts_{vr}_{inpt.years[0]}-{inpt.years[-1]}"
    fig.suptitle(str_name.replace("_", " "), fontweight="bold", fontsize=14)

    kwargs_ori = {"alpha": 0.15, "lw": 0.5, "zorder": 1}
    kwargs_res = {"lw": 0, "marker": "o", "ms": 3,
                  "markerfacecolor": "none", "zorder": 2}

    for i, year in enumerate(inpt.years):
        for data_typ in plot_vars:
            d_res = var_data[data_typ].get("data_res")
            if not d_res:
                continue

            if "original" in d_res:
                y_ori = d_res["original"][vr]
                mask = plt_tls.get_seasonal_mask(
                    y_ori.index, year, period_label)
                if mask.any():
                    ax[i].plot(y_ori.loc[mask].index, y_ori.loc[mask].values,
                               color=inpt.var_dict[data_typ]["col_ori"], **kwargs_ori)

            if inpt.tres in d_res:
                y_res = d_res[inpt.tres][vr]
                mask = plt_tls.get_seasonal_mask(
                    y_res.index, year, period_label)
                if mask.any():
                    ax[i].plot(y_res.loc[mask].index, y_res.loc[mask].values,
                               color=inpt.var_dict[data_typ]["col"],
                               label=inpt.var_dict[data_typ]["label"], **kwargs_res)

        plt_tls.format_ts(ax[i], year, i, period_label)

        if i == 0:
            ax[i].legend(loc="upper right", ncol=min(len(plot_vars), 4),
                         fontsize='small', frameon=True, shadow=True)

    save_folder = os.path.join(
        inpt.basefol["out"]["base"], inpt.location, f"v{inpt.version}", inpt.tres)
    tls._make_dir_with_retry(save_folder)
    fig.savefig(os.path.join(
        save_folder, f"{str_name}.png"), bbox_inches="tight")


def plot_residuals(period_label):
    print(f"[INFO] Plotting residuals: {period_label}")

    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    n_years = len(inpt.years)
    fs = (18, 5 * n_years) if n_years > 1 else (16, 6)
    fig = Figure(figsize=fs, dpi=inpt.dpi, layout='constrained')
    FigureCanvasAgg(fig)
    ax_array = fig.subplots(n_years, 1, squeeze=False)
    ax = ax_array.flatten()

    plot_comps = ["c1", "c2"] if inpt.carra2 else var_data.get(
        "plot_comps", [])
    plot_vars = tls.plot_vars_cleanup(plot_comps, var_data)

    str_name = f"{inpt.tres}_{period_label}_residuals_{vr}_{inpt.years[0]}-{inpt.years[-1]}"
    fig.suptitle(str_name.replace("_", " "), fontweight="bold")

    for i, year in enumerate(inpt.years):
        ax[i].axhline(0, color="black", lw=1.5, ls="-", alpha=0.8)

        for data_typ in plot_vars:
            tres, _ = tls.get_tres(data_typ)
            try:
                ref_df = var_data[ref_x]["data_res"][tres][vr]
                mod_df = var_data[data_typ]["data_res"][tres][vr]
            except KeyError:
                continue

            mask = plt_tls.get_seasonal_mask(mod_df.index, year, period_label)
            if not mask.any():
                continue

            y_sub = mod_df.loc[mask]
            x_sub = ref_df.reindex(
                y_sub.index, method='nearest', tolerance=pd.Timedelta('30min'))
            residuals = (y_sub - x_sub).dropna()

            if residuals.empty:
                continue

            markerline, stemlines, baseline = ax[i].stem(
                residuals.index, residuals.values,
                label=inpt.var_dict[data_typ]["label"]
            )
            plt.setp(
                markerline, color=inpt.var_dict[data_typ]["col"], markersize=2)
            plt.setp(
                stemlines, color=inpt.var_dict[data_typ]["col"], linewidth=0.5, alpha=0.5)
            baseline.set_visible(False)

        plt_tls.format_ts(ax[i], year, i, period_label, residuals=True)

        if i == 0:
            ax[i].legend(loc="upper right", ncol=min(len(plot_vars), 3),
                         fontsize='small', frameon=True)

    save_folder = os.path.join(
        inpt.basefol["out"]["base"], inpt.location, f"v{inpt.version}", inpt.tres)
    tls._make_dir_with_retry(save_folder)
    fig.savefig(os.path.join(
        save_folder, f"{str_name}.png"), bbox_inches="tight")



def plot_scatter_all(period_label):
    """Generate 2D histogram scatter plots with marginal distributions and KL divergence."""
    print(
        f"[INFO] Generating optimized scatter plots for period: {period_label}")
    fig = Figure(figsize=(14, 17), dpi=inpt.dpi)
    FigureCanvasAgg(fig)
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    plot_comps = ["c1", "c2"] if inpt.carra2 else var_data["plot_comps"]
    plot_vars = tls.plot_vars_cleanup(plot_comps, var_data)

    fig.subplots_adjust(top=0.92, hspace=0.3)

    ncols = 2
    height_ratios = [1, 3]
    joint_axes = []
    marg_x_axes = []

    for i, data_typ in enumerate(plot_vars):
        row, col = divmod(i, ncols)
        left, bottom = 0.05 + col * 0.475, 0.05 + (1 - row) * 0.485

        gs = GridSpec(2, 1, height_ratios=height_ratios,
                      left=left, right=left + 0.4,
                      bottom=bottom, top=bottom + 0.4,
                      hspace=0.05, figure=fig)

        ax_marg_x = fig.add_subplot(gs[0, 0])
        ax_joint = fig.add_subplot(gs[1, 0], sharex=ax_marg_x)
        joint_axes.append(ax_joint)
        marg_x_axes.append(ax_marg_x)

        plt.setp(ax_marg_x.get_xticklabels(), visible=False)

        # --- Data Retrieval & Alignment ---
        tres, tres_tol = tls.get_tres(data_typ)
        x = var_data[ref_x]["data_res"][tres][inpt.var]
        y = var_data[data_typ]["data_res"][tres][inpt.var]

        time_range = plt_tls.make_time_range(
            inpt.years[0], inpt.years[-1], tres)
        x_all = x.reindex(time_range, method="nearest",
                          tolerance=pd.Timedelta(tres_tol)).astype(float)
        y_all = y.reindex(time_range).astype(float)

        # Seasonal Masking (includes logic to keep valid indices)
        season_months = inpt.all_seasons["all"]["months"]
        valid_idx = ~(x_all.isna() | y_all.isna()
                      ) & x_all.index.month.isin(season_months)
        x_v, y_v = x_all[valid_idx].values, y_all[valid_idx].values

        # --- MATH: np.histogram2d ---
        vmin, vmax = var_data["min"], var_data["max"]
        bin_edges = np.arange(
            vmin, vmax + var_data["bin_size"], var_data["bin_size"])

        counts, xedges, yedges = np.histogram2d(
            x_v, y_v, bins=[bin_edges, bin_edges])

        # Masking zeros for visual transparency
        counts = np.ma.masked_where(counts == 0, counts)
        vmax_hist = np.percentile(
            counts.compressed(), 99) if counts.count() > 0 else 1
        vmax_norm = max(vmax_hist, 10)  # minimum colorbar range is always 1–10

        # --- VIEW: pcolormesh ---
        cmap = copy.copy(plt.get_cmap(inpt.var_dict[data_typ]["cmap"]))
        cmap.set_bad("white")

        mesh = ax_joint.pcolormesh(xedges, yedges, counts.T,
                                   cmap=cmap,
                                   norm=LogNorm(vmin=1, vmax=vmax_norm),
                                   shading='flat')

        # --- Marginal Histograms (Optimized for KL Divergence) ---
        # Note: density=True is mandatory for the KL Divergence calculation later
        ref_dist, _, _ = ax_marg_x.hist(x_v, bins=bin_edges, density=True, histtype="step",
                                        linewidth=1.5, color=inpt.var_dict[ref_x]["col_distr"], zorder=2)
        cmp_dist, _, _ = ax_marg_x.hist(y_v, bins=bin_edges, density=True, alpha=0.5,
                                        color=inpt.var_dict[data_typ]["col_distr"], zorder=1)

        # Store distributions in var_data for calc_stats
        var_data[ref_x].setdefault("data_marg_distr", {})[tres] = {
            inpt.var: ref_dist, "tres": tres}
        var_data[data_typ].setdefault("data_marg_distr", {})[tres] = {
            inpt.var: cmp_dist, "tres": tres}

        # --- Formatting & Colorbar ---
        cax = inset_axes(ax_joint, width="80%", height="25%", loc="lower center",
                         bbox_to_anchor=(0, -0.15, 1, 0.1), bbox_transform=ax_joint.transAxes)

        cb = fig.colorbar(mesh, cax=cax, orientation="horizontal",
                          extend="both" if np.any(counts > vmax_norm) else "min")
        cb.set_label("Counts")
        _set_cbar_int_ticks(cb, vmax_norm)

        plt_tls.format_scatterplot(ax_joint, data_typ, i, hist2d=True)

        if len(x_v) >= 2:
            plt_tls.calc_draw_fit(joint_axes, i, x_v, y_v, "all", data_typ, print_stats=True)

    # Global normalization for marginal Y-axes (optional, but recommended)
    plt_tls.sync_marginal_y_axes(marg_x_axes)

    # --- Save & Close ---
    if inpt.location:
        folder_path = os.path.join(
            inpt.basefol["out"]["base"], inpt.location, f"v{inpt.version}", inpt.tres)
        tls._make_dir_with_retry(folder_path)
        save_path = os.path.join(
            folder_path, f"{str_name.replace(' ', '_')}.png")
        fig.savefig(save_path, bbox_inches="tight")
        print(f"[SUCCESS] Plot saved: {save_path}")


def plot_scatter_seasonal(period_label):
    """
    Plot scatter plots separated by season.
    Applies polynomial fitting to seasonal data, formats the plots, and saves the figure.

    : param period_label: Label indicating the time period or season for the plots.
    : type period_label: str
    """
    print(
        f"[INFO] Generating seasonal scatter plots for period: {period_label}")

    fig = Figure(figsize=(14, 14), dpi=inpt.dpi)
    FigureCanvasAgg(fig)
    ax = fig.subplots(2, 2)
    axs = ax.ravel()
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    if inpt.carra2:
        plot_comps = ["c1", "c2"]
    else:
        plot_comps = var_data["plot_comps"]

    plot_vars = tls.plot_vars_cleanup(plot_comps, var_data)

    fig.subplots_adjust(top=0.93)
    background_col = "grey"
    plt_tls.frame_and_axis_removal(axs, len(plot_comps))

    # Before the loop, define the colormap and normalization
    cmap = cm.get_cmap(inpt.seasons[period_label]["cmap_hexbin"])
    cmap.set_under(background_col)

    for i, data_typ in enumerate(plot_vars):
        axs[i].set_facecolor(background_col)
        tres, tres_tol = tls.get_tres(data_typ)

        x = var_data[ref_x]["data_res"][tres][inpt.var]
        y = var_data[data_typ]["data_res"][tres][inpt.var]
        time_range = plt_tls.make_time_range(
            inpt.years[0], inpt.years[-1], tres)

        x_all = x.reindex(
            time_range, method="nearest", tolerance=pd.Timedelta(tres_tol)
        ).astype(float)
        y_all = y.reindex(time_range).astype(float)

        season_months = inpt.seasons[period_label]["months"]
        x_season = x_all.loc[x_all.index.month.isin(season_months)]
        y_season = y_all.loc[y_all.index.month.isin(season_months)]

        valid_idx = ~(x_season.isna() | y_season.isna())
        x_valid, y_valid = x_season[valid_idx], y_season[valid_idx]

        print(
            f"===={inpt.var_dict[ref_x]["label"]} - {inpt.var_dict[data_typ]["label"]}"
        )

        vmin, vmax = var_data["min"], var_data["max"]

        if (
            vmin >= vmax
            or not (np.isfinite(vmin) and np.isfinite(vmax))
        ):
            axs[i].text(
                0.1, 0.5, "Invalid histogram range", transform=axs[i].transAxes
            )
            continue
        else:
            bin_edges = np.arange(
                vmin, vmax + var_data["bin_size"], var_data["bin_size"])

        # Draw hexbin once
        binsize = int((vmax - vmin) / (var_data["bin_size"]))
        im = axs[i].hexbin(
            x_valid, y_valid,
            gridsize=binsize,
            cmap=cmap,
        )

        # Get counts per hex
        counts = im.get_array()  # 1D array of counts
        filtered_counts = counts[counts > 0]
        im.remove()

        if filtered_counts.size == 0:
            vmax_hex = 1  # safe fallback
        else:
            vmax_hex = np.percentile(filtered_counts, 99)  # 99th percentile
        vmax_hex = max(vmax_hex, 10)  # minimum colorbar range is always 1–10

        # Update the normalization
        binsize = int((vmax-vmin)/(var_data["bin_size"]))
        norm = LogNorm(vmin=1, vmax=vmax_hex)
        im = axs[i].hexbin(
            x_valid, y_valid,
            gridsize=binsize,
            norm=norm,
            cmap=cmap,
            mincnt=1
        )

        cbar = fig.colorbar(
            im,               # the QuadMesh returned by hist2d
            ax=axs[i],        # only this subplot
            orientation='horizontal',  # or 'horizontal' if you prefer
            fraction=0.05,    # size of the colorbar
            pad=0.15,          # spacing from subplot
            aspect=30          # shape
        )
        cbar.set_label("Counts")
        _set_cbar_int_ticks(cbar, vmax_hex)

        if valid_idx.sum() >= 2:
            plt_tls.calc_draw_fit(
                axs,
                i,
                x_valid,
                y_valid,
                period_label,
                data_typ,
                print_stats=True,
                print_KL=False,
            )
        else:
            print("[WARN]: Not enough data points for proper fit (need at least 2).")

        plt_tls.format_scatterplot(axs[i], data_typ, i, hist2d=True)

    if inpt.location is not None:
        save_path = os.path.join(
            inpt.basefol["out"]["base"],
            inpt.location,
            f"v{inpt.version}",
            inpt.tres,
            f"{str_name.replace(" ", "_")}.png",
        )
        fig.savefig(save_path, bbox_inches="tight")


def clear_cloudy_plot():
    """
    Generate plots comparing clear and cloudy conditions across datasets.
    Top panel: histogram with clear/cloudy fractions
    Bottom panels: confusion matrices for CARRA1 and comparison dataset
    """

    vr = "cbh"
    var_data = inpt.extr[vr]

    # --- Determine time resolutions ---
    tres_c1, tol_c1 = tls.get_tres("c1")
    tres_c2, tol_c2 = tls.get_tres("c2") if inpt.carra2 else (None, None)
    tres_e5, tol_e5 = tls.get_tres("e5")
    tres_t, tol_t = tls.get_tres("t")

    # --- Load data using the frequency / original ---
    carra1 = var_data["c1"]["data_res"][tres_c1]

    if inpt.carra2:
        comp_name = "CARRA2"
        comp_data = var_data["c2"]["data_res"][tres_c2]
    else:
        comp_name = "ERA5"
        comp_data = var_data["e5"]["data_res"][tres_e5]

    # --- THAAO datasets at different resolutions ---
    thaao_carra1 = var_data["t"]["data_res"][tres_c1]  # match CARRA1
    thaao_era5 = var_data["t"]["data_res"][tres_e5]  # match ERA5

    # --- Compute confusion matrices ---
    cm_carra1 = compute_confusion(carra1, thaao_carra1)
    cm_comp = compute_confusion(
        comp_data, thaao_era5 if comp_name == "ERA5" else thaao_carra1
    )

    # --- Compute fractions and counts ---
    carra1_frac, carra1_counts = compute_fraction_and_counts(carra1)
    comp_frac, comp_counts = compute_fraction_and_counts(comp_data)
    thaao_carra1_frac, thaao_carra1_counts = compute_fraction_and_counts(
        thaao_carra1)
    thaao_era5_frac, thaao_era5_counts = compute_fraction_and_counts(
        thaao_era5)

    # --- Plot setup: 2 rows, histogram on top ---
    fig = Figure(figsize=(9, 10))
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1])
    ax_hist = fig.add_subplot(gs[0, :])
    ax_cm_carra = fig.add_subplot(gs[1, 0])
    ax_cm_comp = fig.add_subplot(gs[1, 1])

    # --- Panel labels ---
    ax_hist.text(0.02, 0.95, "a)", transform=ax_hist.transAxes,
                 fontsize=14, va="top")
    ax_cm_carra.text(
        0.02, 0.95, "b)", transform=ax_cm_carra.transAxes, fontsize=14, va="top"
    )
    ax_cm_comp.text(
        0.02, 0.95, "c)", transform=ax_cm_comp.transAxes, fontsize=14, va="top"
    )

    x = np.array([0, 1])

    # --- Histogram ---
    if comp_name == "ERA5":
        # Four bars: CARRA1, THAAO 3h, ERA5, THAAO 1h
        width = 0.15

        color_thaao3h = "dimgray"   # dark grey
        color_thaao1h = "lightgray"  # light grey

        bars1 = ax_hist.bar(
            x - 1.5*width, carra1_frac, width, color=inpt.var_dict["c1"]["col_ori"], label="CARRA1"
        )
        bars2 = ax_hist.bar(
            x - 0.5*width, thaao_carra1_frac, width, color=color_thaao3h, label="THAAO 3h"
        )
        bars3 = ax_hist.bar(
            x + 0.5*width, comp_frac, width, color=inpt.var_dict["e5"]["col_ori"], label="ERA5"
        )
        bars4 = ax_hist.bar(
            x + 1.5*width, thaao_era5_frac, width, color=color_thaao1h, label="THAAO 1h"
        )

        # Annotate bars
        annotate_bars(ax_hist, bars1, carra1_counts)
        annotate_bars(ax_hist, bars2, thaao_carra1_counts)
        annotate_bars(ax_hist, bars3, comp_counts)
        annotate_bars(ax_hist, bars4, thaao_era5_counts)
    else:
        # Three bars: CARRA1, CARRA2, THAAO
        width = 0.25
        bars1 = ax_hist.bar(
            x - width,
            carra1_frac,
            width,
            color=inpt.var_dict["c1"]["col_ori"],
            label="CARRA1",
        )
        bars2 = ax_hist.bar(
            x, comp_frac, width, color=inpt.var_dict["c2"]["col_ori"], label="CARRA2"
        )
        bars3 = ax_hist.bar(
            x + width,
            thaao_carra1_frac,
            width,
            color=inpt.var_dict["t"]["col_ori"],
            label="THAAO",
        )

        annotate_bars(ax_hist, bars1, carra1_counts)
        annotate_bars(ax_hist, bars2, comp_counts)
        annotate_bars(ax_hist, bars3, thaao_carra1_counts)

    ax_hist.set_xticks(x)
    ax_hist.set_xticklabels(["Clear", "Cloudy"])
    ax_hist.set_ylabel("Percentage (%)")
    ax_hist.set_ylim(0, 100)
    ax_hist.legend(loc="upper center")

    # --- Confusion matrices ---

    plot_confusion(
        ax_cm_carra,
        cm_carra1.T,
        "",
        obs_label="CARRA1",
        model_label="THAAO",
        cmap=inpt.var_dict["c1"]["cmap_conf"],
    )

    cmap_color = (
        inpt.var_dict["c2"]["cmap_conf"]
        if comp_name == "CARRA2"
        else inpt.var_dict["e5"]["cmap_conf"]
    )

    plot_confusion(
        ax_cm_comp,
        cm_comp.T,
        "",
        obs_label=comp_name,
        model_label="THAAO",
        cmap=cmap_color,
    )

    fig.tight_layout()

    save_path = os.path.join(
        inpt.basefol["out"]["base"],
        inpt.location,
        f"v{inpt.version}",
        inpt.tres,
        f"{inpt.tres}_clear_cloudy_carra1_{comp_name.lower()}_vs_thaao.png",
    )
    fig.savefig(save_path, dpi=300, bbox_inches="tight")



def compute_fraction_and_counts(df):
    counts = df["cbh_flag"].value_counts().sort_index().reindex([
        0, 1], fill_value=0)
    fraction = (counts / counts.sum() * 100).values
    return fraction, counts.values


def annotate_bars(ax, bars, counts):
    """Add absolute count annotations above each bar."""
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"N={count}",
            ha="center",
            va="bottom",
            fontsize=9,
        )


def compute_confusion(df_model, df_obs):

    merged = pd.concat(
        [df_model["cbh_flag"], df_obs["cbh_flag"]], axis=1, join="inner")

    merged.columns = ["model", "obs"]

    cm = confusion_matrix(merged["obs"], merged["model"], labels=[0, 1])

    return cm


def plot_confusion(
    ax, cm, title, obs_label="Observation", model_label="Model", cmap="Blues"
):

    cm_norm = cm / cm.sum(axis=0, keepdims=True) * 100

    ax.imshow(cm_norm, cmap=cmap, vmin=0, vmax=100, origin="lower")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Clear", "Cloudy"])
    ax.set_yticklabels(["Clear", "Cloudy"])

    ax.set_xlabel(model_label)
    ax.set_ylabel(obs_label)
    ax.set_title(title)

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n{cm_norm[i, j]:.1f}%",
                ha="center",
                va="center",
                fontsize=9,
            )

    return
