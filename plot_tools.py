# -*- coding: utf-8 -*-
"""Axis formatting, statistical annotations, and fit-drawing utilities for plots."""

import os
import numpy as np
import inputs as inpt
import pandas as pd
import datetime as dt
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import calendar
import tools as tls


def make_time_range(start_year, end_year, tres):
    """
    Create a time range for plotting based on resolution.

    :param start_year: Start year.
    :param end_year: End year.
    :param tres: Time resolution.
    :return: Time range.
    """
    time_range = pd.date_range(
        start=pd.Timestamp(start_year, 1, 1),
        end=pd.Timestamp(end_year, 12, 31, 23, 59),
        freq=tres,
    )

    return time_range


def format_ts(ax, year, yy, period_label, residuals=False):
    vr = inpt.var
    var_data = inpt.extr[vr]

    # Compute time limits
    if period_label == "all":
        start_dt = dt.datetime(year, 1, 1)
        end_dt = dt.datetime(year, 12, 31)
    elif period_label in inpt.seasons:
        months = inpt.seasons[period_label]["months"]
        if 12 in months and any(m < 12 for m in months):
            start_dt = dt.datetime(year - 1, 12, 1)
            end_month = max(m for m in months if m < 12)
            last_day = calendar.monthrange(year, end_month)[1]
            end_dt = dt.datetime(year, end_month, last_day)
        else:
            start_month = min(months)
            end_month = max(months)
            last_day = calendar.monthrange(year, end_month)[1]
            start_dt = dt.datetime(year, start_month, 1)
            end_dt = dt.datetime(year, end_month, last_day)
    else:
        start_dt = dt.datetime(year, 1, 1)
        end_dt = dt.datetime(year, 12, 31)

    ax.set_xlim(start_dt, end_dt)
    ax.xaxis.set_major_formatter(inpt.myFmt)

    ylim = (
        (var_data["res_min"], var_data["res_max"])
        if residuals
        else (var_data["min"], var_data["max"])
    )

    format_ax(ax, ylim=ylim, letter=f"{inpt.letters[yy]})    {year}")



def format_scatterplot(ax, data_typ, ii, hist2d=False):
    vr = inpt.var
    var_data = inpt.extr[vr]
    vmin = var_data["min"]
    vmax = var_data["max"]
    ref_x = var_data["ref_x"]
    if hist2d:
        # a) normal black letter, b) colored label, c) black bin size
        letter = [
            (f"{inpt.letters[ii]}) ", "black"),
            (
                f"{inpt.var_dict[data_typ]["label"]}  bin size={inpt.extr[vr]["bin_size"]:.2f} {inpt.extr[vr]["uom"].strip("[]")}",
                inpt.var_dict[data_typ]["col"],
            ),
        ]
        id_line = False
    else:
        letter = [
            (f"{inpt.letters[ii]}) ", "black"),
            (inpt.var_dict[data_typ]["label"], inpt.var_dict[data_typ]["col"]),
        ]
        id_line = True

    format_ax(
        ax,
        xlabel=f"${var_data["label_name"]}_{{{inpt.var_dict[ref_x]["label"]}}}$ {var_data["uom"]}",
        ylabel=f"${var_data["label_name"]}_{{{inpt.var_dict[data_typ]["label"]}}}$ {var_data["uom"]}",
        xlim=(vmin, vmax),
        ylim=(vmin, vmax),
        letter=letter,
        identity_line=id_line,
    )


def smart_formatter(x, _):
    """
    Smart formatter for axis ticks.

    :param x: Value to format.
    :param _: Positional argument (unused).
    :return: Formatted string.
    """
    if x == 0:
        return "0"
    elif abs(x) >= 1:
        return f"{x:.0f}"
    else:
        return f"{x:.{abs(int(np.floor(np.log10(abs(x)))))}f}"


def frame_and_axis_removal(axs, n_plots):
    """
    Hide extra axes beyond the number of plots needed.

    :param axs: Flattened array of matplotlib axes.
    :param n_plots: Number of actual plots to show.
    """
    for i in range(n_plots, len(axs)):
        axs[i].set_visible(False)


def get_seasonal_mask(df_index, target_year, period_label):
    """Return a boolean mask filtering a DatetimeIndex to the given year and season."""

    if period_label == "all":
        return df_index.year == target_year

    season_months = inpt.seasons[period_label]["months"]
    is_cross_year = (12 in season_months) and (1 in season_months)

    if not is_cross_year:
        # Standard seasons (MAM, JJA, SON): all months fall within the target year
        return (df_index.year == target_year) & (df_index.month.isin(season_months))
    else:
        # Cross-year season (DJF): Jan/Feb of target year + December of previous year
        months_curr = [m for m in season_months if m < 6]  # [1, 2]
        months_prev = [m for m in season_months if m > 6]  # [12]

        mask_curr = (df_index.year == target_year) & (
            df_index.month.isin(months_curr))
        mask_prev = (df_index.year == target_year -
                     1) & (df_index.month.isin(months_prev))
        return mask_curr | mask_prev


def get_colormap_colors(name, n):
    """
    Returns n colors from a colormap with fixed mathematical spacing.
    Progresses from Dark (0.9) to Light (0.3).
    """
    cmap = plt.get_cmap(name)
    # 0.9 is the saturated/dark end, 0.3 is the pale/light end
    return [cmap(i) for i in np.linspace(0.9, 0.3, n)]


def calc_draw_fit(
    axs, i, xxx, yyy, per_lab, data_typ, print_stats=True, print_KL=True
):
    """
    Performs linear regression on data (xxx, yyy), plots the fit line and 1:1 line,
    and optionally annotates stats (R, N, MBE, rmsd) on subplot axs[i].

    :param axs: Matplotlib axes array.
    :param i: Index of subplot to plot on.
    :param xxx: x-data (pd.Series or np.array).
    :param yyy: y-data (pd.Series or np.array).
    :param per_lab: Key for color in inpt.seasons.
    :param print_stats: Whether to display stats text.
    """
    if per_lab == "all":
        col = inpt.var_dict[data_typ]["col"]
    else:
        col = inpt.seasons[per_lab]["col"]
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    xx = np.asarray(xxx).flatten()
    yy = np.asarray(yyy).flatten()
    xx_all = xx
    yy_all = yy

    # Mask out non-finite values
    mask = np.isfinite(xx_all) & np.isfinite(yy_all)
    xx = xx_all[mask]
    yy = yy_all[mask]
    if len(xx) > 1 and len(yy) > 1:
        b, a = np.polyfit(xx, yy, 1)
        var_min = var_data["min"]
        var_max = var_data["max"]
        xseq = np.linspace(var_min, var_max, 1000)

        axs[i].plot(xseq, a + b * xseq, color=col, lw=2.5, ls="--", alpha=0.5)
        axs[i].plot(
            [var_min, var_max], [var_min, var_max], color="black", lw=1.5, ls="-"
        )
    else:
        print(
            f"[WARN] Not enough data points for regression fit (len={len(xx)})")
        return

    if print_stats:
        stats, ref_stats = calc_stats(xx, yy, data_typ, per_lab)
        if stats is None:
            return
        r2 = stats["r2"]
        N = stats["N"]
        rmsd = stats["rmsd"]
        MAB = stats["MAB"]
        MB = stats["MB"]
        RB = stats["RB"]
        std_x = ref_stats["std_x"]
        std_y = stats["std_y"]
        KGE12 = stats["KGE12"]
        KL_bits = stats["kl_bits"]

        def escape_label(label):
            return label.replace("_", r"\_")

        stats_lines = []
        stats_lines.append(f"R² = {r2:.2f}\n")
        stats_lines.append(f"N = {N}\n")
        stats_lines.append(f"y = {b:+.1f}x {a:+.1f}\n")
        stats_lines.append(f"MAB = {MAB:.1f} {var_data["uom"].strip("[]")}\n")
        stats_lines.append(f"MB = {MB:.1f} {var_data["uom"].strip("[]")}\n")
        if inpt.var in ["windu", "windv", "lw_net", "temp"]:
            stats_lines.append(f"RB = NA\n")
        else:
            stats_lines.append(f"RB = {RB:.1f}%\n")
        stats_lines.append(
            f"RMSD = {rmsd:.1f} {var_data["uom"].strip("[]")}\n")
        stats_lines.append(f"KGE₁₂ = {KGE12:.2f}\n")

        if print_KL and not getattr(inpt, "carra2", False):
            stats_lines.append(f"$D_{{KL}} = {KL_bits:.2f}$ bits")

        stats_text = "".join(stats_lines)

        axs[i].text(
            0.65,
            0.20,
            stats_text,
            transform=axs[i].transAxes,
            fontsize=10,
            color="black",
            ha="left",
            va="center",
            bbox=dict(facecolor="white", edgecolor="white"),
        )


def calc_stats(x, y, data_typ, per_lab):
    """
    Calculate statistics for data comparison. Returns (stats, ref_stats) dicts.
    """
    vr = inpt.var
    var_data = inpt.extr[vr]
    ref_x = var_data["ref_x"]

    tres, _ = tls.get_tres(data_typ)

    mask = np.isfinite(x) & np.isfinite(y)
    x_v = x[mask]
    y_v = y[mask]

    if x_v.size < 2:
        print(
            f"[WARN] Not enough valid points for stats: {data_typ} at {tres}")
        return None, None

    stats = {}
    ref_stats = {}

    diff = y_v - x_v
    corcoeff = np.corrcoef(x_v, y_v)[0, 1]

    stats["r2"] = corcoeff ** 2
    # N equals x_v.size because the isfinite mask was already applied
    stats["N"] = x_v.size
    stats["rmsd"] = np.sqrt(np.mean(diff**2))
    stats["MAB"] = np.mean(np.abs(diff))
    stats["MB"] = np.mean(diff)

    nonzero = x_v != 0
    if np.any(nonzero):
        stats["RB"] = np.mean(diff[nonzero] / x_v[nonzero]) * 100.0
    else:
        stats["RB"] = np.nan

    ref_stats["std_x"] = np.std(x_v)
    stats["std_y"] = np.std(y_v)
    stats["KGE12"] = kge2012_metric(x_v, y_v)

    stats["kl_bits"] = np.nan
    if per_lab == "all":
        try:
            bin_s = var_data.get("bin_size", 1.0)
            P = np.array(var_data[ref_x]["data_marg_distr"][tres][vr]) * bin_s
            Q = np.array(var_data[data_typ]
                         ["data_marg_distr"][tres][vr]) * bin_s
            stats["kl_bits"] = kl_divergence(P, Q) / np.log(2)
        except (KeyError, TypeError):
            print(
                f"[WARN] Distribution data missing for KL calculation: {data_typ}")

    return stats, ref_stats


def format_ax(
    ax,
    xlabel="",
    ylabel="",
    title=None,
    letter=None,
    xlim=None,
    ylim=None,
    identity_line=False,
    fontweight="bold",
    fontsize="medium",
    binsize=None,
):
    """
    Generic axis formatting helper.
    letter can be:
      - a string → drawn in default color
      - a list of tuples [(text1, color1), (text2, color2), ...]
    """
    # --- labels and title ---
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title is not None:
        ax.set_title(title)

    # --- limits ---
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)

    # --- panel letter / annotation ---
    if letter is not None:
        x_pos = 0.01  # starting x position
        y_pos = 0.95
        if isinstance(letter, str):
            ax.text(
                x_pos,
                y_pos,
                letter,
                transform=ax.transAxes,
                fontsize=fontsize,
                fontweight=fontweight,
                verticalalignment="top",
            )
        elif isinstance(letter, list):
            for txt, color in letter:
                ax.text(
                    x_pos,
                    y_pos,
                    txt,
                    transform=ax.transAxes,
                    fontsize=fontsize,
                    fontweight=fontweight,
                    verticalalignment="top",
                    color=color,
                )
                # increment x_pos roughly (you can adjust)
                x_pos += 0.01 + 0.015 * len(txt)  # rough spacing

    # --- identity line (y = x) ---
    if identity_line and xlim is not None and ylim is not None:
        lo = min(xlim[0], ylim[0])
        hi = max(xlim[1], ylim[1])
        ax.plot([lo, hi], [lo, hi], color="k", lw=1.5)


def sync_marginal_y_axes(marg_axes):
    """Synchronise the Y-axis of all marginal histograms for honest visual comparison."""
    max_y = 0
    for ax in marg_axes:
        ylim = ax.get_ylim()
        if ylim[1] > max_y:
            max_y = ylim[1]

    for ax in marg_axes:
        ax.set_ylim(0, max_y)
        # Reduce tick density to avoid crowding
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune='both'))


def kl_divergence(P, Q, eps=1e-12):
    """
    Compute the KL divergence D(P || Q) for discrete probability distributions.

    Parameters:
        P (list or np.array): True distribution
        Q (list or np.array): Approximate distribution
        eps (float): Small constant to avoid log(0)

    Returns:
        float: KL divergence value
    """
    P = np.asarray(P, dtype=np.float64) + eps
    Q = np.asarray(Q, dtype=np.float64) + eps
    return np.sum(P * np.log(P / Q))


def kge2012_metric(x, y):
    """
    Calculate Kling-Gupta Efficiency (2012 version).
    x: reference, y: model
    """
    if len(x) < 2:
        return np.nan

    # Pearson Correlation
    r = np.corrcoef(x, y)[0, 1]

    # Bias ratio (beta)
    beta = np.mean(y) / np.mean(x)

    # Variability ratio (gamma) - This is the 2012 specific change
    # It uses the coefficient of variation ratio
    cv_y = np.std(y) / np.mean(y)
    cv_x = np.std(x) / np.mean(x)
    gamma = cv_y / cv_x

    kge = 1 - np.sqrt((r - 1)**2 + (beta - 1)**2 + (gamma - 1)**2)
    return kge
