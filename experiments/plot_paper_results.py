#!/usr/bin/env python3
"""Paper figures from the tables in ``results/paper_res``.

``regret_summary_T<T>.png`` (one per temperature)
    Three rows, one column per task, all with one shared legend (colour is the
    rollout model, marker shape the hand accuracy):

    * row 1, regret against the rollout contact model, with its 95% interval;
    * row 2, success rate (95% Wilson interval) against regret;
    * row 3, regret against the geometry (hand accuracy, object accuracy).

    Regret is free energy on the eval model (M5); lower is better. It is scored
    at each cell's own temperature, so each temperature gets its own figure.

``regret_vs_temp.png``
    Regret against temperature (log axis): one panel per task, one line per
    model and hand accuracy. Regret is scored at each cell's own temperature,
    so the lines show how each model's regret moves with temperature, not which
    temperature is best.

``period_sweep_heatmaps.png``
    The sync and async period sweeps as heat maps, drawn the way
    ``experiments/plot_period_sweep.py --heatmap`` draws them (the origin of
    ``cl_period_onM5_T0.1_meancost_heat_whole.png``): control frequency across
    (with its period in ms underneath), planning horizon in seconds up (log),
    each cell coloured by the whole-trajectory cost, and a red dotted Pareto
    frontier. The frontier is the real-time limit: in each column, the cells
    below it have a mean plan time within the control period. Two columns (sync
    left, async right), one row per rollout model. The cells carry no printed
    numbers. Each column's top edge is at one flat line, and the colour scale runs
    to the 95th percentile, with larger outliers drawn in the top colour. M5 is
    the eval model; the five models both sweeps share are the rows.

    The whole-trajectory cost is ``running * 15/16 + terminal / 16``, as in
    plot_period_sweep.py (the sweep's window at 64 ms is 16 steps). It is
    linear, so applying it to the table means gives the mean of the metric.
    Plan times are ``solo_plan_ms`` for sync and ``plan_ms`` for async.

Usage:
    python experiments/plot_paper_results.py \
        --input results/paper_res --out results/paper_res/plots
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

#: Display name of each contact model, by its canonical M-name.
MODEL_NAMES = {
    "M1": "Stiff pyramidal",
    "M2": "Soft pyramidal",
    "M3": "ComFree",
    "M4": "XPBD",
    "M5": "Kamino (NCP)",
    "M6": "ComFree-Sim",
}
#: Models in the period sweeps: the five both sweeps share (M5 is the eval model).
SWEEP_MODELS = ["M1", "M2", "M3", "M4", "M6"]
TASK_NAMES = {"cube_reorient": "Cube", "ball_reorient": "Ball", "duck_reorient": "Duck"}
TEMP_ORDER = [0.5, 0.1, 0.02]
ACC_ORDER = ["low", "med", "high"]
ACC_MARKERS = {"low": "^", "med": "s", "high": "o"}
MODEL_COLORS = {"M1": "#2a78d6", "M2": "#eb6834", "M3": "#1baf7a", "M4": "#eda100", "M5": "#4a3aa7", "M6": "#e87ba4"}
ACC_OFFSETS = {"low": -0.2, "med": 0.0, "high": 0.2}

#: The whole-trajectory metric's terminal weight: the sweep's window at 64 ms, round(1000 / 64).
W64 = 16
#: Heat map horizon axis (s), log, as plot_period_sweep.py.
H_LIM = (0.0075, 1.75)
HORIZON_TICKS = [0.016, 0.032, 0.064, 0.128, 0.256, 0.384, 0.768, 1.28]
#: Pareto frontier colour, apart from the blue ramp.
FRONTIER = "#e03131"
#: Sequential cost ramp, low cost light -> high cost dark, as plot_period_sweep.py.
COST_CMAP = mcolors.LinearSegmentedColormap.from_list(
    "cost", ["#e3eefc", "#86b6ef", "#2b79d7", "#114383", "#0a2447"])
REGRET_YLABEL = "Regret  F_A(U_used) − F_A(U_zero-gap)"


def modelName(m: str) -> str:
    return MODEL_NAMES.get(m, m)


def styleAxes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def sharedLegend(ax, models):
    """The legend for a summary figure, drawn inside ``ax``: the models by colour, the hand accuracies by marker."""
    handles = [Line2D([], [], linestyle="", marker="o", markersize=7, color=MODEL_COLORS[m],
                      label=f"{m} {modelName(m)}") for m in models]
    handles += [Line2D([], [], linestyle="", marker=ACC_MARKERS[a], markersize=7, color="#555555",
                       label=f"hand acc {a}") for a in ACC_ORDER]
    ax.legend(handles=handles, loc="lower left", frameon=True, fontsize=8, framealpha=0.95, edgecolor="#cccccc")


def drawRegretByModel(ax, sub, task, models):
    """Regret against the rollout model: a dot per hand accuracy at each model, with its 95% interval."""
    styleAxes(ax)
    for acc in ACC_ORDER:
        sel = sub[(sub["task"] == task) & (sub["hand_acc"] == acc)].set_index("rollout_model").reindex(models)
        for k, m in enumerate(models):
            mean = float(sel.loc[m, "regret_mean"])
            lo = float(sel.loc[m, "regret_mean_lo"])
            hi = float(sel.loc[m, "regret_mean_hi"])
            if np.isnan(mean):
                continue
            ax.errorbar(k + ACC_OFFSETS[acc], mean, yerr=[[mean - lo], [hi - mean]],
                        fmt=ACC_MARKERS[acc], color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], markersize=6,
                        elinewidth=1.2, capsize=3, linestyle="none")
    for k in range(len(models) - 1):
        ax.axvline(k + 0.5, color="#999999", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{m}\n" + modelName(m).replace(" ", "\n") for m in models], fontsize=8)
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylabel(REGRET_YLABEL)


def drawSRByModel(ax, sub, task, models):
    """Success rate against the rollout model: a dot per hand accuracy at each model, with its 95% Wilson interval."""
    styleAxes(ax)
    for acc in ACC_ORDER:
        sel = sub[(sub["task"] == task) & (sub["hand_acc"] == acc)].set_index("rollout_model").reindex(models)
        for k, m in enumerate(models):
            sr = float(sel.loc[m, "success_rate"])
            lo = float(sel.loc[m, "success_rate_lo"])
            hi = float(sel.loc[m, "success_rate_hi"])
            if np.isnan(sr):
                continue
            ax.errorbar(k + ACC_OFFSETS[acc], sr, yerr=[[sr - lo], [hi - sr]],
                        fmt=ACC_MARKERS[acc], color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], markersize=6,
                        elinewidth=1.2, capsize=3, linestyle="none")
    for k in range(len(models) - 1):
        ax.axvline(k + 0.5, color="#999999", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{m}\n" + modelName(m).replace(" ", "\n") for m in models], fontsize=8)
    ax.set_xlim(-0.6, len(models) - 0.4)
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Success rate (95% Wilson CI)")


def drawSRvsRegret(ax, sub, task):
    """Success rate against regret: a point per cell, with its regret and success-rate intervals."""
    styleAxes(ax)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    for _, r in sub[sub["task"] == task].iterrows():
        m, acc = r["rollout_model"], r["hand_acc"]
        if acc not in ACC_MARKERS or m not in MODEL_COLORS:
            continue
        x, y = float(r["regret_mean"]), float(r["success_rate"])
        ax.errorbar(x, y, xerr=[[x - float(r["regret_mean_lo"])], [float(r["regret_mean_hi"]) - x]],
                    yerr=[[y - float(r["success_rate_lo"])], [float(r["success_rate_hi"]) - y]],
                    fmt=ACC_MARKERS[acc], color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], markersize=6,
                    elinewidth=1, capsize=2, linestyle="none", alpha=0.9)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(REGRET_YLABEL)
    ax.set_ylabel("Success rate (95% Wilson CI)")


def drawRegretByGeometry(ax, sub, task, models):
    """Regret against the geometry (hand accuracy, object accuracy): each geometry a tick, a dot per model."""
    styleAxes(ax)
    in_task = sub[sub["task"] == task]
    pairs = in_task[["hand_acc", "obj_acc"]].drop_duplicates()
    order = {a: i for i, a in enumerate(ACC_ORDER)}
    geoms = sorted(pairs.itertuples(index=False, name=None), key=lambda p: (order[p[0]], str(p[1])))
    width = 0.8 / len(models)
    for g, (acc, obj) in enumerate(geoms):
        rows = in_task[(in_task["hand_acc"] == acc) & (in_task["obj_acc"] == obj)] \
            .set_index("rollout_model").reindex(models)
        for k, m in enumerate(models):
            mean = float(rows.loc[m, "regret_mean"])
            lo = float(rows.loc[m, "regret_mean_lo"])
            hi = float(rows.loc[m, "regret_mean_hi"])
            if np.isnan(mean):
                continue
            x = g + (k - (len(models) - 1) / 2) * width
            ax.errorbar(x, mean, yerr=[[mean - lo], [hi - mean]], fmt=ACC_MARKERS[acc], color=MODEL_COLORS[m],
                        ecolor=MODEL_COLORS[m], markersize=6, elinewidth=1.2, capsize=3, linestyle="none")
    for g in range(len(geoms) - 1):
        ax.axvline(g + 0.5, color="#999999", linestyle=":", linewidth=1)
    ax.set_xticks(range(len(geoms)))
    ax.set_xticklabels([f"hand {a}\nobj {o}" for a, o in geoms], fontsize=8)
    ax.set_xlim(-0.6, len(geoms) - 0.4)
    ax.set_xlabel("Geometry (hand accuracy, object accuracy)")
    ax.set_ylabel(REGRET_YLABEL)


def plotRegretSummary(cells: pd.DataFrame, temp: float, out_dir: Path):
    """One figure for one temperature: rows regret-by-model, success-rate-vs-regret and regret-by-geometry;
    columns the tasks; one shared legend."""
    sub = cells[cells["temperature"] == temp]
    models = [m for m in MODEL_NAMES if m in set(sub["rollout_model"])]
    tasks = [t for t in TASK_NAMES if t in set(sub["task"])]

    # Rows are the tasks; columns are regret and success rate against the rollout model.
    fig, axes = plt.subplots(len(tasks), 2, figsize=(10.0, 3.9 * len(tasks)), squeeze=False)
    for j, task in enumerate(tasks):
        drawSRByModel(axes[j, 0], sub, task, models)
        drawRegretByModel(axes[j, 1], sub, task, models)
        name = TASK_NAMES.get(task, task)
        axes[j, 0].set_title(f"{name}: success rate   T = {temp:g}", fontsize=11, fontweight="bold")
        axes[j, 1].set_title(f"{name}: regret   T = {temp:g}", fontsize=11, fontweight="bold")
    sharedLegend(axes[0, 0], models)           # the cube success-rate panel
    fig.suptitle(f"Regret and success rate by rollout model at T = {temp:g}", fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out_dir / f"regret_summary_T{temp:g}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plotHighGeometrySR(cells: pd.DataFrame, out_dir: Path):
    """Success rate of each model at the high geometry (hand and object accuracy both high), as bars.

    One panel per temperature; within a panel the bars are grouped by task and coloured by model, as in
    the regret plots. Error bars are the 95% Wilson interval.
    """
    high = cells[(cells["hand_acc"] == "high") & (cells["obj_acc"] == "high")]
    temps = [t for t in [0.1] if t in set(high["temperature"])]
    models = [m for m in MODEL_NAMES if m in set(high["rollout_model"])]
    tasks = [t for t in TASK_NAMES if t in set(high["task"])]
    x = np.arange(len(tasks)) * 1.3          # groups spaced apart
    width = 0.62 / len(models)               # the bars of one group, with gaps between them

    fig, axes = plt.subplots(1, len(temps), figsize=(7.6, 4.8), sharey=True, squeeze=False)
    for j, temp in enumerate(temps):
        ax = axes[0, j]
        styleAxes(ax)
        sub = high[high["temperature"] == temp]
        for k, m in enumerate(models):
            rows = sub[sub["rollout_model"] == m].set_index("task").reindex(tasks)
            sr = rows["success_rate"].to_numpy(float)
            lo = rows["success_rate_lo"].to_numpy(float)
            hi = rows["success_rate_hi"].to_numpy(float)
            xs = x + (k - (len(models) - 1) / 2) * width
            ax.bar(xs, sr, width * 0.85, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.6, zorder=3)
            ax.errorbar(xs, sr, yerr=np.vstack([sr - lo, hi - sr]), fmt="none", ecolor="#444444",
                        elinewidth=0.9, capsize=2.5, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_NAMES[t] for t in tasks], fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.tick_params(axis="x", length=0)
        if j == 0:
            ax.set_ylabel("Success rate (95% Wilson CI)")
    handles = [Line2D([], [], linestyle="", marker="s", markersize=8, color=MODEL_COLORS[m],
                      label=f"{m} {modelName(m)}") for m in models]
    fig.legend(handles=handles, loc="center left", frameon=False, fontsize=9, bbox_to_anchor=(0.935, 0.5))
    fig.suptitle("Success rate at the high geometry (hand high, object high), T = 0.1", fontsize=13, x=0.02,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 0.92, 0.95))
    path = out_dir / "sr_high_geometry.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plotSourceSR(cells: pd.DataFrame, temp: float, out_dir: Path):
    """Success rate of each model and geometry, with the three evaluations of each pair: the rollout
    simulator, the eval simulator (M5), and hardware. The tables hold only the eval simulator so far, so
    the rollout and hardware slots are reserved and empty. Columns: MPC (sync data) and RL (no results yet).
    Rows: the objects."""
    sub = cells[cells["temperature"] == temp]
    models = [m for m in MODEL_NAMES if m in set(sub["rollout_model"])]
    tasks = [t for t in TASK_NAMES if t in set(sub["task"])]
    span = 0.28                                       # spacing of the geometries within a model
    fig, axes = plt.subplots(len(tasks), 2, figsize=(10.5, 3.7 * len(tasks)), squeeze=False)
    for j, task in enumerate(tasks):
        mpc, rl = axes[j, 0], axes[j, 1]
        styleAxes(mpc)
        in_task = sub[sub["task"] == task]
        ticks, labels = [], []
        for mi, m in enumerate(models):
            for gi, acc in enumerate(ACC_ORDER):
                x = mi + (gi - 1) * span
                ticks.append(x)
                labels.append(acc)
                row = in_task[(in_task["rollout_model"] == m) & (in_task["hand_acc"] == acc)]
                if row.empty:
                    continue
                r = row.iloc[0]
                sr, lo, hi = float(r["success_rate"]), float(r["success_rate_lo"]), float(r["success_rate_hi"])
                # eval simulator: a filled point with its 95% Wilson interval
                mpc.errorbar(x, sr, yerr=[[sr - lo], [hi - sr]], fmt="o", color=MODEL_COLORS[m],
                             ecolor=MODEL_COLORS[m], markersize=6, elinewidth=1.2, capsize=2.5,
                             linestyle="none", zorder=3)
            mpc.text(mi, -0.12, modelName(m), transform=mpc.get_xaxis_transform(), ha="center", va="top",
                     fontsize=7)
        mpc.set_xticks(ticks)
        mpc.set_xticklabels(labels, fontsize=6)
        mpc.tick_params(axis="x", pad=2)
        mpc.set_xlim(-0.6, len(models) - 0.4)
        mpc.set_ylim(-0.02, 1.02)
        mpc.set_ylabel(f"{TASK_NAMES.get(task, task)}\nsuccess rate (95% Wilson CI)")
        if j == 0:
            mpc.set_title(f"MPC, sync data   T = {temp:g}", fontsize=11, fontweight="bold")
            handles = [Line2D([], [], linestyle="", marker="o", markersize=6, color="#333333",
                              label="eval sim (M5)"),
                       Line2D([], [], linestyle="", marker="s", markersize=6, markerfacecolor="white",
                              markeredgecolor="#999999", label="rollout sim (no data yet)"),
                       Line2D([], [], linestyle="", marker="D", markersize=6, markerfacecolor="white",
                              markeredgecolor="#999999", label="hardware (no data yet)")]
            mpc.legend(handles=handles, loc="lower left", frameon=True, fontsize=7, framealpha=0.95,
                       edgecolor="#cccccc")
        rl.set_xticks([])
        rl.set_yticks([])
        for side in ("top", "right", "bottom", "left"):
            rl.spines[side].set_visible(False)
        rl.text(0.5, 0.5, "RL: no results yet", transform=rl.transAxes, ha="center", va="center",
                color="#888888", fontsize=10)
        if j == 0:
            rl.set_title(f"RL   T = {temp:g}", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    path = out_dir / f"sr_sources_T{temp:g}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def plotRegretByTemp(cells: pd.DataFrame, out_dir: Path):
    """Regret against temperature (log axis): one panel per task, one line per model and hand accuracy.

    Regret is scored at each cell's own temperature, so the lines compare how each model's regret
    moves as the temperature changes, not which temperature is best.
    """
    temps = sorted(t for t in TEMP_ORDER if t in set(cells["temperature"]))
    models = [m for m in MODEL_NAMES if m in set(cells["rollout_model"])]
    tasks = [t for t in TASK_NAMES if t in set(cells["task"])]

    fig, axes = plt.subplots(1, len(tasks), figsize=(5.0 * len(tasks), 4.8), sharey=False, squeeze=False)
    for j, task in enumerate(tasks):
        ax = axes[0, j]
        styleAxes(ax)
        for m in models:
            for acc in ACC_ORDER:
                sel = (cells[(cells["task"] == task) & (cells["rollout_model"] == m) & (cells["hand_acc"] == acc)]
                       .set_index("temperature").reindex(temps))
                mean = sel["regret_mean"].to_numpy(float)
                lo = sel["regret_mean_lo"].to_numpy(float)
                hi = sel["regret_mean_hi"].to_numpy(float)
                ax.errorbar(temps, mean, yerr=np.vstack([mean - lo, hi - mean]), fmt=ACC_MARKERS[acc] + "-",
                            color=MODEL_COLORS[m], ecolor=MODEL_COLORS[m], markersize=5, linewidth=1.2,
                            elinewidth=1, capsize=2, alpha=0.9)
        ax.set_xscale("log")
        ax.set_xticks(temps)
        ax.set_xticklabels([f"{t:g}" for t in temps])
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.set_xlabel("Temperature T")
        ax.set_title(f"{TASK_NAMES.get(task, task)}", fontsize=11, fontweight="bold")
        ax.set_ylabel(REGRET_YLABEL)
    handles = [Line2D([], [], linestyle="", marker=ACC_MARKERS[a], markersize=7, color="#555555",
                      label=f"hand acc {a}") for a in ACC_ORDER]
    handles += [Line2D([], [], linestyle="-", color=MODEL_COLORS[m], label=f"{m} {modelName(m)}") for m in models]
    fig.legend(handles=handles, loc="center left", frameon=False, fontsize=9, bbox_to_anchor=(0.935, 0.5))
    fig.tight_layout(rect=(0, 0, 0.92, 1))
    path = out_dir / "regret_vs_temp.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def wholeCost(df: pd.DataFrame) -> pd.Series:
    """Whole-trajectory cost per run: running time-average * (W64 - 1)/W64 + terminal / W64."""
    return df["running_mean"] * (W64 - 1) / W64 + df["terminal_mean"] / W64


def planMs(df: pd.DataFrame, mode: str) -> pd.Series:
    """Mean plan time (ms) per run: solo for sync, the run's own for async."""
    return df["solo_plan_ms"] if mode == "sync" else df["plan_ms"]


def realTime(ok: np.ndarray) -> int:
    """How many horizons, from the shortest, are real-time before the first that is not."""
    return len(ok) if ok.all() else int(np.argmin(ok))


def cellEdges(hs: np.ndarray, top=None) -> np.ndarray:
    """Horizon edges of one period's column on the log axis: halfway between horizons.

    ``top`` (if given) replaces the column's upper edge, so every column can end at one flat line.
    """
    lh = np.log(hs)
    mid = (lh[1:] + lh[:-1]) / 2
    e = np.exp(np.r_[2 * lh[0] - mid[0], mid, 2 * lh[-1] - mid[-1]])
    if top is not None:
        e[-1] = top
    return e


def plotHeatPanel(ax, df: pd.DataFrame, mode: str, norm, cols, top: float):
    """One model's sweep: a column per control period (rising frequency to the right), its horizons
    on the log axis, and the real-time Pareto frontier. Cells have no printed values. Every column's
    top edge is at ``top``, so the panel's top is flat."""
    fx, fy = [], []
    for j, period in enumerate(cols):
        run = df[df["control_dt_ms"] == period].sort_values("horizon_s")
        if run.empty:
            if fx and fx[-1] is not np.nan:
                fx, fy = fx + [np.nan], fy + [np.nan]
            continue
        hs = run["horizon_s"].to_numpy(float)
        y = wholeCost(run).to_numpy(float)
        ok = (planMs(run, mode).to_numpy(float) <= period)           # NaN plan times count as not real-time
        e = cellEdges(hs, top)
        ax.pcolormesh([j - 0.5, j + 0.5], e, y[:, None], cmap=COST_CMAP, norm=norm, edgecolors="face",
                      linewidth=0.3)
        if fx and not np.isnan(fx[-1]) and fx[-1] != j - 0.5:
            fx, fy = fx + [np.nan], fy + [np.nan]
        fx += [j - 0.5, j + 0.5]
        fy += [e[realTime(ok)]] * 2
    ax.plot(fx, fy, color=FRONTIER, lw=2.4, ls=(0, (0.1, 1.6)), dash_capstyle="round", zorder=5)
    ax.set_yscale("log")
    ax.set_ylim(H_LIM[0], top)
    ax.set_yticks(HORIZON_TICKS)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{1e3 / p:.3g}\n{p:.0f}" for p in cols], fontsize=6.5)
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def plotSweeps(sync: pd.DataFrame, asyn: pd.DataFrame, out_dir: Path):
    """Two columns (sync, async) by one row per rollout model, one shared colour scale."""
    models = [m for m in SWEEP_MODELS if m in set(sync["model"]) and m in set(asyn["model"])]
    cols = sorted(set(sync["control_dt_ms"]) | set(asyn["control_dt_ms"]), reverse=True)  # high Hz on the right
    both = pd.concat([sync, asyn])
    vals = wholeCost(both).to_numpy(float)
    # The colour scale runs to the 95th percentile; larger outliers are drawn in the top colour.
    norm = mcolors.Normalize(np.nanmin(vals), np.nanpercentile(vals, 95), clip=True)
    # One flat top for every panel: the highest horizon edge over all runs.
    top = max(cellEdges(g.sort_values("horizon_s")["horizon_s"].to_numpy(float))[-1]
              for t in (sync, asyn) for _, g in t.groupby(["model", "control_dt_ms"]))

    fig, axes = plt.subplots(len(models), 2, figsize=(11, 3.4 * len(models) + 0.8), sharex=True, sharey=True,
                             squeeze=False)
    for i, model in enumerate(models):
        for j, (label, table, mode) in enumerate([("Sync", sync, "sync"), ("Async", asyn, "async")]):
            ax = axes[i, j]
            plotHeatPanel(ax, table[table["model"] == model], mode, norm, cols, top)
            if j == 0:
                ax.set_ylabel(f"{model}  {modelName(model)}\nPlanning horizon  [s]", fontsize=9)
                ax.yaxis.set_tick_params(labelleft=True)
            if i == 0:
                ax.set_title(label, fontsize=11, loc="left")
            if i == len(models) - 1:
                ax.set_xlabel("Control frequency  [Hz]  (period [ms])", fontsize=8)
            else:
                ax.xaxis.set_tick_params(labelbottom=False)

    fig.subplots_adjust(left=0.12, right=0.97, top=0.85, bottom=0.04, hspace=0.1, wspace=0.05)
    # The colour bar runs across the top of the panels, its label above it.
    cax = fig.add_axes([0.12, 0.885, 0.85, 0.016])
    cb = fig.colorbar(cm.ScalarMappable(norm, COST_CMAP), cax=cax, orientation="horizontal")
    cb.set_label("Whole-trajectory cost  [cost per step]", fontsize=9)
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cb.outline.set_visible(False)
    fig.legend([Line2D([], [], color=FRONTIER, lw=2.4, ls=(0, (0.1, 1.6)), dash_capstyle="round")],
               ["Pareto frontier (real-time limit): cells below have mean plan time ≤ control period"],
               frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 0.945))
    fig.text(0.5, 0.995, "Regret Heatmap", ha="center", va="top", fontsize=14, fontweight="bold")
    path = out_dir / "period_sweep_heatmaps.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"wrote {path}")


#: Where the leap scene XMLs live (the hand and object scenes include the default ground).
SCENE_DIR = Path(__file__).resolve().parents[1] / "scenes" / "leap"
#: Pixels per side of each rendered image.
RENDER_PX = 600
#: Geom group the hidden parts are moved to; the render's option turns this group off.
HIDDEN_GROUP = 5
#: Geom group of the contact (collision) geoms in the leap scenes; visuals are group 1.
COLLISION_GROUP = 3


def _isUnder(model, body: int, root: int) -> bool:
    """True if ``body`` is ``root`` or one of its descendants."""
    while body != 0:
        if body == root:
            return True
        body = model.body_parentid[body]
    return body == root


def _standUpright(model, data):
    """Turn the hand, which is fixed to the world with the palm as its root, so its fingers point up
    (+z), then lift it so its lowest geom sits just above the ground."""
    import mujoco

    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    align = np.array([np.sqrt(0.5), 0.0, -np.sqrt(0.5), 0.0])     # a turn about y that takes +x to +z
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, align, model.body_quat[palm])
    model.body_quat[palm] = quat
    mujoco.mj_forward(model, data)
    hand_geoms = [g for g in range(model.ngeom) if _isUnder(model, model.geom_bodyid[g], palm)]
    lowest = min(data.geom_xpos[g][2] - model.geom_rbound[g] for g in hand_geoms)
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    model.body_pos[palm, 2] += (data.geom_xpos[floor][2] + 0.01) - lowest


def renderScene(xml: str, show: str, centre: str, distance: float, azimuth: float, elevation: float,
                lift: float = 0.0, collision_only: bool = False) -> np.ndarray:
    """One MuJoCo render of a leap scene: ``show`` is "hand" (hide the object and goal) or "object" (hide
    the hand and goal). The ground is kept. With ``collision_only``, only the contact geoms (group 3) are
    shown. Returns an RGB image."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(SCENE_DIR / xml))
    data = mujoco.MjData(model)
    obj = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "obj")
    goal = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goal")
    for g in range(model.ngeom):
        b = model.geom_bodyid[g]
        if b == 0:                                  # the world's geoms: the ground
            continue
        under_obj = obj >= 0 and _isUnder(model, b, obj)
        under_goal = goal >= 0 and _isUnder(model, b, goal)
        hide = (not under_obj) if show == "object" else (under_obj or under_goal)
        if collision_only and model.geom_group[g] != COLLISION_GROUP:
            hide = True
        if hide:
            model.geom_group[g] = HIDDEN_GROUP
    if show == "object" and collision_only:
        # the collision spheres drawn solid rather than see-through
        for g in range(model.ngeom):
            if model.geom_group[g] == COLLISION_GROUP and _isUnder(model, model.geom_bodyid[g], obj):
                model.geom_rgba[g, 3] = 1.0
    if show == "hand":
        _standUpright(model, data)
    mujoco.mj_forward(model, data)

    target = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, centre)].copy()
    target[2] += lift
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = target
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    opt = mujoco.MjvOption()                     # MuJoCo's default hides the collision group
    opt.geomgroup[HIDDEN_GROUP] = 0
    opt.geomgroup[COLLISION_GROUP] = 1 if collision_only else 0
    opt.sitegroup[:] = 0                         # the goal marker and other sites are not drawn
    renderer = mujoco.Renderer(model, height=RENDER_PX, width=RENDER_PX)
    renderer.update_scene(data, camera=cam, scene_option=opt)
    img = renderer.render().copy()
    renderer.close()
    return img


def plotSceneSummary(out_dir: Path):
    """A small figure of the study's hands and objects, lettered (a)-(i): the eval hand, then the high,
    medium and low accuracy hands along the top row; the cube, ball and duck (high, medium and low
    accuracy) along the bottom row."""
    try:
        import mujoco  # noqa: F401
    except ImportError:
        print("skipping scene figure: mujoco is not installed in this Python")
        return

    # (name, scene, collision only): the lower-accuracy hands and objects show their collision geometry.
    hands = [
        ("eval hand", "env_leap_eval_cube.xml", False),
        ("high hand", "env_leap_rollout_cube_high_high.xml", False),
        ("med hand", "env_leap_rollout_cube_med_high.xml", True),
        ("low hand", "env_leap_rollout_cube_low_high.xml", True),
    ]
    objects = [
        ("cube", "env_leap_rollout_cube_high_high.xml", False),
        ("ball", "env_leap_rollout_ball_high_high.xml", False),
        ("duck high", "env_leap_rollout_duck_high_high.xml", False),
        ("duck med", "env_leap_rollout_duck_med_foam16a.xml", True),
        ("duck low", "env_leap_rollout_duck_low_foam4.xml", True),
    ]
    # The renders are square, so the figure is short to fit them at 3 in wide with little space between.
    # 20 columns: each hand spans 5 of them and each object 4, so the four hands fill the top row's width.
    fig = plt.figure(figsize=(3.0, 1.45))
    gs = fig.add_gridspec(2, 20, height_ratios=[0.75, 0.6], hspace=0.03, wspace=0.05,
                          left=0.0, right=1.0, top=1.0, bottom=0.0)
    letters = iter("abcdefghi")
    for c, (_, xml, coll) in enumerate(hands):
        img = renderScene(xml, "hand", "palm", distance=0.42, azimuth=0, elevation=-5, lift=0.03,
                          collision_only=coll)
        ax = fig.add_subplot(gs[0, 5 * c:5 * c + 5])
        ax.imshow(img)
        ax.set_axis_off()
        ax.text(0.04, 0.96, f"({next(letters)})", transform=ax.transAxes, ha="left", va="top", fontsize=7,
                color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.5))
    for c, (name, xml, coll) in enumerate(objects):
        if "duck" in name:       # the duck from the side
            img = renderScene(xml, "object", "obj", distance=0.22, azimuth=90, elevation=-5, collision_only=coll)
        else:
            img = renderScene(xml, "object", "obj", distance=0.24, azimuth=150, elevation=-30, collision_only=coll)
        ax = fig.add_subplot(gs[1, 4 * c:4 * c + 4])
        ax.imshow(img)
        ax.set_axis_off()
        ax.text(0.04, 0.96, f"({next(letters)})", transform=ax.transAxes, ha="left", va="top", fontsize=7,
                color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="black", ec="none", alpha=0.5))
    path = out_dir / "scene_renders.png"
    fig.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {path}")


#: The two contact parameters each model swept, as (x column, y column, x label, y label). The ``p_``
#: columns are the rollout model's; the ``m_`` columns move with them one for one, so they are not plotted.
CONTACT_SWEEP = {
    "M2": ("p_solref_timeconst", "p_solref_dampratio", "Solref time constant", "Solref damping ratio"),
    "M3": ("p_stiffness", "p_damping", "Stiffness", "Damping"),
    "M4": ("p_relaxation", "p_contact_compliance", "Relaxation", "Contact compliance"),
    "M6": ("p_alpha", "p_gamma", "Alpha", "Gamma"),
}


def plotContactSweep(sweep: pd.DataFrame, out_dir: Path, task: str = "cube_reorient"):
    """Regret over each model's contact parameter grid (M2, M3, M4, M6), one panel per model in a 2 x 2
    grid, sharing one colour bar. The star marks the nominal setting."""
    sub = sweep[(sweep["sweep_status"] == "done") & (sweep["task"] == task)
                & (sweep["rollout_model"].isin(CONTACT_SWEEP))]
    norm = mcolors.Normalize(sub["regret_mean"].min(), sub["regret_mean"].max())
    cmap = COST_CMAP                  # the same palette as the period-sweep heat maps

    fig, axes = plt.subplots(2, 2, figsize=(8.0, 7.2), squeeze=False)
    for ax, m in zip(axes.ravel(), CONTACT_SWEEP):
        x_col, y_col, x_label, y_label = CONTACT_SWEEP[m]
        g = sub[sub["rollout_model"] == m]
        xs = np.sort(g[x_col].unique())
        ys = np.sort(g[y_col].unique())
        xi = {v: k for k, v in enumerate(xs)}
        yi = {v: k for k, v in enumerate(ys)}
        Z = np.full((len(ys), len(xs)), np.nan)
        for _, r in g.iterrows():
            Z[yi[r[y_col]], xi[r[x_col]]] = r["regret_mean"]
        ax.pcolormesh(np.arange(len(xs) + 1) - 0.5, np.arange(len(ys) + 1) - 0.5, np.ma.masked_invalid(Z),
                      cmap=cmap, norm=norm, shading="flat")
        nominal = g[g["is_nominal"] == True]               # noqa: E712 (the column is boolean)
        for _, r in nominal.iterrows():
            ax.scatter(xi[r[x_col]], yi[r[y_col]], marker="*", s=130, facecolor="white", edgecolor="black",
                       linewidth=0.8, zorder=5)
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels([f"{v:.2g}" for v in xs], rotation=45, fontsize=6)
        ax.set_yticks(range(len(ys)))
        ax.set_yticklabels([f"{v:.2g}" for v in ys], fontsize=6)
        ax.set_xlim(-0.5, len(xs) - 0.5)
        ax.set_ylim(-0.5, len(ys) - 0.5)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.set_title(f"{MODEL_NAMES[m]} ({m})", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.1, right=0.86, top=0.92, bottom=0.12, hspace=0.55, wspace=0.4)
    cax = fig.add_axes([0.9, 0.2, 0.022, 0.6])
    cb = fig.colorbar(cm.ScalarMappable(norm, cmap), cax=cax)
    cb.set_label("Regret  F_A(U_used) − F_A(U_zero-gap)", fontsize=9)
    cb.outline.set_visible(False)
    fig.suptitle(f"Contact parameter sweep: regret ({TASK_NAMES.get(task, task)}, T = 0.1); "
                 "★ = nominal setting", fontsize=12, x=0.02, ha="left")
    path = out_dir / "contact_param_sweep.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def realTimeArea(df: pd.DataFrame, mode: str) -> float:
    """Area under a model's real-time limit: the longest real-time horizon (s) in each control period,
    integrated over control frequency (Hz) by the trapezoid rule. Units are Hz * s."""
    freqs, limits = [], []
    for period in sorted(df["control_dt_ms"].unique()):
        run = df[df["control_dt_ms"] == period].sort_values("horizon_s")
        ok = planMs(run, mode).to_numpy(float) <= period
        n = realTime(ok)
        freqs.append(1e3 / period)
        limits.append(run["horizon_s"].to_numpy(float)[n - 1] if n > 0 else 0.0)
    order = np.argsort(freqs)
    f = np.asarray(freqs)[order]
    h = np.asarray(limits)[order]
    return float(np.sum(np.diff(f) * (h[:-1] + h[1:]) / 2))


def plotAUCvsRegret(sync: pd.DataFrame, asyn: pd.DataFrame, out_dir: Path):
    """Each model at its async real-time area: the lowest whole-trajectory cost in the sync sweep (hollow
    point) and in the async sweep (filled point), joined by an arrow from sync to async. Both use the
    async area on x, so the arrow shows only the change in cost."""
    models = [m for m in SWEEP_MODELS if m in set(sync["model"]) and m in set(asyn["model"])]
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    styleAxes(ax)
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    for m in models:
        s, a = sync[sync["model"] == m], asyn[asyn["model"] == m]
        area = realTimeArea(a, "async")
        s_cost, a_cost = float(wholeCost(s).min()), float(wholeCost(a).min())
        ax.annotate("", xy=(area, a_cost), xytext=(area, s_cost),
                    arrowprops=dict(arrowstyle="-|>", color=MODEL_COLORS[m], lw=1.4, shrinkA=7, shrinkB=7),
                    zorder=2)
        ax.scatter(area, s_cost, s=90, facecolor="white", edgecolor=MODEL_COLORS[m], linewidth=1.8, zorder=3)
        ax.scatter(area, a_cost, s=90, color=MODEL_COLORS[m], edgecolor="white", linewidth=0.8, zorder=3,
                   label=f"{m} {modelName(m)}")
    ax.scatter([], [], s=90, facecolor="white", edgecolor="#555555", linewidth=1.8, label="sync")
    ax.scatter([], [], s=90, color="#555555", edgecolor="white", label="async")
    ax.set_xlabel("Async real-time area under the frontier  (Hz · s)")
    ax.set_ylabel("Lowest whole-trajectory cost  [cost per step]")
    ax.legend(frameon=False, fontsize=8, loc="best")
    ax.set_title("Async real-time area: sync to async cost", fontsize=11, fontweight="bold")
    fig.tight_layout()
    path = out_dir / "auc_vs_lowest_regret.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, default=Path("results/paper_res"), help="directory of the paper tables")
    p.add_argument("--out", type=Path, default=None, help="output directory (default: <input>/plots)")
    args = p.parse_args()

    out_dir = args.out or args.input / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = pd.read_csv(args.input / "final_results.csv")
    cells = cells[cells["analysis_status"] == "done"].dropna(subset=["regret_mean"])
    for temp in TEMP_ORDER:
        if temp in set(cells["temperature"]):
            plotRegretSummary(cells, temp, out_dir)
            plotSourceSR(cells, temp, out_dir)
    plotRegretByTemp(cells, out_dir)
    plotHighGeometrySR(cells, out_dir)
    plotSceneSummary(out_dir)
    sweep_path = args.input / "sweep_results.csv"
    if sweep_path.exists():
        plotContactSweep(pd.read_csv(sweep_path), out_dir)

    sync = pd.read_csv(args.input / "Sync_period_sweep_summary.csv")
    asyn = pd.read_csv(args.input / "Async_period_sweep_summary.csv")
    plotSweeps(sync, asyn, out_dir)
    plotAUCvsRegret(sync, asyn, out_dir)


if __name__ == "__main__":
    main()
