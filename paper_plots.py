"""Render paper experiment summaries from completed section rows."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

__all__ = ["configure_font", "confusion_rates", "render"]

_DATASETS = ("DGA-U", "DGA-P")
_METRICS = (("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))
_VARIANTS = ("baseline", "concentration", "composition", "no_mask", "no_gate", "full")
_CLASS_LABELS = ("ND", "PD", "D1", "D2", "T1", "T2", "T3")
_METHOD_LABELS = {
    "pl-knn-2005": "PL-KNN", "proden-2020": "PRODEN", "cavl-2021": "CAVL",
    "valen-2021": "VALEN", "pico-2022": "PiCO", "pop-2023": "POP",
    "crosel-2024": "CroSel", "cel-2025": "CEL", "vi-pll": "ViPLL",
}
_PALETTE = ("#4477AA", "#EE7733", "#228833", "#CC6677", "#66CCEE",
            "#AA3377", "#997700", "#882255", "#555555")
_METHOD_COLORS = dict(zip(_METHOD_LABELS, _PALETTE))
_MARKERS = ("o", "s", "^", "D", "v", "P", "X", "<", ">")


def configure_font() -> None:
    """Require Times New Roman and configure it for every figure."""
    family = "Times New Roman"
    try:
        font_manager.findfont(font_manager.FontProperties(family=[family]),
                              fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("Times New Roman is required for paper figures; install it before running.") from exc
    matplotlib.rcParams.update({
        "font.family": [family],
        "font.serif": [family],
        "text.usetex": False,
        "axes.formatter.use_mathtext": True,
        "mathtext.fontset": "custom",
        "mathtext.fallback": None,
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.cal": family,
        "mathtext.sf": family,
        "mathtext.tt": family,
    })


def _summary(rows, field):
    """Average rows within each seed, then summarize the independent seeds."""
    by_seed = defaultdict(list)
    for row in rows:
        value = row[field]
        if value is not None and math.isfinite(value):
            by_seed[row["seed"]].append(value)
    values = [mean(bucket) for bucket in by_seed.values()]
    return (mean(values) if values else None, stdev(values) if len(values) > 1 else None)


def _save(fig, path):
    try:
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


def _bars(ax, x, stats, color, label=None, width=0.34):
    bars = ax.bar(x, [avg if avg is not None else 0 for avg, _ in stats],
                  width, color=color, label=label, zorder=2)
    for pos, (avg, sd), bar in zip(x, stats, bars):
        if avg is None:
            bar.set_visible(False)
            ax.annotate("NA", (pos, 0), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9)
        elif sd is not None:
            ax.errorbar(pos, avg, yerr=sd, fmt="none", ecolor="#333333", capsize=3,
                        linewidth=1, zorder=3)


def _style(ax, ylabel):
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22, zorder=0)


def _quality(out, rows):
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["dataset"]].append(row)
    datasets = [name for name in _DATASETS if name in by_dataset]
    upll = by_dataset.get("DGA-U", [])
    by_class = defaultdict(list)
    for row in upll:
        for result in row.get("class_quality") or ():
            by_class[result["label"]].append({**result, "seed": row["seed"]})

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6), layout="constrained",
                             gridspec_kw={"width_ratios": (1, 1, 0.95)})
    fig.suptitle("Recovery quality and candidate-set size", fontsize=15, fontweight="bold")
    panels = (
        ("(a) Recovery rate", "RR (%)", "rr", "Fault class (DGA-U)", "#4477AA"),
        ("(b) Added-label precision", "ALP (%)", "precision", "Added label class (DGA-U)", "#398263"),
    )
    x = np.arange(len(_CLASS_LABELS))
    for ax, (title, unit, field, xlabel, color) in zip(axes, panels):
        stats = [(_summary(by_class[label], field)[0], None) for label in _CLASS_LABELS]
        _bars(ax, x, stats, color, width=0.68)
        overall, _ = _summary(upll, field)
        if overall is not None:
            ax.axhline(overall, color="#333333", linestyle="--", linewidth=1.1, zorder=3)
            ax.annotate(f"Overall: {overall:.2f}%", (0.98, overall),
                        xycoords=("axes fraction", "data"), xytext=(0, 4),
                        textcoords="offset points", ha="right", va="bottom", fontsize=9,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
        else:
            ax.text(0.98, 0.96, "Overall: NA", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
        ax.set(title=title, xlabel=xlabel, ylim=(0, 113), yticks=range(0, 101, 20))
        ax.set_xticks(x, _CLASS_LABELS)
        _style(ax, unit)

    ax = axes[2]
    x = np.arange(len(datasets))
    size_values = []
    for field, label, color, offset in (
        ("size_before", "Original", "#7B91A7", -0.19),
        ("size_after", "+DVCLR", "#E38A42", 0.19),
    ):
        stats = [(_summary(by_dataset[name], field)[0], None) for name in datasets]
        _bars(ax, x + offset, stats, color, label, width=0.36)
        for pos, (avg, _) in zip(x + offset, stats):
            if avg is not None:
                size_values.append(avg)
                ax.annotate(f"{avg:.2f}", (pos, avg), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=9)
    ax.set(title="(c) Candidate set size", xlabel="Dataset", ylim=(0, 1.33 * max(size_values, default=1)))
    ax.set_xticks(x, datasets)
    ax.set_xlim(-0.54, len(datasets) - 0.46)
    ax.legend(loc="upper center", fontsize=9, ncol=2, frameon=False)
    _style(ax, "Labels per sample")
    _save(fig, out / "figure3_recovery_quality.png")


def _table4(out, datasets, methods, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"], row["variant"], row["dataset"]].append(row)
    with (out / "table4.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "variant", *(f"{d}_{m}" for d in datasets for m, _ in _METRICS)])
        for method in methods:
            for variant in _VARIANTS:
                cells = []
                for dataset in datasets:
                    for metric, _ in _METRICS:
                        avg, sd = _summary(groups[method, variant, dataset], metric)
                        if avg is None:
                            cells.append("NA")
                        else:
                            spread = "NA" if sd is None else f"{sd:.2f}"
                            cells.append(f"{avg:.2f}±{spread}")
                writer.writerow([method, variant, *cells])


def confusion_rates(rows) -> tuple[np.ndarray, np.ndarray]:
    """Return 7×7 mean counts and row-normalized percentages for one evaluation group.

    All runs in a group use the same evaluation set, so normalizing the mean
    counts also gives the mean row-normalized percentages. Empty input gives
    two NaN matrices; a zero-support class has NaN percentages, not zero rates.
    """
    shape = (len(_CLASS_LABELS), len(_CLASS_LABELS))
    matrices = [np.asarray(row["confusion"], dtype=float) for row in rows]
    rates = np.full(shape, np.nan)
    if not matrices:
        return np.full(shape, np.nan), rates
    counts = np.mean(matrices, axis=0)
    totals = counts.sum(axis=1, keepdims=True)
    np.divide(100 * counts, totals, out=rates, where=totals > 0)
    return counts, rates


def _confusions(out, dataset, rows):
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.55), layout="constrained",
                             sharex=True, sharey=True)
    fig.suptitle(f"{dataset} / ViPLL — Mean row-normalized confusion matrices",
                 fontsize=15, fontweight="bold")
    cmap = plt.get_cmap("Blues").with_extremes(bad="#eeeeee")
    for index, (ax, value) in enumerate(zip(axes, (2, 3, 5, 10))):
        _, rates = confusion_rates(r for r in rows if r["value"] == value)
        ax.set_title(f"({chr(97 + index)}) F = {value}")
        ax.set_xticks(range(len(_CLASS_LABELS)), _CLASS_LABELS)
        ax.set_yticks(range(len(_CLASS_LABELS)), _CLASS_LABELS)
        ax.tick_params(labelbottom=True, labelleft=True, labelsize=9, length=0)
        image = ax.imshow(rates, cmap=cmap, vmin=0, vmax=100, interpolation="nearest")
        for i, j in np.ndindex(rates.shape):
            rate = rates[i, j]
            ax.text(j, i, f"{rate:.0f}" if np.isfinite(rate) else "NA", ha="center",
                    va="center", fontsize=8, color="white" if rate >= 55 else "#222222")
    fig.supxlabel("Predicted class")
    fig.supylabel("True class")
    fig.colorbar(image, ax=list(axes), shrink=0.85, pad=0.02,
                 label="Share within true class (%)", ticks=range(0, 101, 20))
    _save(fig, out / f"figure5_F_{dataset}_vi-pll.png")


def _sensitivity(out, parameter, dataset, methods, rows, styles):
    by_method_value = defaultdict(list)
    for row in rows:
        by_method_value[row["method"], row["value"]].append(row)
    values = sorted({row["value"] for row in rows})
    is_line = parameter == "k"
    x = np.asarray(values) if is_line else np.arange(len(values))
    xlabel = "k" if is_line else r"$\tau_{\mathrm{s}}$"
    fig = plt.figure(figsize=(12.2, 4.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 0.15))
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    legend_ax = fig.add_subplot(grid[1, :])
    legend_ax.set_axis_off()
    fig.suptitle(f"{dataset} — Sensitivity to {xlabel} (mean ± sample SD)",
                 fontsize=15, fontweight="bold")
    width = 0.84 / len(methods)
    for index, (ax, (metric, title)) in enumerate(zip(axes, _METRICS)):
        for i, method in enumerate(methods):
            color, marker = styles[method]
            label = _METHOD_LABELS.get(method, method)
            stats = [_summary(by_method_value[method, value], metric) for value in values]
            if is_line:
                ax.plot(x, [avg if avg is not None else np.nan for avg, _ in stats],
                        color=color, marker=marker, markersize=4, label=label, zorder=2)
                points = [(pos, avg, sd) for pos, (avg, sd) in zip(x, stats) if sd is not None]
                if points:
                    positions, averages, errors = zip(*points)
                    ax.errorbar(positions, averages, yerr=errors, fmt="none", ecolor=color,
                                capsize=2, linewidth=0.8, zorder=3)
            else:
                positions = x + (i - (len(methods) - 1) / 2) * width
                _bars(ax, positions, stats, color, label, width=width * 0.94)
        ax.set_title(f"({chr(97 + index)}) {title}")
        ax.set_xticks(x, [f"{value:g}" for value in values])
        ax.set_xlabel(xlabel)
        _style(ax, f"{title} (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    legend_ax.legend(handles, labels, loc="center", ncol=min(9, len(labels)), frameon=False)
    number = 4 if is_line else 6
    _save(fig, out / f"figure{number}_{parameter}_{dataset}.png")


def render(out: Path, section: str, rows: list[dict], names: list[str]) -> None:
    """Write the plots or table for a finished section into its existing directory.

    ``names`` supplies ordered method IDs; only methods and datasets represented
    in the section's rows are rendered. Rates and scores are in percentage units.
    """
    if section not in {"3.5", "3.6", "3.7"}:
        raise ValueError(f"Unsupported paper section: {section!r}")
    if section == "3.5":
        quality = [r for r in rows if r["kind"] == "quality" and r["dataset"] in _DATASETS]
        if quality:
            configure_font()
            _quality(out, quality)
        return

    present_datasets = {row["dataset"] for row in rows}
    datasets = [dataset for dataset in _DATASETS if dataset in present_datasets]
    classification = [row for row in rows if row["kind"] == "classification"]
    present_methods = {row["method"] for row in classification}
    methods = [method for method in dict.fromkeys(names) if method in present_methods]
    methods.extend(sorted(present_methods.difference(methods)))

    if section == "3.6":
        _table4(out, datasets, methods, classification)
        return

    configure_font()
    styles = {
        method: (_METHOD_COLORS.get(method, _PALETTE[i % len(_PALETTE)]),
                 _MARKERS[i % len(_MARKERS)])
        for i, method in enumerate(methods)
    }
    groups = defaultdict(list)
    for row in classification:
        groups[row["dataset"], row["parameter"]].append(row)
    for dataset in datasets:
        for parameter in ("k", "F", "tau_s"):
            subset = groups.get((dataset, parameter), [])
            if parameter == "F":
                vipll = [row for row in subset if row["method"] == "vi-pll"]
                if vipll:
                    _confusions(out, dataset, vipll)
            elif subset:
                sweep_methods = {row["method"] for row in subset}
                _sensitivity(out, parameter, dataset,
                             [method for method in methods if method in sweep_methods], subset, styles)
