from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


CUI_COLOR = "#0072B2"
RESET_COLOR = "#D55E00"
IMPROVEMENT_COLOR = "#AA4499"
GRID_COLOR = "#D0D0D0"
SOURCE_TITLES = {
    "orlib_derived": "(a) OR-Library-derived instances",
    "synthetic": "(b) Synthetic instances",
}
N_LEVELS = [30, 60, 90, 120, 150, 180]


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.8,
    })


def finish_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.6, alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    pdf_path: Path,
    png_path: Path,
    svg_path: Path,
    *,
    svg_only: bool,
) -> tuple[Path, ...]:
    outputs = (svg_path,) if svg_only else (pdf_path, png_path)
    for path in outputs:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite figure: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    if svg_only:
        fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
        fig.savefig(png_path, dpi=400, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return outputs


def grouped_boxplot(
    ax: plt.Axes,
    frame: pd.DataFrame,
    value_columns: tuple[str, str],
) -> None:
    positions = np.arange(len(N_LEVELS), dtype=float)
    rng = np.random.default_rng(20260912)
    for offset, column, color in (
        (-0.18, value_columns[0], CUI_COLOR),
        (0.18, value_columns[1], RESET_COLOR),
    ):
        samples = [frame.loc[frame["n"] == n, column].dropna().to_numpy() for n in N_LEVELS]
        ax.boxplot(
            samples,
            positions=positions + offset,
            widths=0.30,
            patch_artist=True,
            manage_ticks=False,
            showmeans=True,
            boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.28, "linewidth": 1.0},
            whiskerprops={"color": color, "linewidth": 0.9},
            capprops={"color": color, "linewidth": 0.9},
            medianprops={"color": color, "linewidth": 1.5},
            meanprops={"marker": "D", "markerfacecolor": color, "markeredgecolor": "white", "markeredgewidth": 0.5, "markersize": 3.5},
            flierprops={"marker": "", "markersize": 0},
        )
        for index, sample in enumerate(samples):
            jitter = rng.uniform(-0.045, 0.045, len(sample))
            ax.scatter(
                index + offset + jitter,
                sample,
                s=7,
                color=color,
                alpha=0.34,
                linewidths=0,
                zorder=2,
            )
    proved_labels = []
    for n in N_LEVELS:
        group = frame[frame["n"] == n]
        proved_labels.append(f"{n}\n{int(group['optimum_proved'].sum())}/{len(group)}")
    ax.set_xticks(positions, proved_labels)
    ax.set_xlabel(r"$n$ (proved/total)")


def figure_quality_ratio(data: pd.DataFrame, output_dir: Path, *, svg_only: bool) -> tuple[Path, ...]:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True, constrained_layout=True)
    max_value = float(data[["cui_ratio", "reset_ratio"]].max().max())
    for ax, source in zip(axes, ("orlib_derived", "synthetic")):
        frame = data[data["source"] == source]
        grouped_boxplot(ax, frame, ("cui_ratio", "reset_ratio"))
        ax.axhline(1.0, color="#4D4D4D", linestyle="--", linewidth=0.9)
        ax.set_title(SOURCE_TITLES[source])
        ax.set_ylim(0.95, max_value * 1.045)
        finish_axes(ax)
    axes[0].set_ylabel(r"Solution-quality ratio ($\mathrm{ALG}/\mathrm{OPT}$)")
    handles = [
        Patch(facecolor=CUI_COLOR, edgecolor=CUI_COLOR, alpha=0.35, label="PD"),
        Patch(facecolor=RESET_COLOR, edgecolor=RESET_COLOR, alpha=0.35, label="PD-Reset"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    pdf = output_dir / "figure1_quality_alg_opt_with_points_20260912.pdf"
    png = output_dir / "figure1_quality_alg_opt_with_points_20260912.png"
    svg = output_dir / "figure1_quality_alg_opt_with_points_editable_20260912.svg"
    return save_figure(fig, pdf, png, svg, svg_only=svg_only)


def figure_relative_improvement(data: pd.DataFrame, output_dir: Path, *, svg_only: bool) -> tuple[Path, ...]:
    frame = data.copy()
    frame["reset_improvement_percent"] = 100.0 * (
        frame["cui_objective"] - frame["reset_objective"]
    ) / frame["cui_objective"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=True, constrained_layout=True)
    rng = np.random.default_rng(20260912)
    positions = np.arange(len(N_LEVELS), dtype=float)
    values_all = frame["reset_improvement_percent"].to_numpy()
    margin = max(2.0, 0.05 * (values_all.max() - values_all.min()))
    for ax, source in zip(axes, ("orlib_derived", "synthetic")):
        source_frame = frame[frame["source"] == source]
        samples = [source_frame.loc[source_frame["n"] == n, "reset_improvement_percent"].to_numpy() for n in N_LEVELS]
        ax.boxplot(
            samples,
            positions=positions,
            widths=0.50,
            patch_artist=True,
            manage_ticks=False,
            showmeans=True,
            boxprops={"facecolor": IMPROVEMENT_COLOR, "edgecolor": IMPROVEMENT_COLOR, "alpha": 0.28, "linewidth": 1.0},
            whiskerprops={"color": IMPROVEMENT_COLOR, "linewidth": 0.9},
            capprops={"color": IMPROVEMENT_COLOR, "linewidth": 0.9},
            medianprops={"color": IMPROVEMENT_COLOR, "linewidth": 1.5},
            meanprops={"marker": "D", "markerfacecolor": IMPROVEMENT_COLOR, "markeredgecolor": "white", "markeredgewidth": 0.5, "markersize": 3.5},
            flierprops={"marker": "", "markersize": 0},
        )
        for index, sample in enumerate(samples):
            jitter = rng.uniform(-0.10, 0.10, len(sample))
            ax.scatter(index + jitter, sample, s=8, color=IMPROVEMENT_COLOR, alpha=0.38, linewidths=0, zorder=2)
        ax.axhline(0.0, color="#4D4D4D", linestyle="--", linewidth=0.9)
        ax.set_xticks(positions, [str(n) for n in N_LEVELS])
        ax.set_xlabel(r"$n$")
        ax.set_title(SOURCE_TITLES[source])
        ax.set_ylim(values_all.min() - margin, values_all.max() + margin)
        finish_axes(ax)
    axes[0].set_ylabel("PD-Reset improvement over PD (%)")
    fig.text(0.5, 1.005, "Positive values favor PD-Reset", ha="center", va="bottom", fontsize=8)
    pdf = output_dir / "figure2_reset_relative_improvement_purple_20260912.pdf"
    png = output_dir / "figure2_reset_relative_improvement_purple_20260912.png"
    svg = output_dir / "figure2_reset_relative_improvement_purple_editable_20260912.svg"
    return save_figure(fig, pdf, png, svg, svg_only=svg_only)


def figure_runtime(data: pd.DataFrame, output_dir: Path, *, svg_only: bool) -> tuple[Path, ...]:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), sharey=True, constrained_layout=True)
    for ax, source in zip(axes, ("orlib_derived", "synthetic")):
        frame = data[data["source"] == source]
        for column, color, marker, linestyle, label in (
            ("cui_runtime_seconds", CUI_COLOR, "o", "-", "PD"),
            ("reset_runtime_seconds", RESET_COLOR, "s", "--", "PD-Reset"),
        ):
            grouped = frame.groupby("n")[column]
            median = grouped.median().reindex(N_LEVELS).to_numpy()
            q1 = grouped.quantile(0.25).reindex(N_LEVELS).to_numpy()
            q3 = grouped.quantile(0.75).reindex(N_LEVELS).to_numpy()
            ax.fill_between(N_LEVELS, q1, q3, color=color, alpha=0.14, linewidth=0)
            ax.plot(N_LEVELS, median, color=color, marker=marker, linestyle=linestyle, linewidth=1.35, markersize=4.2, label=label)
        ax.set_yscale("log")
        ax.set_xticks(N_LEVELS)
        ax.set_xlabel(r"$n$")
        ax.set_title(SOURCE_TITLES[source])
        finish_axes(ax)
    axes[0].set_ylabel("Single-thread runtime (s, log scale)")
    handles = [
        Line2D([0], [0], color=CUI_COLOR, marker="o", linewidth=1.35, label="PD"),
        Line2D([0], [0], color=RESET_COLOR, marker="s", linestyle="--", linewidth=1.35, label="PD-Reset"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.text(0.5, -0.035, "Points: medians across instances; bands: interquartile ranges.", ha="center", va="top", fontsize=8)
    pdf = output_dir / "figure3_single_thread_runtime_20260912.pdf"
    png = output_dir / "figure3_single_thread_runtime_20260912.png"
    svg = output_dir / "figure3_single_thread_runtime_editable_20260912.svg"
    return save_figure(fig, pdf, png, svg, svg_only=svg_only)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("instances_csv", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--svg-only", action="store_true")
    parser.add_argument("--figure", choices=("all", "1", "2", "3"), default="all")
    args = parser.parse_args()
    data = pd.read_csv(args.instances_csv)
    if len(data) != 360 or data["design_id"].nunique() != 360:
        raise RuntimeError("expected 360 unique instance rows")
    data["optimum_proved"] = data["optimum_proved"].astype(bool)
    if data.loc[~data["optimum_proved"], ["cui_ratio", "reset_ratio"]].notna().any().any():
        raise RuntimeError("strict ALG/OPT ratio is populated for an unproved instance")
    configure_style()
    outputs = []
    if args.figure in {"all", "1"}:
        outputs.extend(figure_quality_ratio(data, args.output_dir, svg_only=args.svg_only))
    if args.figure in {"all", "2"}:
        outputs.extend(figure_relative_improvement(data, args.output_dir, svg_only=args.svg_only))
    if args.figure in {"all", "3"}:
        outputs.extend(figure_runtime(data, args.output_dir, svg_only=args.svg_only))
    print({"source_rows": len(data), "proved_optimum_rows": int(data["optimum_proved"].sum()), "outputs": [str(path) for path in outputs]})


if __name__ == "__main__":
    main()
