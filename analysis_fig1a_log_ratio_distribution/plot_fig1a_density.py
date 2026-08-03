#!/usr/bin/env python3
"""Paper-style density plots for Figure 1a raw log-ratio rewards.

This script is intentionally separate from the data collection script: it only
reads existing parquet files and writes binned density data plus polished plots.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import LogLocator, NullLocator
from matplotlib.patches import Patch


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--splits", nargs="+", default=["train", "eval"])
    parser.add_argument("--bins", type=int, default=700)
    parser.add_argument("--x_min", type=float, default=-50.0)
    parser.add_argument("--x_max", type=float, default=20.0)
    parser.add_argument("--neutral_width", type=float, default=1.0)
    parser.add_argument("--smooth_window", type=int, default=7)
    parser.add_argument("--y_min", type=float, default=1e-5)
    parser.add_argument("--y_max", type=float, default=0.8)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"])
    parser.add_argument("--fig_width", type=float, default=4.15)
    parser.add_argument("--fig_height", type=float, default=3.10)
    parser.add_argument("--compare_fig_width", type=float, default=4.40)
    parser.add_argument("--compare_fig_height", type=float, default=3.15)
    parser.add_argument("--font_family", type=str, default="DejaVu Serif")
    parser.add_argument("--base_font_size", type=float, default=12.0)
    parser.add_argument("--label_font_size", type=float, default=13.0)
    parser.add_argument("--title_font_size", type=float, default=12.0)
    parser.add_argument("--tick_font_size", type=float, default=11.0)
    parser.add_argument("--legend_font_size", type=float, default=11.0)
    parser.add_argument("--show_title", type=str_to_bool, default=False)
    parser.add_argument("--split_title_template", type=str, default="{Split} split")
    parser.add_argument("--compare_title", type=str, default="Train vs. eval")
    parser.add_argument("--x_label", type=str, default="Raw log-ratio reward")
    parser.add_argument("--y_label", type=str, default="Density")
    parser.add_argument("--color_negative", type=str, default="#F6A6AB")
    parser.add_argument("--color_neutral", type=str, default="#BCDDF6")
    parser.add_argument("--color_positive", type=str, default="#BFE8BE")
    parser.add_argument("--color_train", type=str, default="#82B4E6")
    parser.add_argument("--color_eval", type=str, default="#E9A3AA")
    parser.add_argument("--color_zero_line", type=str, default="#6B6B6B")
    parser.add_argument("--color_boundary_line", type=str, default="#A7A7A7")
    parser.add_argument("--fill_alpha", type=float, default=0.82)
    parser.add_argument("--region_line_width", type=float, default=0.8)
    parser.add_argument("--compare_line_width", type=float, default=1.25)
    parser.add_argument("--legend_patch_edge_color", type=str, default="#FFFFFF")
    parser.add_argument("--legend_patch_edge_width", type=float, default=0.6)
    parser.add_argument("--legend_frame_alpha", type=float, default=0.92)
    parser.add_argument("--legend_edge_color", type=str, default="#DDDDDD")
    parser.add_argument("--legend_face_color", type=str, default="white")
    return parser.parse_args()


def setup_style(args: argparse.Namespace) -> None:
    plt.rcParams.update(
        {
            "font.family": args.font_family,
            "font.size": args.base_font_size,
            "axes.labelsize": args.label_font_size,
            "axes.titlesize": args.title_font_size,
            "legend.fontsize": args.legend_font_size,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def build_colors(args: argparse.Namespace) -> dict[str, str]:
    return {
        "negative": args.color_negative,
        "neutral": args.color_neutral,
        "positive": args.color_positive,
        "train": args.color_train,
        "eval": args.color_eval,
        "zero_line": args.color_zero_line,
        "boundary_line": args.color_boundary_line,
    }


def format_split_title(template: str, split: str) -> str:
    return template.format(split=split, Split=split.capitalize(), SPLIT=split.upper())


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values
    kernel = np.ones(window, dtype=np.float64) / float(window)
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def load_rewards(path: Path) -> np.ndarray:
    df = pd.read_parquet(path)
    if "log_ratio" not in df.columns:
        raise ValueError(f"{path} does not contain a `log_ratio` column")
    rewards = df["log_ratio"].to_numpy(dtype=np.float64)
    return rewards[np.isfinite(rewards)]


def build_density(
    rewards: np.ndarray,
    bins: int,
    x_min: float,
    x_max: float,
    neutral_width: float,
    smooth_window: int,
) -> pd.DataFrame:
    counts, edges = np.histogram(rewards, bins=bins, range=(x_min, x_max), density=False)
    density, _ = np.histogram(rewards, bins=bins, range=(x_min, x_max), density=True)
    centers = (edges[:-1] + edges[1:]) / 2.0
    density_smooth = moving_average(density.astype(np.float64), smooth_window)

    negative_cut = -abs(neutral_width)
    positive_cut = abs(neutral_width)
    regions = np.where(
        centers < negative_cut,
        "negative_tail",
        np.where(centers <= positive_cut, "neutral_region", "positive_region"),
    )

    return pd.DataFrame(
        {
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "bin_center": centers,
            "count": counts,
            "density": density,
            "density_smooth": density_smooth,
            "region": regions,
        }
    )


def plot_segmented_density(
    density_df: pd.DataFrame,
    out_stem: Path,
    split: str,
    args: argparse.Namespace,
    colors: dict[str, str],
    neutral_width: float,
    y_min: float,
    y_max: float,
    dpi: int,
    formats: list[str],
) -> None:
    x = density_df["bin_center"].to_numpy()
    y = density_df["density_smooth"].to_numpy()
    y_plot = np.where(y > 0, y, np.nan)

    fig, ax = plt.subplots(figsize=(args.fig_width, args.fig_height))

    regions = [
        ("Negative Region", x < -abs(neutral_width), colors["negative"]),
        ("Neutral Region", (x >= -abs(neutral_width)) & (x <= abs(neutral_width)), colors["neutral"]),
        ("Positive region", x > abs(neutral_width), colors["positive"]),
    ]
    for label, mask, color in regions:
        ax.fill_between(x[mask], y_plot[mask], color=color, alpha=args.fill_alpha, linewidth=0)
        ax.plot(x[mask], y_plot[mask], color=color, linewidth=args.region_line_width)

    ax.axvline(0.0, color=colors["zero_line"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(-abs(neutral_width), color=colors["boundary_line"], linestyle="--", linewidth=0.65, alpha=0.55)
    ax.axvline(abs(neutral_width), color=colors["boundary_line"], linestyle="--", linewidth=0.65, alpha=0.55)

    positive = y_plot[np.isfinite(y_plot) & (y_plot > 0)]
    if positive.size:
        upper = y_max if y_max > 0 else positive.max() * 1.7
        ax.set_ylim(max(y_min, 1e-12), upper)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_xlabel(args.x_label, fontsize=args.label_font_size)
    ax.set_ylabel(args.y_label, fontsize=args.label_font_size)
    ax.tick_params(axis="both", labelsize=args.tick_font_size)
    if args.show_title:
        ax.set_title(format_split_title(args.split_title_template, split), fontsize=args.title_font_size)
    ax.legend(
        handles=[
            Patch(
                facecolor=colors["negative"],
                edgecolor=args.legend_patch_edge_color,
                linewidth=args.legend_patch_edge_width,
                label="Negative",
            ),
            Patch(
                facecolor=colors["neutral"],
                edgecolor=args.legend_patch_edge_color,
                linewidth=args.legend_patch_edge_width,
                label="Neutral",
            ),
            Patch(
                facecolor=colors["positive"],
                edgecolor=args.legend_patch_edge_color,
                linewidth=args.legend_patch_edge_width,
                label="Positive",
            ),
        ],
        loc="upper left",
        frameon=True,
        framealpha=args.legend_frame_alpha,
        facecolor=args.legend_face_color,
        edgecolor=args.legend_edge_color,
        borderpad=0.5,
        fontsize=args.legend_font_size,
    )
    for fmt in formats:
        fig.savefig(out_stem.with_suffix(f".{fmt}"), dpi=dpi)
    plt.close(fig)


def plot_compare(
    density_by_split: dict[str, pd.DataFrame],
    out_stem: Path,
    args: argparse.Namespace,
    colors: dict[str, str],
    y_min: float,
    y_max: float,
    dpi: int,
    formats: list[str],
) -> None:
    fig, ax = plt.subplots(figsize=(args.compare_fig_width, args.compare_fig_height))
    for split, density_df in density_by_split.items():
        x = density_df["bin_center"].to_numpy()
        y = density_df["density_smooth"].to_numpy()
        y_plot = np.where(y > 0, y, np.nan)
        color = colors.get(split, "#444444")
        ax.plot(x, y_plot, label=split, linewidth=args.compare_line_width, color=color)
        ax.fill_between(x, y_plot, color=color, alpha=0.16, linewidth=0)

    positive = np.concatenate(
        [
            df["density_smooth"].to_numpy()[df["density_smooth"].to_numpy() > 0]
            for df in density_by_split.values()
        ]
    )
    if positive.size:
        upper = y_max if y_max > 0 else positive.max() * 1.7
        ax.set_ylim(max(y_min, 1e-12), upper)
    ax.axvline(0.0, color=colors["zero_line"], linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(args.x_label, fontsize=args.label_font_size)
    ax.set_ylabel(args.y_label, fontsize=args.label_font_size)
    ax.tick_params(axis="both", labelsize=args.tick_font_size)
    if args.show_title and args.compare_title:
        ax.set_title(args.compare_title, fontsize=args.title_font_size)
    ax.legend(frameon=False, fontsize=args.legend_font_size)
    for fmt in formats:
        fig.savefig(out_stem.with_suffix(f".{fmt}"), dpi=dpi)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    setup_style(args)
    colors = build_colors(args)

    density_by_split: dict[str, pd.DataFrame] = {}
    combined_rows = []
    for split in args.splits:
        split_dir = args.outputs_dir / split
        parquet_path = split_dir / "token_log_ratio.parquet"
        if not parquet_path.exists():
            print(f"[skip] missing {parquet_path}")
            continue

        rewards = load_rewards(parquet_path)
        density_df = build_density(
            rewards,
            bins=args.bins,
            x_min=args.x_min,
            x_max=args.x_max,
            neutral_width=args.neutral_width,
            smooth_window=args.smooth_window,
        )
        density_df.to_csv(split_dir / "density_bins.csv", index=False)
        plot_segmented_density(
            density_df,
            split_dir / "reward_density_styled",
            split=split,
            args=args,
            colors=colors,
            neutral_width=args.neutral_width,
            y_min=args.y_min,
            y_max=args.y_max,
            dpi=args.dpi,
            formats=args.formats,
        )

        density_by_split[split] = density_df
        tmp = density_df.copy()
        tmp.insert(0, "split", split)
        combined_rows.append(tmp)
        print(f"[ok] {split}: {len(rewards)} rewards -> {split_dir / 'reward_density_styled.*'}")

    if combined_rows:
        combined = pd.concat(combined_rows, ignore_index=True)
        combined.to_csv(args.outputs_dir / "fig1a_density_bins_train_eval.csv", index=False)

    if len(density_by_split) >= 2:
        plot_compare(
            density_by_split,
            args.outputs_dir / "fig1a_train_eval_density_compare",
            args=args,
            colors=colors,
            y_min=args.y_min,
            y_max=args.y_max,
            dpi=args.dpi,
            formats=args.formats,
        )
        print(f"[ok] compare -> {args.outputs_dir / 'fig1a_train_eval_density_compare.*'}")


if __name__ == "__main__":
    main()
