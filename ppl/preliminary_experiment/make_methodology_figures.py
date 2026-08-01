#!/usr/bin/env python3
"""Generate the three paper methodology figures from experiment outputs.

Figure 1 is delegated to ``exp1_wbt_effectiveness_optimized.py`` so that its
appearance is exactly the same as ``fig_wbt_layerwise_evr.pdf``. Figures 2 and
3 use a compact AAAI-compatible style: Times-like serif text, embedded TrueType
fonts, at least 9-pt text at the intended print size, and redundant grayscale
cues where necessary.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

# Intended printed sizes: one-column = 3.35 in, two-column = 7.0 in.
CFG = {
    "k_color": "#0072B2",
    "v_color": "#D55E00",

    # "font": 9.0,
    # "title_font": 12.0,
    # "label_font": 10.0,
    # "tick_font": 9.0,
    # "legend_font": 9.0,
    "font": 9.5,
    "title_font": 10.5,
    "label_font": 9.5,
    "tick_font": 9.0,
    "legend_font": 9.0,

    "figure2_width": 7.0,
    "figure2_height": 2.55,
    "figure3_width": 3.30,
    "figure3_height": 4.75,
}
K_COLOR = CFG["k_color"]
V_COLOR = CFG["v_color"]


def style() -> None:
    """Apply an AAAI-safe external-figure style.

    AAAI uses a Times-like text face. Times New Roman is preferred when
    installed; Liberation Serif is a metrically compatible fallback. PDF/PS
    font type 42 prevents Type-3 fonts.
    """
    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        serif = ["Times New Roman"]
    except ValueError:
        serif = ["Liberation Serif", "DejaVu Serif"]
        warnings.warn(
            "Times New Roman is unavailable; using Liberation Serif. "
            "Install Times New Roman for exact final typography.",
            RuntimeWarning,
        )
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": serif,
        "mathtext.fontset": "stix",
        "font.size": CFG["font"],
        "axes.titlesize": CFG["title_font"],
        "axes.labelsize": CFG["label_font"],
        "xtick.labelsize": CFG["tick_font"],
        "ytick.labelsize": CFG["tick_font"],
        "legend.fontsize": CFG["legend_font"],
        "axes.linewidth": 0.75,
        "lines.linewidth": 1.2,
        "lines.markersize": 4.2,
        "grid.linewidth": 0.45,
        "grid.alpha": 0.18,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    })


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(output_dir / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def locate_exp1_json(exp1_dir: Path) -> Path:
    candidates = sorted(exp1_dir.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No experiment-1 JSON found in {exp1_dir}")
    preferred = [p for p in candidates if "wbt" in p.stem.lower()]
    return preferred[0] if preferred else candidates[0]


def _load_exp1_module():
    path = Path(__file__).resolve().parent / "exp1_wbt_effectiveness_optimized.py"
    spec = importlib.util.spec_from_file_location("exp1_wbt_effectiveness_optimized", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _normalize_exp1_summary(summary: dict) -> dict:
    """Restore integer layer keys after loading Experiment 1 JSON.

    ``exp1_wbt_effectiveness_optimized.py`` plots the in-memory summary, whose
    layer keys are integers. JSON object keys are always strings, so loading the
    saved result changes those keys to strings. Restore them here before calling
    the original plotting function; otherwise arithmetic on layer coordinates
    fails (for example, ``x_max - x_min``).
    """
    normalized = {}
    for path_name, layer_map in summary.items():
        normalized[path_name] = {int(layer): values for layer, values in layer_map.items()}
    return normalized


def plot_figure1(exp1_dir: Path, output_dir: Path) -> None:
    """Render Figure 1 with the exact plotting routine used by Exp. 1."""
    with open(locate_exp1_json(exp1_dir), encoding="utf-8") as handle:
        summary = _normalize_exp1_summary(json.load(handle)["summary"])
    output_dir.mkdir(parents=True, exist_ok=True)
    exp1 = _load_exp1_module()
    exp1.plot(
        summary,
        output_dir / "figure1_wbt_effectiveness.pdf",
        output_dir / "figure1_wbt_effectiveness.png",
        title_prefix="",
        clip_negative=True,
    )


def plot_figure2(cross_dir: Path, form_dir: Path, output_dir: Path) -> None:
    """Render the three-stage correction-structure analysis.

    (a) reports unnormalized efficiency R_k / S_k for k=1,2,4,8,Dense.
        Dense must be a measured experimental result.
    (b) compares source-selection rules within the exact k=1 family.
    (c) ablates components of the fixed final DiagAffine design.
    """
    degree_rows = read_csv(cross_dir / "cross_channel_degree.csv")
    methods = read_csv(cross_dir / "cross_channel_methods.csv")
    forms = read_csv(form_dir / "affine_component_ablation.csv")

    style()
    fig, axes = plt.subplots(1, 3, figsize=(CFG["figure2_width"], CFG["figure2_height"]))
    ax0, ax1, ax2 = axes

    # (a) Unnormalized efficiency: residual removal per side-information bit.
    required_degrees = ["1", "2", "4", "8", "Dense"]
    degree_map = {(r["path"], r["degree"]): r for r in degree_rows}
    missing = [(path, degree) for path in ("K", "V") for degree in required_degrees
               if (path, degree) not in degree_map]
    if missing:
        raise ValueError(
            "Figure 2(a) requires measured k=1,2,4,8,Dense results for both K and V; "
            f"missing: {missing}. Re-run Experiment 2 with the updated package."
        )
    x = np.arange(len(required_degrees), dtype=float)

    def efficiency(path: str) -> np.ndarray:
        residual = np.array([
            f(degree_map[(path, q)], "wbt_residual_removed") for q in required_degrees
        ], dtype=float)
        side_info = np.array([
            f(degree_map[(path, q)], "side_information_bits_per_target_chunk")
            for q in required_degrees
        ], dtype=float)
        if np.any(side_info <= 0):
            raise ValueError("Side-information cost S_k must be positive for every degree.")
        return residual / side_info

    ax0.plot(x, efficiency("K"), color=K_COLOR, linestyle="-", marker="o",
             markerfacecolor=K_COLOR, label="Key")
    ax0.plot(x, efficiency("V"), color=V_COLOR, linestyle="-", marker="s",
             markerfacecolor="white", markeredgecolor=V_COLOR, label="Value")
    ax0.set_xticks(x, [rf"$k={q}$" if q != "Dense" else "Dense" for q in required_degrees])
    ax0.set_ylabel(r"Correction efficiency ($10^{-2}$ bit$^{-1}$)")
    ax0.set_title("(a) Cross-Channel Efficiency", fontweight="bold", pad=5)
    # Fold the scientific multiplier into the y-axis label so it cannot
    # collide with the panel title.
    ax0.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value * 1e2:.1f}"))
    ax0.yaxis.get_offset_text().set_visible(False)
    ax0.grid(True, axis="y")
    ax0.legend(frameon=False, loc="upper right", ncol=1, handletextpad=.35,
               borderaxespad=.25)
    ax0.set_ylim(bottom=0)

    # (b) Grouped bars provide a visual form distinct from panels (a) and (c).
    method_order = ["Diagonal", "Best-channel"]
    method_labels = ["Diagonal", "Oracle"]
    method_map = {(r["path"], r["method"]): r for r in methods}
    xm = np.arange(len(method_order))
    width = 0.34
    k_vals = [100 * f(method_map[("K", m)], "wbt_residual_removed") for m in method_order]
    v_vals = [100 * f(method_map[("V", m)], "wbt_residual_removed") for m in method_order]
    ax1.bar(xm - width / 2, k_vals, width, color=K_COLOR, edgecolor="black",
            linewidth=.55, hatch="//", label="Key")
    ax1.bar(xm + width / 2, v_vals, width, color=V_COLOR, edgecolor="black",
            linewidth=.55, label="Value")
    ax1.set_xticks(xm, method_labels)
    ax1.set_ylabel("WBT residual removed (%)")
    # ax1.set_title("(b) Single-Source", fontweight="bold", pad=5)
    ax1.set_title("(b) Single-Source Structure", fontweight="bold", pad=5)

    ax1.grid(True, axis="y")
    ax1.legend(frameon=False, loc="upper right", ncol=1, columnspacing=.7,
               handletextpad=.35, borderaxespad=.25)
    ax1.set_ylim(0, max(k_vals + v_vals) * 1.42)

    # (c) Component ablation of the fixed final DiagAffine design.
    form_order = ["None", "Bias", "Scale", "DiagAffine"]
    form_labels = ["None", "Bias only", "Scale only", "DiagAffine"]
    form_map = {(r["path"], r["method"]): r for r in forms}
    xf = np.arange(len(form_order))
    ax2.plot(xf,
             [100 * f(form_map[("K", m)], "wbt_residual_removed") for m in form_order],
             color=K_COLOR, linestyle="-", marker="o", markerfacecolor=K_COLOR, label="Key")
    ax2.plot(xf,
             [100 * f(form_map[("V", m)], "wbt_residual_removed") for m in form_order],
             color=V_COLOR, linestyle="-", marker="s", markerfacecolor="white",
             markeredgecolor=V_COLOR, label="Value")
    ax2.set_xticks(xf, form_labels, rotation=12, ha="right", rotation_mode="anchor")
    ax2.set_ylabel("WBT residual removed (%)")
    # ax2.set_title("(c) Component Ablation", fontweight="bold", pad=5)
    ax2.set_title("(c) Component Ablation", fontweight="bold", pad=5)

    ax2.grid(True)
    ymax2 = max(
        [100 * f(form_map[(path, m)], "wbt_residual_removed")
         for path in ("K", "V") for m in form_order]
    )
    ax2.set_ylim(0, ymax2 * 1.38)
    ax2.legend(frameon=False, loc="upper right", ncol=1, handlelength=1.4,
               handletextpad=.35, borderaxespad=.25)

    for ax in axes:
        ax.tick_params(axis="x", pad=2)
    # fig.subplots_adjust(left=0.075, right=0.995, bottom=0.24, top=0.79, wspace=0.48)
    fig.subplots_adjust(left=0.065, right=0.995, bottom=0.24, top=0.79, wspace=0.26)

    save(fig, output_dir, "figure2_ccm_design")

def plot_figure3(precision_dir: Path, overhead_dir: Path, output_dir: Path) -> None:
    precision = read_csv(precision_dir / "precision_sweep.csv")
    overhead = read_csv(overhead_dir / "sideinfo_overhead_rd.csv")

    style()
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(CFG["figure3_width"], CFG["figure3_height"]))

    order = ["int2", "int3", "int4", "int8", "fp16"]
    pmap = {(r["path"], r["precision"]): r for r in precision}
    # for path, color, marker in [("K", K_COLOR, "o"), ("V", V_COLOR, "s")]:
    #     xs = [f(pmap[(path,q)], "side_bits_per_cache_scalar") for q in order]
    #     ys = [100*f(pmap[(path,q)], "retained_fp16_gain") for q in order]
    #     ax0.plot(xs, ys, color=color, marker=marker, linestyle="-", label=path)
    for path, color, marker, label in [
        ("K", K_COLOR, "o", "Key"),
        ("V", V_COLOR, "s", "Value"),
    ]:
        xs = [f(pmap[(path,q)], "side_bits_per_cache_scalar") for q in order]
        ys = [100*f(pmap[(path,q)], "retained_fp16_gain") for q in order]
        ax0.plot(xs, ys, color=color, marker=marker, linestyle="-", label=label)
    # Place precision labels individually to match the paper layout and avoid overlaps.
    xs = [f(pmap[("K", q)], "side_bits_per_cache_scalar") for q in order]
    ys = [100 * f(pmap[("K", q)], "retained_fp16_gain") for q in order]
    label_offsets = {
        "int2": (4, -1, "left", "center"),
        "int3": (11, -8, "center", "top"), # 
        "int4": (0, -7, "left", "top"),
        "int8": (0, -7, "center", "top"),
        "fp16": (-5, -7, "right", "top"),
    }
    for xval, yval, q in zip(xs, ys, order):
        dx, dy, ha, va = label_offsets[q]
        ax0.annotate(q.upper(), (xval, yval), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, va=va,
                     fontsize=CFG["tick_font"])
    ax0.axvline(f(pmap[("K","int4")], "side_bits_per_cache_scalar"),
                color="0.45", ls=":", lw=.8)
    ax0.set_xlabel("Side-information rate (bits/scalar/path)")
    ax0.set_ylabel("Retained gain (%)")
    ax0.set_title("(a) Precision--rate trade-off", loc="left", fontweight="bold")
    ax0.grid(True)
    ax0.legend(frameon=False, ncol=2, loc="lower right", columnspacing=.9, handlelength=1.5)
    ax0.set_ylim(bottom=max(0, min(100*f(r,"retained_fp16_gain") for r in precision)-8), top=103)

    combos = [
        ("K", "residual_only", K_COLOR, "o", "--", "K: residual", "white"),
        ("K", "structured_residual", K_COLOR, "o", "-", "K: +DiagAffine", K_COLOR),
        ("V", "residual_only", V_COLOR, "s", "--", "V: residual", "white"),
        ("V", "structured_residual", V_COLOR, "s", "-", "V: +DiagAffine", V_COLOR),
    ]
    for path, mode, color, marker, ls, label, face in combos:
        rows=sorted((r for r in overhead if r["path"]==path and r["mode"]==mode),
                    key=lambda r:f(r,"total_bits_per_kv_scalar"))
        ax1.plot([f(r,"total_bits_per_kv_scalar") for r in rows],
                 [100*f(r,"relative_mse") for r in rows],
                 color=color, linestyle=ls, marker=marker,
                 markerfacecolor=face, markeredgecolor=color)

    # Two-row legend. Matplotlib fills multi-column legends column-wise, so
    # this order yields row 1 = Key / Value and row 2 = the two modes.
    key_handle = Line2D([0], [0], color=K_COLOR, linestyle="-", marker="o",
                        markerfacecolor=K_COLOR, markeredgecolor=K_COLOR, label="Key")
    value_handle = Line2D([0], [0], color=V_COLOR, linestyle="-", marker="s",
                          markerfacecolor=V_COLOR, markeredgecolor=V_COLOR, label="Value")
    quant_handle = Line2D([0], [0], color="0.30", linestyle="--",
                          label="Quantizer only")
    affine_handle = Line2D([0], [0], color="0.30", linestyle="-",
                           label="DiagAffine+Quantizer")
    handles = [key_handle, quant_handle, value_handle, affine_handle]
    ax1.set_yscale("log")
    ax1.set_xlabel("Total stored rate (bits/KV scalar)")
    ax1.set_ylabel("Relative MSE (%)")
    ax1.set_title("(b) Equal-rate comparison", loc="left", fontweight="bold")
    ax1.grid(True, which="both")
    ymin=min(100*f(r,"relative_mse") for r in overhead)
    ymax=max(100*f(r,"relative_mse") for r in overhead)
    # Reserve a smaller band for the compact two-row legend.
    ax1.set_ylim(max(.55, ymin * .82), ymax * 3.2)
    # ax1.legend(handles=handles, frameon=False, ncol=2, loc="upper center",
    #            bbox_to_anchor=(0.50, 0.985), fontsize=9.0, handlelength=1.05,
    #            columnspacing=.30, handletextpad=.22, labelspacing=.15,
    #            borderaxespad=0.0)
    ax1.legend(handles=handles, frameon=False, ncol=2, loc="upper center",
               bbox_to_anchor=(0.56, 0.985), fontsize=9.0, handlelength=1.05,
               columnspacing=.30, handletextpad=.22, labelspacing=.15,
               borderaxespad=0.0)


    # Explicit margins are more predictable than tight_layout for a narrow
    # AAAI single-column figure and keep panel (b)'s legend inside the canvas.
    # fig.subplots_adjust(left=0.20, right=0.985, bottom=0.115, top=0.94, hspace=0.50)
    fig.subplots_adjust(left=0.20, right=0.985, bottom=0.115, top=0.94, hspace=0.40)

    save(fig, output_dir, "figure3_side_information")


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument("--wbt_effectiveness_dir", required=True)
    parser.add_argument("--cross_channel_dir", required=True)
    parser.add_argument("--functional_form_dir", required=True)
    parser.add_argument("--precision_dir", required=True)
    parser.add_argument("--overhead_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    args=parser.parse_args()
    out=Path(args.output_dir)
    plot_figure1(Path(args.wbt_effectiveness_dir), out)
    plot_figure2(Path(args.cross_channel_dir), Path(args.functional_form_dir), out)
    plot_figure3(Path(args.precision_dir), Path(args.overhead_dir), out)
    print("Saved Figures 1--3 to", out)


if __name__ == "__main__":
    main()
