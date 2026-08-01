#!/usr/bin/env python3
"""Generate the methodology figure for layer-wise WBT EVR.

Curves per K/V panel:
  - oracle-input WBT (dashed)
  - reconstructed-input WBT (solid)
  - oracle-input WBT + chunk affine (dashed)
  - reconstructed-input WBT + chunk affine (solid)

All model, data, and quantizer utilities are loaded from the local
methodology_model_utils.py module in this package.
"""

import argparse
import importlib.util
import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
import numpy as np
import torch
import transformers


# ==============================================================================
#                         QUICK MANUAL PLOT SETTINGS
# ==============================================================================
# When only adjusting the visual appearance, usually only this dictionary needs
# to be changed.
#
# The most commonly adjusted parameters are:
#
#   "k_first_negative_label_shift" / "v_first_negative_label_shift"
#       Control how far the first negative-value label in the Key or Value panel
#       is shifted horizontally from the y-axis. Increase the value if the first
#       label overlaps the y-axis title.
#
#   "negative_label_base_shift"
#       Default horizontal shift for the first negative-value label. This is only
#       used when the panel-specific parameter above is set to None.
#
#   "negative_label_spacing"
#       Horizontal distance between labels associated with different layers.
#       Increase this value when labels overlap.
#
#   "negative_label_height"
#       Vertical offset above the y=0 reference line.
#
# Label format: one label per layer, for example:
#       (blue negative value, orange negative value)
# If only the blue series is negative:
#       (blue negative value, --)
# If multiple series of the same color are negative at the same layer:
#       (-0.45/-0.31, -0.55)
# ==============================================================================
PLOT_CONFIG = {
    # ------------------------------------------------------------------
    # 1. Figure size and layout
    # ------------------------------------------------------------------
    "figure_width": 3.35,
    "figure_height": 4.70,

    "left_margin": 0.18,
    "right_margin": 0.985,
    "bottom_margin": 0.075,
    "top_margin": 0.965,
    "subplot_vertical_spacing": 0.14,

    # ------------------------------------------------------------------
    # 2. Legend
    # ------------------------------------------------------------------
    "legend_x": 0.995,
    "legend_y": 0.027,
    "legend_columns": 1,
    "legend_handle_length": 1.15,
    "legend_column_spacing": 0.0,
    "legend_handle_text_padding": 0.28,
    "legend_row_spacing": 0.12,
    "legend_font_size": 10.5,

    # ------------------------------------------------------------------
    # 3. Standard curve styling
    # ------------------------------------------------------------------
    "panel_title_padding": 4.0,
    "curve_line_width": 1.05,
    "marker_size": 2.35,
    "marker_edge_width": 0.65,
    "quartile_fill_alpha": 0.050,

    # ------------------------------------------------------------------
    # 4. Negative-EVR triangle markers
    # ------------------------------------------------------------------
    "negative_triangle_size": 22,
    "same_layer_triangle_max_offset": 0.24,
    "same_layer_triangle_offset_ratio": 0.016,

    # ------------------------------------------------------------------
    # 5. Negative-EVR labels
    # ------------------------------------------------------------------
    "negative_label_font_size": 10.5,
    "negative_label_height": 8.0,
    "negative_label_base_shift": -30.0,
    "k_first_negative_label_shift": -30.0,
    "v_first_negative_label_shift": -20.0,
    "negative_label_spacing": 52.0,
    "negative_label_max_shift": 140.0,
    "draw_negative_label_leader": False,
    "negative_label_leader_width": 0.42,

    # ------------------------------------------------------------------
    # 6. Axis range
    # ------------------------------------------------------------------
    "negative_region_lower_bound": -0.050,
}


# Placeholder used when one color has no negative value at a given layer.
NEGATIVE_LABEL_PLACEHOLDER = "--"


def get_plot_value(config, key):
    """Read a plotting parameter and raise a clear error if it is missing."""
    if key not in config:
        raise KeyError(f"PLOT_CONFIG is missing parameter: {key}")
    return config[key]


def load_common():
    """Load shared model and quantization utilities from this package."""
    path = Path(__file__).resolve().parent / "methodology_model_utils.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing package-local dependency: {path}")

    spec = importlib.util.spec_from_file_location("prelim_common", str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def percentile(xs, q):
    """Compute the q-th percentile over finite values, ignoring NaN and Inf."""
    xs = sorted(float(x) for x in xs if math.isfinite(float(x)))
    if not xs:
        return float("nan")

    pos = (len(xs) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def evr(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> float:
    """Compute explained variance ratio: 1 - SSE / centered target energy."""
    target = target.float()
    pred = pred.float()
    centered = target - target.mean(dim=0, keepdim=True)
    den = centered.square().sum().item()
    num = (target - pred).square().sum().item()
    return 1.0 - num / (den + eps)


@torch.no_grad()
def chunk_affine(common, base: torch.Tensor, target: torch.Tensor, chunk_size: int):
    """Fit and apply an independent affine correction to each row chunk."""
    out = torch.empty_like(base, dtype=torch.float32)
    for start in range(0, base.shape[0], chunk_size):
        end = min(start + chunk_size, base.shape[0])
        a, b = common.fit_affine(base[start:end], target[start:end])
        out[start:end] = base[start:end].float() * a.unsqueeze(0) + b.unsqueeze(0)
    return out


@torch.no_grad()
def evaluate_sequence(
    common,
    oracle,
    base_pred,
    chunk_size,
    residual_q,
    first_q,
    quantize_first_layer,
):
    """Evaluate oracle-input and reconstructed-input WBT routes for one sequence."""
    true_k = [item.k.float() for item in oracle]
    true_v = [item.v.float() for item in oracle]

    k_prev = true_k[0].clone()
    v_prev = true_v[0].clone()

    if quantize_first_layer:
        k_prev = common.qdq(first_q, k_prev)
        v_prev = common.qdq(first_q, v_prev)

    records = []

    for layer in range(1, len(oracle)):
        # Oracle-input route: isolates the intrinsic capacity of WBT.
        k_oracle = base_pred.predict_k(
            layer,
            true_k[layer - 1],
            true_v[layer - 1],
        )
        k_oracle_aff = chunk_affine(
            common,
            k_oracle,
            true_k[layer],
            chunk_size,
        )

        # Reconstructed-input route: matches codec operation.
        k_rec_in = base_pred.predict_k(
            layer,
            k_prev,
            v_prev,
        )
        k_rec_aff = chunk_affine(
            common,
            k_rec_in,
            true_k[layer],
            chunk_size,
        )
        k_cur = common.reconstruct(
            true_k[layer],
            k_rec_aff,
            residual_q,
        )

        # Oracle V uses the true current K.
        # Reconstructed V uses the reconstructed current K.
        v_oracle = base_pred.predict_v(
            layer,
            true_k[layer],
            true_k[layer - 1],
            true_v[layer - 1],
        )
        v_oracle_aff = chunk_affine(
            common,
            v_oracle,
            true_v[layer],
            chunk_size,
        )

        v_rec_in = base_pred.predict_v(
            layer,
            k_cur,
            k_prev,
            v_prev,
        )
        v_rec_aff = chunk_affine(
            common,
            v_rec_in,
            true_v[layer],
            chunk_size,
        )
        v_cur = common.reconstruct(
            true_v[layer],
            v_rec_aff,
            residual_q,
        )

        for path, target, oracle_base, oracle_aff, rec_base, rec_aff in (
            ("K", true_k[layer], k_oracle, k_oracle_aff, k_rec_in, k_rec_aff),
            ("V", true_v[layer], v_oracle, v_oracle_aff, v_rec_in, v_rec_aff),
        ):
            records.append(
                {
                    "layer": layer,
                    "path": path,
                    "oracle_wbt": evr(oracle_base, target),
                    "recursive_wbt": evr(rec_base, target),
                    "oracle_wbt_affine": evr(oracle_aff, target),
                    "recursive_wbt_affine": evr(rec_aff, target),
                }
            )

        k_prev, v_prev = k_cur, v_cur

    return records


def aggregate(records):
    """Aggregate median, quartiles, and mean by path, layer, and metric."""
    grouped = defaultdict(lambda: defaultdict(list))

    for record in records:
        key = (record["path"], int(record["layer"]))
        for metric in (
            "oracle_wbt",
            "recursive_wbt",
            "oracle_wbt_affine",
            "recursive_wbt_affine",
        ):
            grouped[key][metric].append(float(record[metric]))

    output = {"K": {}, "V": {}}

    for (path, layer), metrics in grouped.items():
        output[path][layer] = {}

        for metric, values in metrics.items():
            output[path][layer][metric] = {
                "median": percentile(values, 0.50),
                "p25": percentile(values, 0.25),
                "p75": percentile(values, 0.75),
                "mean": float(sum(values) / len(values)),
            }

    return output


def plot(summary, output_pdf, output_png, title_prefix="", clip_negative=True):
    """Plot layer-wise WBT EVR and save both PDF and high-resolution PNG.

    Parameters
    ----------
    summary:
        Dictionary returned by ``aggregate``. It contains K/V paths, layers,
        metrics, and the statistics median, p25, p75, and mean.
    output_pdf / output_png:
        Output paths.
    title_prefix:
        Reserved argument. No global title is currently drawn to conserve space.
    clip_negative:
        If True, negative EVR curve values are clipped to zero for display, while
        inverted triangles and labels preserve the original negative values.
    """
    del title_prefix
    plot_config = PLOT_CONFIG

    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        serif = "Times New Roman"
    except ValueError:
        serif = "Liberation Serif"

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [serif],
            "mathtext.fontset": "stix",
            "font.size": 11.0,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 11.0,
            "ytick.labelsize": 11.0,
            "legend.fontsize": 11.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(
            get_plot_value(plot_config, "figure_width"),
            get_plot_value(plot_config, "figure_height"),
        ),
        sharex=True,
        sharey=True,
    )

    blue, orange = "#0072B2", "#D55E00"

    # Each tuple contains:
    # summary field, legend label, color, line style, marker.
    configs = [
        ("oracle_wbt", "Oracle", blue, "--", "o"),
        ("oracle_wbt_affine", "Oracle + DiagAffine", blue, "-", "s"),
        ("recursive_wbt", "Reconstructed", orange, ":", "^"),
        (
            "recursive_wbt_affine",
            "Reconstructed + DiagAffine",
            orange,
            "-.",
            "D",
        ),
    ]

    all_positive = []

    for path in ("K", "V"):
        for layer in summary[path]:
            for metric, *_ in configs:
                value = summary[path][layer][metric]["median"]
                if math.isfinite(value) and value >= 0:
                    all_positive.append(value)

    upper = max(
        1.02,
        (max(all_positive) if all_positive else 1.0) * 1.07,
    )

    for ax, path, panel in zip(
        axes,
        ("K", "V"),
        ("(a) Key", "(b) Value"),
    ):
        layers = sorted(summary[path])
        negative_points = []

        for cfg_idx, (metric, label, color, linestyle, marker) in enumerate(configs):
            raw_med = np.array(
                [
                    summary[path][layer][metric]["median"]
                    for layer in layers
                ],
                dtype=float,
            )
            raw_p25 = np.array(
                [
                    summary[path][layer][metric]["p25"]
                    for layer in layers
                ],
                dtype=float,
            )
            raw_p75 = np.array(
                [
                    summary[path][layer][metric]["p75"]
                    for layer in layers
                ],
                dtype=float,
            )

            med = np.maximum(raw_med, 0.0) if clip_negative else raw_med
            p25 = np.maximum(raw_p25, 0.0) if clip_negative else raw_p25
            p75 = np.maximum(raw_p75, 0.0) if clip_negative else raw_p75

            if clip_negative:
                normal_marker_indices = np.where(
                    np.isfinite(raw_med) & (raw_med >= 0)
                )[0].tolist()
            else:
                normal_marker_indices = None

            ax.plot(
                layers,
                med,
                color=color,
                linestyle=linestyle,
                marker=marker,
                markersize=get_plot_value(plot_config, "marker_size"),
                linewidth=get_plot_value(plot_config, "curve_line_width"),
                markeredgewidth=get_plot_value(
                    plot_config,
                    "marker_edge_width",
                ),
                markevery=normal_marker_indices,
                label=label,
            )

            ax.fill_between(
                layers,
                p25,
                p75,
                alpha=get_plot_value(
                    plot_config,
                    "quartile_fill_alpha",
                ),
                color=color,
                linewidth=0,
            )

            if clip_negative:
                neg_idx = np.where(
                    np.isfinite(raw_med) & (raw_med < 0)
                )[0]

                for idx in neg_idx:
                    negative_points.append(
                        {
                            "layer": layers[int(idx)],
                            "value": float(raw_med[int(idx)]),
                            "color": color,
                            "cfg_idx": cfg_idx,
                        }
                    )

        if clip_negative and negative_points:
            by_layer = defaultdict(list)

            for point in negative_points:
                by_layer[point["layer"]].append(point)

            x_min, x_max = min(layers), max(layers)
            x_span = max(1, x_max - x_min)
            marker_step = min(
                get_plot_value(
                    plot_config,
                    "same_layer_triangle_max_offset",
                ),
                get_plot_value(
                    plot_config,
                    "same_layer_triangle_offset_ratio",
                )
                * x_span,
            )

            negative_layers_sorted = sorted(by_layer)

            for layer_rank, layer in enumerate(negative_layers_sorted):
                cluster = sorted(
                    by_layer[layer],
                    key=lambda item: item["cfg_idx"],
                )
                n_cluster = len(cluster)

                for slot, point in enumerate(cluster):
                    centered_slot = slot - (n_cluster - 1) / 2.0
                    marker_x = layer + centered_slot * marker_step

                    ax.scatter(
                        [marker_x],
                        [0.0],
                        marker="v",
                        s=get_plot_value(
                            plot_config,
                            "negative_triangle_size",
                        ),
                        facecolor=point["color"],
                        edgecolor="white",
                        linewidth=0.55,
                        zorder=6,
                        clip_on=False,
                    )

                blue_values = [
                    point["value"]
                    for point in cluster
                    if point["cfg_idx"] < 2
                ]
                orange_values = [
                    point["value"]
                    for point in cluster
                    if point["cfg_idx"] >= 2
                ]

                def format_values(values):
                    if not values:
                        return NEGATIVE_LABEL_PLACEHOLDER
                    return "/".join(
                        f"{value:.2f}" for value in values
                    )

                blue_text = format_values(blue_values)
                orange_text = format_values(orange_values)

                text_props = {
                    "fontsize": get_plot_value(
                        plot_config,
                        "negative_label_font_size",
                    )
                }

                coordinate_box = HPacker(
                    children=[
                        TextArea(
                            "(",
                            textprops={
                                **text_props,
                                "color": "black",
                            },
                        ),
                        TextArea(
                            blue_text,
                            textprops={
                                **text_props,
                                "color": blue,
                            },
                        ),
                        TextArea(
                            ", ",
                            textprops={
                                **text_props,
                                "color": "black",
                            },
                        ),
                        TextArea(
                            orange_text,
                            textprops={
                                **text_props,
                                "color": orange,
                            },
                        ),
                        TextArea(
                            ")",
                            textprops={
                                **text_props,
                                "color": "black",
                            },
                        ),
                    ],
                    align="center",
                    pad=0,
                    sep=0,
                )

                if path == "K":
                    first_label_shift = get_plot_value(
                        plot_config,
                        "k_first_negative_label_shift",
                    )
                else:
                    first_label_shift = get_plot_value(
                        plot_config,
                        "v_first_negative_label_shift",
                    )

                if first_label_shift is None:
                    first_label_shift = get_plot_value(
                        plot_config,
                        "negative_label_base_shift",
                    )

                dx = (
                    first_label_shift
                    + layer_rank
                    * get_plot_value(
                        plot_config,
                        "negative_label_spacing",
                    )
                )
                dx = min(
                    get_plot_value(
                        plot_config,
                        "negative_label_max_shift",
                    ),
                    dx,
                )
                selected_dy = get_plot_value(
                    plot_config,
                    "negative_label_height",
                )

                annotation = AnnotationBbox(
                    coordinate_box,
                    (layer, 0.0),
                    xybox=(dx, selected_dy),
                    xycoords="data",
                    boxcoords="offset points",
                    box_alignment=(0.0, 0.0),
                    frameon=True,
                    bboxprops={
                        "boxstyle": "round,pad=0.10",
                        "fc": "white",
                        "ec": "none",
                        "alpha": 0.92,
                    },
                    arrowprops=(
                        {
                            "arrowstyle": "-",
                            "color": "0.35",
                            "lw": get_plot_value(
                                plot_config,
                                "negative_label_leader_width",
                            ),
                            "shrinkA": 1.0,
                            "shrinkB": 1.2,
                        }
                        if get_plot_value(
                            plot_config,
                            "draw_negative_label_leader",
                        )
                        else None
                    ),
                    annotation_clip=False,
                    zorder=7,
                )
                ax.add_artist(annotation)

        ax.axhline(
            0.0,
            linestyle=":",
            linewidth=0.75,
            color="0.35",
        )

        ax.set_title(
            panel,
            loc="left",
            fontweight="bold",
            pad=get_plot_value(
                plot_config,
                "panel_title_padding",
            ),
        )

        ax.set_ylim(
            get_plot_value(
                plot_config,
                "negative_region_lower_bound",
            )
            if clip_negative
            else None,
            upper,
        )

        ax.grid(alpha=0.18, linewidth=0.6)
        ax.set_ylabel("Explained variance ratio")

    axes[-1].set_xlabel("Layer index")

    handles, labels = axes[0].get_legend_handles_labels()

    axes[1].legend(
        handles,
        labels,
        frameon=False,
        facecolor="white",
        edgecolor="none",
        framealpha=0.86,
        ncol=get_plot_value(
            plot_config,
            "legend_columns",
        ),
        loc="lower right",
        bbox_to_anchor=(
            get_plot_value(plot_config, "legend_x"),
            get_plot_value(plot_config, "legend_y"),
        ),
        handlelength=get_plot_value(
            plot_config,
            "legend_handle_length",
        ),
        columnspacing=get_plot_value(
            plot_config,
            "legend_column_spacing",
        ),
        handletextpad=get_plot_value(
            plot_config,
            "legend_handle_text_padding",
        ),
        borderaxespad=0.15,
        borderpad=0.18,
        labelspacing=get_plot_value(
            plot_config,
            "legend_row_spacing",
        ),
        fontsize=get_plot_value(
            plot_config,
            "legend_font_size",
        ),
    )

    fig.subplots_adjust(
        left=get_plot_value(plot_config, "left_margin"),
        right=get_plot_value(plot_config, "right_margin"),
        bottom=get_plot_value(plot_config, "bottom_margin"),
        top=get_plot_value(plot_config, "top_margin"),
        hspace=get_plot_value(
            plot_config,
            "subplot_vertical_spacing",
        ),
    )

    fig.savefig(
        output_pdf,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    fig.savefig(
        output_png,
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def main():
    """Parse arguments, run evaluation, and write JSON, PDF, and PNG outputs."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_name", required=True)
    parser.add_argument("--base_predictor_pt", required=True)
    parser.add_argument("--dataset_name", default="wikitext2")
    parser.add_argument("--seqlen", type=int, default=1024)
    parser.add_argument("--nsamples", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk_size", type=int, default=64)
    parser.add_argument("--torch_dtype", default="bfloat16")

    parser.add_argument(
        "--use_residual_quantizer",
        action="store_true",
    )
    parser.add_argument(
        "--residual_quantizer_type",
        choices=["higgs", "uniform", "fake"],
        default="higgs",
    )
    parser.add_argument(
        "--residual_edenn_d",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--residual_edenn_n",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--residual_hadamard_groupsize",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--residual_num_bits",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--quantize_first_layer",
        action="store_true",
    )
    parser.add_argument(
        "--first_layer_quantizer_type",
        choices=["higgs", "uniform", "fake"],
        default="higgs",
    )
    parser.add_argument(
        "--first_layer_edenn_d",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--first_layer_edenn_n",
        type=int,
        default=256,
    )
    parser.add_argument(
        "--first_layer_hadamard_groupsize",
        type=int,
        default=1024,
    )
    parser.add_argument(
        "--first_layer_num_bits",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--fake_storage_dtype",
        default="float16",
    )
    parser.add_argument(
        "--oracle_offload_to_cpu",
        action="store_true",
    )
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--output_prefix",
        default="fig_wbt_layerwise_evr",
    )

    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    common = load_common()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = common.str_to_dtype(args.torch_dtype)
    fake_dtype = common.str_to_dtype(args.fake_storage_dtype)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_name
    )

    if (
        tokenizer.pad_token_id is None
        and tokenizer.eos_token_id is not None
    ):
        tokenizer.pad_token = tokenizer.eos_token

    config = transformers.AutoConfig.from_pretrained(
        args.model_name
    )
    config.use_cache = False

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_name,
        config=config,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device).eval()

    base_checkpoint = torch.load(
        args.base_predictor_pt,
        map_location="cpu",
        weights_only=False,
    )
    base_predictor = common.BasePredictorAdapter(
        base_checkpoint
    )

    residual_quantizer = None

    if args.use_residual_quantizer:
        residual_quantizer = common.make_quantizer(
            args.residual_quantizer_type,
            config,
            args.residual_edenn_d,
            args.residual_edenn_n,
            args.residual_hadamard_groupsize,
            args.residual_num_bits,
            fake_dtype,
        )

    first_layer_quantizer = None

    if args.quantize_first_layer:
        first_layer_quantizer = common.make_quantizer(
            args.first_layer_quantizer_type,
            config,
            args.first_layer_edenn_d,
            args.first_layer_edenn_n,
            args.first_layer_hadamard_groupsize,
            args.first_layer_num_bits,
            fake_dtype,
        )

    sequences = common.get_eval_seqs(
        args.dataset_name,
        args.nsamples,
        args.seqlen,
        tokenizer,
        args.seed,
    )

    all_records = []

    for sequence_id, sequence in enumerate(sequences):
        print(
            f"[sequence {sequence_id}] "
            f"len={sequence.shape[1]}"
        )

        oracle = common.collect_oracle(
            model,
            sequence,
            args.oracle_offload_to_cpu,
        )

        records = evaluate_sequence(
            common,
            oracle,
            base_predictor,
            args.chunk_size,
            residual_quantizer,
            first_layer_quantizer,
            args.quantize_first_layer,
        )

        for record in records:
            record["sequence"] = sequence_id

        all_records.extend(records)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = aggregate(all_records)

    os.makedirs(args.output_dir, exist_ok=True)

    json_path = os.path.join(
        args.output_dir,
        args.output_prefix + ".json",
    )
    pdf_path = os.path.join(
        args.output_dir,
        args.output_prefix + ".pdf",
    )
    png_path = os.path.join(
        args.output_dir,
        args.output_prefix + ".png",
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "config": vars(args),
                "summary": summary,
                "records": all_records,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )

    plot(
        summary,
        pdf_path,
        png_path,
    )

    print("Saved:", json_path)
    print("Saved:", pdf_path)
    print("Saved:", png_path)


if __name__ == "__main__":
    main()
