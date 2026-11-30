## Burst Image Restoration and Enhancement
## Akshay Dudhane, Syed Waqas Zamir, Salman Khan, Fahad Shahbaz Khan, and Ming-Hsuan Yang
## https://arxiv.org/abs/2110.03680

import argparse
import csv
import os
import random
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import t as t_dist
from torch.utils.data import DataLoader, Subset

from datasets.burstsr_dataset import BurstSRDataset
from Network_Real_burstSR import Base_Model
from pwcnet.pwcnet import PWCNet
from reference_frame_sweep import FastAlignedMetrics
from reference_selection import (
    reconstruct_selected_references,
    select_available_references,
    write_experiment_csv,
)
from shift_control import evaluate_reference_pair, evaluate_same_reference_pair
from Track_2_visualization import save_comparison
from utils.data_format_utils import convert_dict


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(50)

parser = argparse.ArgumentParser(description="Real burst super-resolution using Burstormer")
parser.add_argument("--result_dir", default="./Results/Real/", type=str, help="Directory for results")
parser.add_argument(
    "--weights",
    default="./Trained_models/Real/burstormer_burstsr_train.pth",
    type=str,
    help="Burstormer weights (default: the BurstSR-trained model, docs/BURSTSR_TRAINING.md)",
)
parser.add_argument(
    "--skip_algorithm3",
    action="store_true",
    help="Run only Part 1 while iterative reference refinement is being debugged",
)
parser.add_argument(
    "--limit",
    type=int,
    default=None,
    help="Maximum number of images/bursts to evaluate. Runs the entire dataset if omitted.",
)
parser.add_argument(
    "--selection_file",
    type=str,
    default=None,
    help="Optional .txt or .csv file containing the burst IDs to evaluate.",
)
parser.add_argument(
    "--plot_from",
    type=str,
    default=None,
    help="Redraw the metric charts from an existing per_burst.csv and exit, without running the model.",
)

args = parser.parse_args()


# Methods drawn in the poster charts, in plotting order. frame0 is the baseline
# every gain is measured against, so its bar would always be exactly zero.
PLOT_METHODS = {
    "gbrs": {"label": "Alg. 1\nGBRS", "color": "#3B6F8F"},
    "algorithm2": {"label": "Alg. 2\nCentral", "color": "#65A6A1"},
    "algorithm3": {"label": "Alg. 3\nRefinement", "color": "#D49A57"},
}
FALLBACK_COLOR = "#8293A3"


def ci95_half_width(values):
    """Half-width of the 95% t confidence interval of the mean (0 for n < 2)."""
    n = len(values)
    if n < 2:
        return 0.0
    return float(t_dist.ppf(0.975, n - 1) * np.std(values, ddof=1) / np.sqrt(n))


def plot_dataset_metric_summary(experiment_rows, output_dir):
    """
    Generate poster-ready bar charts of the mean metric gain over the
    frame-0 baseline, with 95% confidence intervals of the mean.
    """
    os.makedirs(output_dir, exist_ok=True)

    metrics = {
        "psnr_gain_vs_frame0": {
            "title": "PSNR gain over frame 0",
            "ylabel": "PSNR gain (dB, higher is better)",
            "filename": "average_psnr_comparison.png",
            "decimals": 3,
        },
        "ssim_gain_vs_frame0": {
            "title": "SSIM gain over frame 0",
            "ylabel": "SSIM gain (higher is better)",
            "filename": "average_ssim_comparison.png",
            "decimals": 4,
        },
        "lpips_improvement_vs_frame0": {
            "title": "LPIPS reduction over frame 0",
            "ylabel": "LPIPS reduction (higher is better)",
            "filename": "average_lpips_comparison.png",
            "decimals": 4,
        },
    }

    grouped_results = {}

    for row in experiment_rows:
        method = row.get("selection_method")
        if not method or method == "frame0":
            continue

        if method not in grouped_results:
            grouped_results[method] = {metric: [] for metric in metrics}

        for metric in metrics:
            try:
                value = float(row.get(metric))
            except (TypeError, ValueError):
                continue

            if np.isfinite(value):
                grouped_results[method][metric].append(value)

    if not grouped_results:
        print("No valid metric results available for plotting.")
        return

    summary_rows = []
    for method, method_results in grouped_results.items():
        summary_row = {"selection_method": method}
        for metric, values in method_results.items():
            if values:
                summary_row[f"{metric}_mean"] = float(np.mean(values))
                summary_row[f"{metric}_std"] = (
                    float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                )
                summary_row[f"{metric}_ci95"] = ci95_half_width(values)
                summary_row[f"{metric}_count"] = len(values)
            else:
                summary_row[f"{metric}_mean"] = np.nan
                summary_row[f"{metric}_std"] = np.nan
                summary_row[f"{metric}_ci95"] = np.nan
                summary_row[f"{metric}_count"] = 0
        summary_rows.append(summary_row)

    summary_path = os.path.join(output_dir, "dataset_metric_summary.csv")
    with open(summary_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    # Known methods in a fixed order, then anything unexpected after them.
    ordered_methods = [m for m in PLOT_METHODS if m in grouped_results]
    ordered_methods += [m for m in grouped_results if m not in PLOT_METHODS]

    for metric, info in metrics.items():
        labels = []
        means = []
        errors = []
        colors = []
        counts = []

        for method in ordered_methods:
            values = grouped_results[method][metric]
            if not values:
                continue

            style = PLOT_METHODS.get(method, {"label": method, "color": FALLBACK_COLOR})
            labels.append(style["label"])
            colors.append(style["color"])
            means.append(float(np.mean(values)))
            errors.append(ci95_half_width(values))
            counts.append(len(values))

        if not labels:
            continue

        fig, ax = plt.subplots(figsize=(9, 6))
        x_positions = np.arange(len(labels))

        ax.bar(
            x_positions,
            means,
            width=0.58,
            color=colors,
            edgecolor="none",
            zorder=3,
        )
        ax.errorbar(
            x_positions,
            means,
            yerr=errors,
            fmt="none",
            ecolor="#333333",
            elinewidth=1.4,
            capsize=7,
            capthick=1.4,
            zorder=4,
        )
        ax.axhline(0, color="#333333", linewidth=1.0, zorder=2)

        # Label each bar beyond the end of its error bar.
        for x, mean, err in zip(x_positions, means, errors):
            tip = mean + err if mean >= 0 else mean - err
            ax.annotate(
                f"{mean:+.{info['decimals']}f}",
                xy=(x, tip),
                xytext=(0, 6 if mean >= 0 else -6),
                textcoords="offset points",
                ha="center",
                va="bottom" if mean >= 0 else "top",
                fontsize=12,
                fontweight="bold",
            )

        count_text = (
            f"n = {counts[0]} bursts" if len(set(counts)) == 1
            else "n = " + ", ".join(str(c) for c in counts) + " bursts"
        )
        ax.set_title(info["title"], fontsize=17, fontweight="bold", pad=20)
        ax.set_ylabel(info["ylabel"], fontsize=12, labelpad=10)
        ax.set_xlabel(f"Mean ± 95% CI, {count_text}", fontsize=11, labelpad=10)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(labels, fontsize=11)

        ax.grid(axis="y", linestyle="--", linewidth=0.7, alpha=0.25, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_alpha(0.25)
        ax.spines["bottom"].set_alpha(0.25)
        ax.tick_params(axis="both", length=0, pad=8, labelsize=11)
        ax.margins(x=0.18, y=0.18)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, info["filename"])
        plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

        print(f"Saved poster-ready chart: {plot_path}")

    print("Finished generating dataset-level metric comparison charts.")
    print(f"Metric summary saved to: {summary_path}")


def load_selected_burst_ids(selection_file):
    """
    Read burst IDs from a selection file.

    Supports:
    - TXT files containing one burst ID per line.
    - CSV files containing a burst column.
    - Ranking CSVs generated by the motion-analysis script.

    Extracts IDs such as 0156_0000, preserving their file order.
    """
    if not os.path.isfile(selection_file):
        raise FileNotFoundError(f"Selection file not found: {selection_file}")

    with open(selection_file, "r") as f:
        contents = f.read()

    burst_ids = re.findall(r"\b\d+_\d+\b", contents)
    burst_ids = list(dict.fromkeys(burst_ids))

    if not burst_ids:
        raise ValueError(f"No valid burst IDs found in {selection_file}")

    print(f"Loaded {len(burst_ids)} burst IDs from {selection_file}")
    return burst_ids


class BurstSR_Test_Network:
    def __init__(self, args):
        pwcnet_weight_path = "./pwcnet/pwcnet-network-default.pth"
        alignment_net = PWCNet(load_pretrained=True, weights_path=pwcnet_weight_path).cuda()
        self.alignment_net = alignment_net
        self.shift_metrics = FastAlignedMetrics(alignment_net)

    def test(self):
        result_dir = os.path.join(args.result_dir, "Testing Phase")
        os.makedirs(result_dir, exist_ok=True)

        model = Base_Model()
        checkpoint = torch.load(args.weights)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        model.cuda()

        # Load the complete validation dataset.
        full_test_dataset = BurstSRDataset(
            root="./burstsr_dataset",
            split="val",
            burst_size=14,
            crop_sz=80,
            random_flip=False,
            ref_id=0,
            shuffle_frames=False,
        )

        # Select specific bursts if a selection file was provided.
        if args.selection_file is not None:
            selected_burst_ids = load_selected_burst_ids(args.selection_file)

            burst_to_index = {
                burst_name: index
                for index, burst_name in enumerate(full_test_dataset.burst_list)
            }

            selected_indices = []
            missing_bursts = []

            for burst_id in selected_burst_ids:
                if burst_id in burst_to_index:
                    selected_indices.append(burst_to_index[burst_id])
                else:
                    missing_bursts.append(burst_id)

            if missing_bursts:
                print(
                    f"WARNING: {len(missing_bursts)} selected bursts "
                    f"were not found in the validation dataset:"
                )
                print(missing_bursts)

            if not selected_indices:
                raise ValueError("None of the selected burst IDs were found in the dataset.")

            if args.limit is not None:
                selected_indices = selected_indices[: args.limit]

            test_dataset = Subset(full_test_dataset, selected_indices)
            print(
                f"Evaluating {len(test_dataset)} selected bursts "
                f"from {args.selection_file}"
            )
        else:
            test_dataset = full_test_dataset
            if args.limit is not None:
                test_dataset = Subset(test_dataset, range(min(args.limit, len(test_dataset))))
            print(f"Evaluating {len(test_dataset)} bursts.")

        test_data_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
        )

        experiment_rows = []
        csv_path = os.path.join(result_dir, "per_burst.csv")

        for i, data in enumerate(test_data_loader):
            if args.limit is not None and i >= args.limit:
                print(f"Reached image limit of {args.limit}. Stopping evaluation.")
                break

            burst, labels, meta_info_burst, meta_info_gt, burst_name = data
            meta_info_burst = convert_dict(meta_info_burst, burst.shape[0])

            # Part 1: adaptive selection among original RAW reference frames.
            selections = select_available_references(burst)
            burst = burst.cuda()
            labels = labels.cuda()

            with torch.no_grad():
                outputs = reconstruct_selected_references(burst, model, selections)
                outputs = {
                    reference: output.clamp(0.0, 1.0)
                    for reference, output in outputs.items()
                }

            gain_by_ref = {}
            for method, selected_ref in selections.items():
                if selected_ref not in gain_by_ref:
                    gain_by_ref[selected_ref] = evaluate_reference_pair(
                        outputs,
                        selected_ref,
                        burst,
                        labels,
                        self.shift_metrics,
                        self.alignment_net,
                    )
                corrected_gains = gain_by_ref[selected_ref]

                experiment_rows.append(
                    {
                        "burst_id": burst_name[0],
                        "selection_method": method,
                        "experiment_type": "adaptive_reference_selection",
                        "selected_reference_index": selected_ref,
                        **corrected_gains,
                        "alpha": "",
                        "evaluation_method": "v2_reverse_shift_control",
                    }
                )
                print(
                    f"Burst {i}, {method}, reference {selected_ref}: "
                    f"v2 corrected PSNR gain {corrected_gains['psnr_gain_vs_frame0']:+.3f} dB, "
                    f"SSIM gain {corrected_gains['ssim_gain_vs_frame0']:+.5f}, "
                    f"LPIPS improvement {corrected_gains['lpips_improvement_vs_frame0']:+.5f}"
                )

            # Persist Part 1 before the optional/experimental Part 2 path.
            write_experiment_csv(csv_path, experiment_rows)

            # Part 2: iterative refinement in the original frame-0 viewpoint.
            if not args.skip_algorithm3:
                try:
                    from reference_selection.algorithm3 import (
                        FINAL_ALPHA,
                        build_synthetic_reference_burst,
                    )

                    with torch.no_grad():
                        algorithm3_burst = build_synthetic_reference_burst(
                            burst, outputs[0], FINAL_ALPHA
                        )
                        algorithm3_output = model(algorithm3_burst).clamp(0.0, 1.0)
                        outputs["algorithm3"] = algorithm3_output
                        algorithm3_gains = evaluate_same_reference_pair(
                            outputs[0],
                            algorithm3_output,
                            burst,
                            labels,
                            self.shift_metrics,
                        )

                    experiment_rows.append(
                        {
                            "burst_id": burst_name[0],
                            "selection_method": "algorithm3",
                            "experiment_type": "iterative_reference_refinement",
                            "selected_reference_index": "",
                            **algorithm3_gains,
                            "alpha": FINAL_ALPHA,
                            "evaluation_method": "same_reference_pair",
                        }
                    )
                    print(
                        f"Burst {i}, algorithm3, synthetic reference alpha {FINAL_ALPHA}: "
                        f"PSNR gain {algorithm3_gains['psnr_gain_vs_frame0']:+.3f} dB, "
                        f"SSIM gain {algorithm3_gains['ssim_gain_vs_frame0']:+.5f}, "
                        f"LPIPS improvement {algorithm3_gains['lpips_improvement_vs_frame0']:+.5f}"
                    )
                    write_experiment_csv(csv_path, experiment_rows)
                except Exception as error:
                    print(
                        f"Burst {i}, algorithm3 failed; Part 1 results were preserved: {error}"
                    )

            outputs["gt"] = labels
            meta_info_gt = convert_dict(meta_info_gt, labels.shape[0])
            visualization_dir = os.path.join(result_dir, "Visualizations")

            save_comparison(
                outputs=outputs,
                selections=selections,
                burst_name=burst_name[0],
                meta_info_gt=meta_info_gt[0],
                alignment_net=self.alignment_net,
                burst=burst,
                output_dir=visualization_dir,
            )

        write_experiment_csv(csv_path, experiment_rows)

        metric_summary_dir = os.path.join(result_dir, "Dataset_Metric_Plots")
        plot_dataset_metric_summary(
            experiment_rows=experiment_rows,
            output_dir=metric_summary_dir,
        )
        write_experiment_csv(csv_path, experiment_rows)


if __name__ == "__main__":
    if args.plot_from is not None:
        with open(args.plot_from, newline="") as csvfile:
            rows = list(csv.DictReader(csvfile))
        plot_dataset_metric_summary(
            experiment_rows=rows,
            output_dir=os.path.join(os.path.dirname(os.path.abspath(args.plot_from)), "Dataset_Metric_Plots"),
        )
    else:
        BurstSR_Test_Network(args).test()

