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
from torch.utils.data import DataLoader, Subset

from datasets.burstsr_dataset import BurstSRDataset
from datasets.refbsr_dataset import RefBSRDataset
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
    "--dataset",
    default="burstsr",
    choices=["burstsr", "refbsr"],
    help="burstsr: BurstSR val (Samsung, ./burstsr_dataset). refbsr: RefBSR test (iPhone 14 Pro, ./RefBSR).",
)
parser.add_argument(
    "--selection_file",
    type=str,
    default=None,
    help="Optional .txt or .csv file containing the burst IDs to evaluate.",
)

args = parser.parse_args()


def plot_dataset_metric_summary(experiment_rows, output_dir):
    """
    Generate clean, poster-ready bar charts comparing average metric
    improvements relative to the frame-0 baseline.

    Error bars are intentionally omitted for visual clarity.
    """
    os.makedirs(output_dir, exist_ok=True)

    palette = {
        "algorithm1": "#3B6F8F",
        "algorithm2": "#65A6A1",
        "algorithm3": "#D49A57",
    }

    metrics = {
        "psnr_gain_vs_frame0": {
            "title": "Average PSNR Improvement",
            "ylabel": "PSNR Improvement (dB)",
            "filename": "average_psnr_comparison.png",
            "decimals": 3,
        },
        "ssim_gain_vs_frame0": {
            "title": "Average SSIM Improvement",
            "ylabel": "SSIM Improvement",
            "filename": "average_ssim_comparison.png",
            "decimals": 4,
        },
        "lpips_improvement_vs_frame0": {
            "title": "Average LPIPS Improvement",
            "ylabel": "LPIPS Improvement",
            "filename": "average_lpips_comparison.png",
            "decimals": 4,
        },
    }

    grouped_results = {}

    for row in experiment_rows:
        method = row.get("selection_method")
        if not method:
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
                summary_row[f"{metric}_count"] = len(values)
            else:
                summary_row[f"{metric}_mean"] = np.nan
                summary_row[f"{metric}_std"] = np.nan
                summary_row[f"{metric}_count"] = 0
        summary_rows.append(summary_row)

    summary_path = os.path.join(output_dir, "dataset_metric_summary.csv")
    with open(summary_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    for metric, info in metrics.items():
        methods = []
        means = []
        colors = []

        for method, method_results in grouped_results.items():
            values = method_results[metric]
            if not values:
                continue

            methods.append(method)
            means.append(float(np.mean(values)))
            method_key = method.lower().replace("_", "")
            colors.append(palette.get(method_key, "#8293A3"))

        if not methods:
            continue

        fig, ax = plt.subplots(figsize=(9, 6))
        x_positions = np.arange(len(methods))

        bars = ax.bar(
            x_positions,
            means,
            width=0.58,
            color=colors,
            edgecolor="none",
            zorder=3,
        )

        for bar, mean in zip(bars, means):
            offset = 5 if mean >= 0 else -5
            ax.annotate(
                f"{mean:.{info['decimals']}f}",
                xy=(bar.get_x() + bar.get_width() / 2, mean),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if mean >= 0 else "top",
                fontsize=12,
                fontweight="bold",
            )

        ax.set_title(info["title"], fontsize=17, fontweight="bold", pad=20)
        ax.set_ylabel(info["ylabel"], fontsize=12, labelpad=10)
        ax.set_xlabel("Algorithm", fontsize=12, labelpad=10)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(methods, fontsize=11)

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
        dataset_class = RefBSRDataset if args.dataset == "refbsr" else BurstSRDataset
        full_test_dataset = dataset_class(
            root="./RefBSR" if args.dataset == "refbsr" else "./burstsr_dataset",
            split="test" if args.dataset == "refbsr" else "val",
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
    BurstSR_Test_Network(args).test()

