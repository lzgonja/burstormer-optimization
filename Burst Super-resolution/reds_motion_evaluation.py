"""Evaluate reference-frame selection on REDS motion bursts (Track 1 synthetic model).

BurstSR has almost no moving objects, so it cannot show how the selectors cope
with motion. REDS bursts (datasets/reds_motion_dataset.py) come from handheld
video with real camera motion and moving content, and every frame has its own
ground truth. A reconstruction made with frame k as reference is therefore
scored against frame k's ground truth: no shift control, no alignment network.

For each burst the script runs the selectors (frame0, gbrs, algorithm2) and,
by default, all 14 references, so the best possible choice ("oracle") is known.
Metrics follow Track 1: PSNR and SSIM on linear RGB, LPIPS on sRGB, 40-pixel
border ignored. Each burst is also scored with rank_bursts_by_motion's camera
and scene motion measures, to compare gains on high- and low-motion bursts.

Because each reference is scored against its own frame, part of a gain can come
from frame k simply being an easier image than frame 0. The summary therefore
also reports gains minus the single-frame (bilinear) gain of the same references,
which keeps only what the burst reconstruction adds.

Outputs in --result_dir:
    per_burst.csv      gains over frame 0 per method, in the same format as
                       Track_2_evaluation.py (its --plot_from draws the charts)
    per_reference.csv  metrics for every reference of every burst, plus the PSNR of
                       bilinearly upsampling that reference alone ("single frame")
    motion.csv         camera and scene motion scores per burst

Needs Burstormer's synthetic-data weights (see Readme.md, Track 1). Pass
--weights bilinear to test the pipeline without them: frames are bilinearly
upsampled instead of reconstructed.
"""

import argparse
import csv
import os

import lpips
import numpy as np
import torch
import torch.nn.functional as F

import data_processing.camera_pipeline as rgb2raw
from datasets.reds_motion_dataset import REDSMotionBursts
from rank_bursts_by_motion import analyze_burst
from reference_selection import (
    NUM_FRAMES,
    reorder_burst,
    select_available_references,
    write_experiment_csv,
)

BOUNDARY = 40


class Metrics:
    def __init__(self):
        self.lpips_net = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
        g = torch.exp(-((torch.arange(11) - 5.0) ** 2) / (2 * 1.5 ** 2))
        g = g / g.sum()
        self.window = (g[:, None] * g[None, :]).view(1, 1, 11, 11).repeat(3, 1, 1, 1).cuda()

    def ssim(self, x, y):
        """Mean SSIM over RGB channels (Wang et al. 2004, 11x11 Gaussian window, valid region)."""
        conv = lambda z: F.conv2d(z, self.window, groups=3)
        mx, my = conv(x), conv(y)
        sxx, syy, sxy = conv(x * x) - mx ** 2, conv(y * y) - my ** 2, conv(x * y) - mx * my
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
        return float(ssim_map.mean())

    @staticmethod
    def psnr(pred, gt):
        b = BOUNDARY
        return float(-10 * torch.log10(F.mse_loss(pred[..., b:-b, b:-b], gt[..., b:-b, b:-b]) + 1e-10))

    def __call__(self, pred, gt, meta_info):
        """pred, gt: [1, 3, H, W] linear RGB in [0, 1]."""
        b = BOUNDARY
        p, g = pred[..., b:-b, b:-b], gt[..., b:-b, b:-b]
        psnr = self.psnr(pred, gt)
        to_srgb = lambda z: rgb2raw.process_linear_image_rgb(z[0], meta_info)[None]
        lp = float(self.lpips_net(2 * to_srgb(p) - 1, 2 * to_srgb(g) - 1))
        return {"psnr": psnr, "ssim": self.ssim(p, g), "lpips": lp}


def load_model(weights):
    if weights == "bilinear":
        # Upsample the reference frame's R, G, B planes: tests the pipeline without weights.
        return lambda burst: F.interpolate(burst[:, 0, [0, 1, 3]], scale_factor=8, mode="bilinear",
                                           align_corners=False)
    if weights.endswith(".pth"):
        # Track 2 real-data model (same 4-channel RAW input and 8x output). Its colour
        # output is trained for BurstSR's Canon targets, so absolute PSNR on REDS is low;
        # use it for gains between references, not for absolute quality.
        from Network_Real_burstSR import Base_Model
        model = Base_Model()
        model.load_state_dict(torch.load(weights, map_location="cuda")["model_state_dict"])
        return model.cuda().eval()
    from Network import burstormer
    model = burstormer.load_from_checkpoint(weights, map_location="cuda")
    return model.cuda().eval()


def mean_ci(values):
    values = np.asarray([v for v in values if np.isfinite(v)])
    if values.size < 2:
        return (float(values.mean()) if values.size else float("nan")), float("nan")
    from scipy.stats import t
    return float(values.mean()), float(t.ppf(0.975, values.size - 1) * values.std(ddof=1) / np.sqrt(values.size))


def main():
    parser = argparse.ArgumentParser(description="Reference selection on REDS motion bursts")
    parser.add_argument("--weights", default="./Trained_models/Synthetic/Burstormer.ckpt", type=str,
                        help="Track 1 synthetic checkpoint, or 'bilinear' to test without a model.")
    parser.add_argument("--data_root", default="./reds_dataset/val_orig", type=str)
    parser.add_argument("--start", default=100, type=int, help="Must match fetch_reds_motion.py.")
    parser.add_argument("--stride", default=4, type=int, help="Must match fetch_reds_motion.py.")
    parser.add_argument("--result_dir", default="./Results/REDS_motion", type=str)
    parser.add_argument("--limit", default=None, type=int)
    parser.add_argument("--selected_only", action="store_true",
                        help="Run only the selected references, not all 14 (no oracle).")
    args = parser.parse_args()

    os.makedirs(args.result_dir, exist_ok=True)
    dataset = REDSMotionBursts(root=args.data_root, start=args.start, stride=args.stride)
    count = len(dataset) if args.limit is None else min(args.limit, len(dataset))
    print(f"Evaluating {count} REDS bursts with weights: {args.weights}")

    model = load_model(args.weights)
    single_frame = load_model("bilinear")
    metrics = Metrics()

    experiment_rows, reference_rows, motion_rows = [], [], []
    adjusted_gains = {}
    for index in range(count):
        burst, frames_gt, meta_info, name = dataset[index]
        motion, _ = analyze_burst(burst.numpy())
        motion_rows.append({"burst": name, **motion})

        selections = select_available_references(burst)
        references = sorted(set(selections.values())) if args.selected_only else list(range(NUM_FRAMES))
        if 0 not in references:
            references = [0] + references

        scores = {}
        with torch.no_grad():
            batch = burst[None].cuda()
            for ref in references:
                reordered = reorder_burst(batch, ref)
                gt = frames_gt[ref][None].cuda()
                scores[ref] = metrics(model(reordered).clamp(0.0, 1.0), gt, meta_info)
                # Each reference is scored against its own frame, and frames differ in how hard
                # they are to reconstruct. The single-frame baseline measures that difficulty.
                scores[ref]["psnr_single_frame"] = metrics.psnr(single_frame(reordered).clamp(0.0, 1.0), gt)
                reference_rows.append({"burst": name, "ref": ref, **scores[ref]})

        if not args.selected_only:
            selections["oracle"] = max(scores, key=lambda r: scores[r]["psnr"])

        base = scores[0]
        for method, ref in selections.items():
            adjusted_gains.setdefault(method, {})[name] = (
                (scores[ref]["psnr"] - scores[ref]["psnr_single_frame"])
                - (base["psnr"] - base["psnr_single_frame"])
            )
            experiment_rows.append({
                "burst_id": name,
                "selection_method": method,
                "experiment_type": "adaptive_reference_selection",
                "selected_reference_index": ref,
                "psnr_gain_vs_frame0": scores[ref]["psnr"] - base["psnr"],
                "ssim_gain_vs_frame0": scores[ref]["ssim"] - base["ssim"],
                "lpips_improvement_vs_frame0": base["lpips"] - scores[ref]["lpips"],
                "alpha": "",
                "evaluation_method": "per_frame_ground_truth",
            })
        picks = ", ".join(f"{m} {r} ({scores[r]['psnr'] - base['psnr']:+.2f} dB)" for m, r in selections.items()
                          if m != "frame0")
        print(f"[{index + 1}/{count}] {name}: frame0 {base['psnr']:.2f} dB; {picks}; "
              f"scene motion {motion['moving_block_fraction']:.3f}, camera spread {motion['camera_spread_px']:.1f} px")

        write_experiment_csv(os.path.join(args.result_dir, "per_burst.csv"), experiment_rows)

    with open(os.path.join(args.result_dir, "per_reference.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["burst", "ref", "psnr", "ssim", "lpips", "psnr_single_frame"])
        writer.writeheader()
        writer.writerows(reference_rows)
    with open(os.path.join(args.result_dir, "motion.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(motion_rows[0]))
        writer.writeheader()
        writer.writerows(motion_rows)

    # Summary: mean PSNR gain over frame 0, overall and split at the median scene motion.
    scene = {r["burst"]: r["moving_block_fraction"] for r in motion_rows}
    median_scene = float(np.nanmedian(list(scene.values())))
    methods = list(dict.fromkeys(r["selection_method"] for r in experiment_rows if r["selection_method"] != "frame0"))
    def report(title, gains):
        print(title)
        for method in methods:
            by_burst = gains[method]
            overall = mean_ci(list(by_burst.values()))
            high = mean_ci([g for b, g in by_burst.items() if scene[b] > median_scene])
            low = mean_ci([g for b, g in by_burst.items() if scene[b] <= median_scene])
            print(f"  {method:11s} all {overall[0]:+.3f} +/- {overall[1]:.3f}   "
                  f"high motion {high[0]:+.3f} +/- {high[1]:.3f}   low motion {low[0]:+.3f} +/- {low[1]:.3f}")

    raw_gains = {}
    for r in experiment_rows:
        raw_gains.setdefault(r["selection_method"], {})[r["burst_id"]] = r["psnr_gain_vs_frame0"]
    print(f"\n{count} bursts, mean +/- 95% CI in dB; high/low scene motion split at "
          f"moving-block fraction {median_scene:.3f}.")
    report("PSNR gain over frame 0:", raw_gains)
    report("PSNR gain over frame 0, minus the single-frame (bilinear) gain of the same references:",
           adjusted_gains)
    print(f"\nResults in {args.result_dir}")


if __name__ == "__main__":
    main()
