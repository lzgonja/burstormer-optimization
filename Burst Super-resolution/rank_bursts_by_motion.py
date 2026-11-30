"""Rank BurstSR bursts by camera motion and by scene motion.

Camera motion: how far the camera wanders over the burst. Each frame is
registered to frame 0 (phase correlation between neighbouring frames, chained,
then an ECC affine refinement), and the burst is scored by the spread of the
registered positions, their path length and their jitter.

Scene motion: whether parts of the scene move by themselves (foliage in wind,
a moving object), as opposed to the whole frame moving with the camera. After
registration, each frame is compared with frame 0 block by block. A block whose
difference grows far beyond the burst's typical block (four times the median,
each block measured against its own frame-0-vs-frame-1 difference, so texture
and noise cancel) counts as moving. The score is the fraction of moving blocks
in the second half of the burst. A camera pan moves every block the same way,
so it does not raise this score. Flat bursts (sky, blank walls) show no motion
even when something moves, because nothing in them changes appearance.

`--self_test N` checks the scene score on N textured bursts with motion planted
in them (a disc drifting 0.15 to 0.6 px per frame) against the same bursts
unchanged and with a planted camera pan, and prints the AUCs.

Both ranking CSVs list bursts from most to least motion, so either can be passed
to Track_2_evaluation.py --selection_file (add --limit N for the top N).
"""

import argparse
import csv
import os

import cv2
import numpy as np

from datasets.burstsr_dataset import BurstSRDataset
from datasets.refbsr_dataset import RefBSRDataset


NUM_FRAMES = 14
PACKED_SIZE = 80

BLUR_SIGMA = 1.0          # light denoising before registration and comparison
BLOCK = 8                 # block size (packed pixels) for the scene-motion test
MOVING_RATIO = 4.0        # a block moves if its error ratio exceeds this times the burst median
LATE_FRAMES = range(7, NUM_FRAMES)   # frames scored for scene motion
MIN_BLOCKS = 12           # frames with fewer comparable blocks are skipped
ECC_MAX_JUMP_PX = 3.0     # reject an ECC result that moves this far from its starting point


# =========================================================
# IMAGE PREPARATION
# =========================================================

def prepare_frames(burst):
    """
    Packed RAW burst [N, 4, H, W] -> list of N float32 images in [0, 1].

    The four Bayer channels are averaged, square-root compressed so dark
    regions are not ignored, gain-matched to frame 0 (exposure can vary within
    a burst) and lightly blurred against noise.
    """
    gray = np.sqrt(np.clip(np.asarray(burst, dtype=np.float32).mean(axis=1), 0, None))
    ref = gray[0]
    low, high = np.percentile(ref, [0.5, 99.5])
    high = max(high, low + 1e-6)
    ref_median = np.median(ref)

    frames = []
    for frame in gray:
        gain = ref_median / max(np.median(frame), 1e-6)
        image = np.clip((frame * gain - low) / (high - low), 0, 1).astype(np.float32)
        frames.append(cv2.GaussianBlur(image, (0, 0), BLUR_SIGMA))
    return frames


# =========================================================
# CAMERA MOTION
# =========================================================

def chained_translations(frames):
    """
    Translation of every frame relative to frame 0, chained from phase
    correlation between neighbouring frames. Neighbouring frames differ by a
    pixel or two even during a pan, which phase correlation handles reliably;
    correlating frame 0 directly with frame 13 fails on large pans.
    """
    height, width = frames[0].shape
    window = cv2.createHanningWindow((width, height), cv2.CV_32F)
    translations = np.zeros((len(frames), 2))
    for k in range(1, len(frames)):
        # OpenCV 5 multiplies phaseCorrelate's inputs by the window in place.
        (dx, dy), _ = cv2.phaseCorrelate(frames[k - 1].copy(), frames[k].copy(), window)
        translations[k] = translations[k - 1] + (dx, dy)
    return translations


def register(reference, frame, translation):
    """
    2x3 affine matrix mapping frame-0 pixels to frame-k pixels: ECC refinement
    started from the chained translation. Falls back to the translation if ECC
    fails or wanders off to a different solution.
    """
    start = np.float32([[1, 0, translation[0]], [0, 1, translation[1]]])
    try:
        _, refined = cv2.findTransformECC(
            reference, frame, start.copy(), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 1,
        )
        if np.linalg.norm(refined[:, 2] - start[:, 2]) < ECC_MAX_JUMP_PX:
            return refined
    except cv2.error:
        pass
    return start


def camera_position(affine, height, width):
    """Where the centre of frame 0 lands in frame k, relative to the centre."""
    centre = np.array([width / 2, height / 2, 1.0])
    return affine @ centre - centre[:2]


# =========================================================
# SCENE MOTION
# =========================================================

def block_errors(reference, frame, affine):
    """
    Mean squared difference per BLOCK x BLOCK block between frame 0 and frame k
    resampled into frame 0's coordinates. NaN where a block reaches outside frame k.
    """
    height, width = reference.shape
    warped = cv2.warpAffine(
        frame, affine, (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=-1,
    )
    rows, cols = height // BLOCK, width // BLOCK

    def blocks(image):
        return image[:rows * BLOCK, :cols * BLOCK].reshape(rows, BLOCK, cols, BLOCK)

    errors = blocks((reference - warped) ** 2).mean(axis=(1, 3))
    errors[blocks(warped < 0).any(axis=(1, 3))] = np.nan
    return errors


def moving_blocks(errors, baseline, eps):
    """Fraction of blocks that move, and the 95th-percentile-to-median error ratio."""
    ratio = (errors + eps) / (baseline + eps)
    ratio = ratio[np.isfinite(ratio)]
    if ratio.size < MIN_BLOCKS:
        return np.nan, np.nan
    median = np.median(ratio)
    return float(np.mean(ratio > MOVING_RATIO * median)), float(np.percentile(ratio, 95) / median)


# =========================================================
# ANALYZE ONE BURST
# =========================================================

def analyze_burst(burst):
    frames = prepare_frames(burst)
    height, width = frames[0].shape
    translations = chained_translations(frames)
    affines = [np.float32([[1, 0, 0], [0, 1, 0]])] + [
        register(frames[0], frames[k], translations[k]) for k in range(1, len(frames))
    ]

    positions = np.array([camera_position(a, height, width) for a in affines])
    rotations = np.degrees([np.arctan2(a[1, 0], a[0, 0]) for a in affines])

    # Frame 1 is the baseline: it was taken a moment after frame 0, so its block
    # differences show noise and texture, not motion.
    baseline = block_errors(frames[0], frames[1], affines[1])
    eps = 0.25 * np.nanmedian(baseline) + 1e-8

    frame_results = []
    for k in range(1, len(frames)):
        fraction, nonuniformity = (
            moving_blocks(block_errors(frames[0], frames[k], affines[k]), baseline, eps)
            if k in LATE_FRAMES else (np.nan, np.nan)
        )
        frame_results.append({
            "frame": k,
            "camera_dx_px": float(positions[k, 0]),
            "camera_dy_px": float(positions[k, 1]),
            "camera_rotation_deg": float(rotations[k]),
            "moving_block_fraction": fraction,
            "block_nonuniformity": nonuniformity,
        })

    late = [r for r in frame_results if r["frame"] in LATE_FRAMES]
    steps = np.diff(positions, axis=0)

    def mean_of(key):
        values = [r[key] for r in late if np.isfinite(r[key])]
        return float(np.mean(values)) if values else float("nan")

    burst_scores = {
        "camera_spread_px": float(np.max(np.linalg.norm(positions - positions.mean(0), axis=1))),
        "camera_path_px": float(np.sum(np.linalg.norm(steps, axis=1))),
        "camera_jitter_px": float(np.sqrt(np.mean(np.sum(np.diff(positions, n=2, axis=0) ** 2, axis=1)))),
        "max_rotation_deg": float(np.max(np.abs(rotations))),
        "moving_block_fraction": mean_of("moving_block_fraction"),
        "block_nonuniformity": mean_of("block_nonuniformity"),
    }
    return burst_scores, frame_results


# =========================================================
# SELF-TEST WITH PLANTED MOTION
# =========================================================

def plant(burst, kind, rng, crop=64):
    """
    Return a crop x crop copy of `burst` with planted motion:
    'none', 'pan' (the crop window slides about 7 px, like a camera pan),
    'local_<px per frame>' (a disc of radius 12 drifts) or 'pan+local_<speed>'.
    """
    burst = np.asarray(burst, dtype=np.float32)
    size = burst.shape[-1]
    offset = (size - crop) // 2
    direction = rng.normal(size=2)
    direction /= np.linalg.norm(direction)
    cx, cy = rng.integers(offset + 14, offset + crop - 14, 2)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    disc = cv2.GaussianBlur((np.hypot(xx - cx, yy - cy) < 12).astype(np.float32), (5, 5), 0)
    speed = float(kind.split("_")[1]) if "local" in kind else 0.0

    out = []
    for k, frame in enumerate(burst):
        if speed:
            dx, dy = direction * speed * k
            shift = np.float32([[1, 0, dx], [0, 1, dy]])
            moved = np.stack([
                cv2.warpAffine(c, shift, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                for c in frame
            ])
            frame = disc * moved + (1 - disc) * frame
        pan = direction * 0.55 * k if "pan" in kind else np.zeros(2)
        x0, y0 = int(round(offset + pan[0])), int(round(offset + pan[1]))
        out.append(frame[:, y0:y0 + crop, x0:x0 + crop])
    return np.stack(out)


def self_test(dataset, count):
    """Check that planted local motion raises the scene score and a planted pan does not."""
    def texture(burst):
        frame = prepare_frames(burst[:1])[0]
        return float(np.mean(np.hypot(*np.gradient(frame))))

    print(f"Self-test: measuring texture of {len(dataset)} bursts...")
    bursts = [dataset[i][0].numpy() for i in range(len(dataset))]
    textures = np.array([texture(b) for b in bursts])
    textured = np.where(textures > np.percentile(textures, 60))[0]
    picks = np.random.default_rng(0).choice(textured, min(count, len(textured)), replace=False)

    kinds = ["none", "pan", "local_0.15", "local_0.3", "local_0.6", "pan+local_0.3"]
    scores = {kind: [] for kind in kinds}
    for index in picks:
        for kind in kinds:
            planted = plant(bursts[index], kind, np.random.default_rng(int(index)))
            scores[kind].append(analyze_burst(planted)[0]["moving_block_fraction"])

    def auc(positive, negative):
        p, n = np.array(positive)[:, None], np.array(negative)[None, :]
        return float(np.mean(p > n) + 0.5 * np.mean(p == n))

    negatives = scores["none"] + scores["pan"]
    print(f"\nScene score on {len(picks)} textured bursts (median moving-block fraction):")
    for kind in kinds:
        line = f"  {kind:14s} {np.nanmedian(scores[kind]):.3f}"
        if "local" in kind:
            line += f"   AUC vs unchanged + pan: {auc(scores[kind], negatives):.3f}"
        print(line)


# =========================================================
# MAIN
# =========================================================

def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in fields})


def main():
    parser = argparse.ArgumentParser(description="Rank BurstSR bursts by camera motion and scene motion.")
    parser.add_argument("--dataset", default="burstsr", choices=["burstsr", "refbsr"],
                        help="burstsr: BurstSR val (Samsung). refbsr: RefBSR test (iPhone 14 Pro).")
    parser.add_argument("--data_root", default=None, type=str,
                        help="Defaults to ./burstsr_dataset or ./RefBSR, depending on --dataset.")
    parser.add_argument("--out_dir", default="./Results/Real/burst_motion_analysis", type=str)
    parser.add_argument("--limit", default=0, type=int, help="Number of bursts to process. 0 means all bursts.")
    parser.add_argument("--self_test", default=0, type=int, metavar="N",
                        help="Instead of ranking, test the scene score on N bursts with planted motion.")
    args = parser.parse_args()

    print(f"Loading {args.dataset} dataset...")
    dataset_class = RefBSRDataset if args.dataset == "refbsr" else BurstSRDataset
    dataset = dataset_class(
        root=args.data_root or ("./RefBSR" if args.dataset == "refbsr" else "./burstsr_dataset"),
        split="test" if args.dataset == "refbsr" else "val",
        burst_size=NUM_FRAMES,
        crop_sz=PACKED_SIZE,
        random_flip=False,
        ref_id=0,
        shuffle_frames=False,
    )

    if args.self_test:
        self_test(dataset, args.self_test)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    total_bursts = len(dataset) if args.limit <= 0 else min(args.limit, len(dataset))
    print(f"Analyzing {total_bursts} bursts.")

    burst_results = []
    frame_results_all = []
    for burst_index in range(total_bursts):
        burst, _, _, _, burst_name = dataset[burst_index]
        burst_name = str(burst_name)
        scores, frame_results = analyze_burst(burst.cpu().numpy())
        burst_results.append({"burst": burst_name, **scores})
        frame_results_all.extend({"burst": burst_name, **r} for r in frame_results)
        if (burst_index + 1) % 50 == 0 or burst_index + 1 == total_bursts:
            print(f"  {burst_index + 1}/{total_bursts}")

    def rank(key):
        ordered = sorted(burst_results, key=lambda r: -np.nan_to_num(r[key], nan=-np.inf))
        for position, result in enumerate(ordered, start=1):
            result[f"{key}_rank"] = position
        return ordered

    camera_ranking = rank("camera_spread_px")
    scene_ranking = rank("moving_block_fraction")

    camera_path = os.path.join(args.out_dir, "camera_shake_ranking.csv")
    scene_path = os.path.join(args.out_dir, "scene_motion_ranking.csv")
    frame_path = os.path.join(args.out_dir, "per_frame_motion.csv")

    write_csv(camera_path, camera_ranking, [
        "camera_spread_px_rank", "burst", "camera_spread_px", "camera_path_px",
        "camera_jitter_px", "max_rotation_deg",
    ])
    write_csv(scene_path, scene_ranking, [
        "moving_block_fraction_rank", "burst", "moving_block_fraction", "block_nonuniformity",
        "camera_spread_px",
    ])
    write_csv(frame_path, frame_results_all, [
        "burst", "frame", "camera_dx_px", "camera_dy_px", "camera_rotation_deg",
        "moving_block_fraction", "block_nonuniformity",
    ])

    print("\n" + "=" * 70)
    print("CAMERA MOTION: MOST TO LEAST (spread of the registered frame positions)")
    print("=" * 70)
    for r in camera_ranking[:10]:
        print(f"{r['camera_spread_px_rank']:>3}. {r['burst']:<12} spread {r['camera_spread_px']:6.2f} px   "
              f"path {r['camera_path_px']:6.2f} px   jitter {r['camera_jitter_px']:5.2f} px")

    print("\n" + "=" * 70)
    print("SCENE MOTION: MOST TO LEAST (fraction of blocks that move on their own)")
    print("=" * 70)
    for r in scene_ranking[:10]:
        print(f"{r['moving_block_fraction_rank']:>3}. {r['burst']:<12} moving blocks {r['moving_block_fraction']:.3f}   "
              f"non-uniformity {r['block_nonuniformity']:5.2f}")

    print(f"\nCamera ranking: {camera_path}")
    print(f"Scene ranking: {scene_path}")
    print(f"Per-frame measurements: {frame_path}")


if __name__ == "__main__":
    main()
