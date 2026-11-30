import os
import csv
import argparse

import cv2
import numpy as np

from datasets.burstsr_dataset import BurstSRDataset


# =========================================================
# CONFIGURATION
# =========================================================

NUM_FRAMES = 14
PACKED_SIZE = 80


# =========================================================
# IMAGE PREPARATION
# =========================================================

def prepare_frame(frame):
    """
    Convert one packed 4-channel Bayer frame into a grayscale
    image for motion analysis.

    Input shape: [4, H, W]
    Output shape: [H, W], uint8
    """

    frame = np.asarray(frame, dtype=np.float32)

    # Average the four packed Bayer channels.
    gray = np.mean(frame, axis=0)

    # Robust normalization for optical flow.
    low, high = np.percentile(gray, [1, 99])

    if high - low < 1e-8:
        return np.zeros(gray.shape, dtype=np.uint8)

    gray = np.clip(
        (gray - low) / (high - low),
        0,
        1
    )

    return (gray * 255).astype(np.uint8)


# =========================================================
# ESTIMATE GLOBAL CAMERA MOVEMENT
# =========================================================

def estimate_camera_transform(previous, current):
    """
    Estimate the global transformation between two frames.

    Uses feature tracking and RANSAC to estimate:
    - horizontal translation
    - vertical translation
    - rotation
    - scale

    Returns a 2x3 affine transformation matrix.

    The transformation maps points in the previous frame
    to their estimated positions in the current frame.
    """

    previous_points = cv2.goodFeaturesToTrack(
        previous,
        maxCorners=300,
        qualityLevel=0.01,
        minDistance=5,
        blockSize=7
    )

    if previous_points is None or len(previous_points) < 6:
        return np.eye(2, 3, dtype=np.float32)

    current_points, status, _ = cv2.calcOpticalFlowPyrLK(
        previous,
        current,
        previous_points,
        None
    )

    if current_points is None or status is None:
        return np.eye(2, 3, dtype=np.float32)

    valid_previous = previous_points[status.ravel() == 1]
    valid_current = current_points[status.ravel() == 1]

    if len(valid_previous) < 6:
        return np.eye(2, 3, dtype=np.float32)

    affine, inliers = cv2.estimateAffinePartial2D(
        valid_previous,
        valid_current,
        method=cv2.RANSAC,
        ransacReprojThreshold=2.0,
        maxIters=2000,
        confidence=0.99
    )

    if affine is None:
        return np.eye(2, 3, dtype=np.float32)

    return affine.astype(np.float32)


# =========================================================
# CAMERA MOVEMENT MEASUREMENTS
# =========================================================

def extract_camera_parameters(affine):
    """
    Extract translation, rotation, and scale from an affine matrix.
    """

    dx = float(affine[0, 2])
    dy = float(affine[1, 2])

    rotation = float(
        np.arctan2(affine[1, 0], affine[0, 0])
    )

    scale = float(
        np.sqrt(
            affine[0, 0] ** 2 +
            affine[1, 0] ** 2
        )
    )

    return dx, dy, rotation, scale


def calculate_camera_shift(affine, height, width):
    """
    Estimate the average pixel displacement caused by the
    global camera transformation.

    Evaluates movement at a grid of points across the image.
    """

    grid_x, grid_y = np.meshgrid(
        np.linspace(0, width - 1, 10),
        np.linspace(0, height - 1, 10)
    )

    points = np.stack(
        [grid_x.ravel(), grid_y.ravel()],
        axis=1
    ).astype(np.float32)

    transformed = (
        points @ affine[:, :2].T
        + affine[:, 2]
    )

    displacement = transformed - points

    magnitudes = np.linalg.norm(
        displacement,
        axis=1
    )

    return float(np.mean(magnitudes))


def calculate_camera_jitter(parameters):
    """
    Measure irregular camera movement across the burst.

    A smooth, consistent pan should have relatively low jitter.
    Sudden changes in movement direction or magnitude should
    have higher jitter.

    Uses second differences of the estimated camera motion.

    Returns an RMS acceleration-like score in pixels/frame^2.
    """

    if len(parameters) < 3:
        return 0.0

    parameters = np.asarray(parameters, dtype=np.float64)

    dx = parameters[:, 0]
    dy = parameters[:, 1]
    rotation = parameters[:, 2]
    scale = parameters[:, 3]

    # Second differences capture changes in camera movement.
    ddx = np.diff(dx, n=2)
    ddy = np.diff(dy, n=2)

    ddrotation = np.diff(rotation, n=2)
    ddscale = np.diff(scale, n=2)

    # Convert rotational changes into approximate pixel movement
    # at the image's average radius.
    radius = np.sqrt(
        (PACKED_SIZE / 2) ** 2 +
        (PACKED_SIZE / 2) ** 2
    )

    rotational_jitter = radius * ddrotation
    scale_jitter = radius * ddscale

    total_jitter = np.sqrt(
        ddx ** 2 +
        ddy ** 2 +
        rotational_jitter ** 2 +
        scale_jitter ** 2
    )

    return float(np.sqrt(np.mean(total_jitter ** 2)))


# =========================================================
# SCENE MOVEMENT MEASUREMENT
# =========================================================

def calculate_scene_motion(previous, current, affine):
    """
    Measure movement inside the scene after removing estimated
    global camera movement.

    1. Calculate dense optical flow between frames.
    2. Calculate the flow predicted by the global camera transform.
    3. Subtract global camera flow from total optical flow.
    4. Measure the remaining movement.

    The remaining flow approximates independently moving
    objects or other local scene changes.
    """

    height, width = previous.shape

    # Dense optical flow between the two frames.
    flow = cv2.calcOpticalFlowFarneback(
        previous,
        current,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=15,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0
    )

    # Generate coordinates for every pixel.
    grid_x, grid_y = np.meshgrid(
        np.arange(width),
        np.arange(height)
    )

    points = np.stack(
        [grid_x, grid_y],
        axis=-1
    ).astype(np.float32)

    # Predict the flow caused by camera movement alone.
    transformed = (
        points @ affine[:, :2].T
        + affine[:, 2]
    )

    camera_flow = transformed - points

    # Remove global camera movement.
    residual_flow = flow - camera_flow

    # Remaining movement approximates local scene movement.
    residual_magnitude = np.linalg.norm(
        residual_flow,
        axis=2
    )

    mean_scene_motion = float(
        np.mean(residual_magnitude)
    )

    p90_scene_motion = float(
        np.percentile(residual_magnitude, 90)
    )

    return mean_scene_motion, p90_scene_motion


# =========================================================
# ANALYZE ONE BURST
# =========================================================

def analyze_burst(burst):

    prepared_frames = [
        prepare_frame(burst[i].cpu().numpy())
        for i in range(NUM_FRAMES)
    ]

    camera_parameters = []
    camera_shifts = []

    scene_motion_scores = []
    scene_motion_p90_scores = []

    pair_results = []

    # Compare consecutive frames:
    # 0 -> 1, 1 -> 2, ... 12 -> 13.
    for frame_index in range(NUM_FRAMES - 1):

        previous = prepared_frames[frame_index]
        current = prepared_frames[frame_index + 1]

        affine = estimate_camera_transform(
            previous,
            current
        )

        dx, dy, rotation, scale = (
            extract_camera_parameters(affine)
        )

        camera_parameters.append(
            [dx, dy, rotation, scale]
        )

        camera_shift = calculate_camera_shift(
            affine,
            previous.shape[0],
            previous.shape[1]
        )

        camera_shifts.append(camera_shift)

        scene_motion, scene_motion_p90 = (
            calculate_scene_motion(
                previous,
                current,
                affine
            )
        )

        scene_motion_scores.append(scene_motion)
        scene_motion_p90_scores.append(scene_motion_p90)

        pair_results.append({
            "frame_pair": f"{frame_index}-{frame_index + 1}",
            "camera_shift_px": camera_shift,
            "scene_motion_px": scene_motion,
            "scene_motion_p90_px": scene_motion_p90,
        })

    # -----------------------------------------------------
    # Aggregate the 13 frame-pair measurements
    # -----------------------------------------------------

    mean_camera_shift = float(np.mean(camera_shifts))

    # Irregular camera movement: primary camera-shake score.
    camera_jitter = calculate_camera_jitter(
        camera_parameters
    )

    # Local object/scene movement after camera compensation.
    mean_scene_motion = float(
        np.mean(scene_motion_scores)
    )

    p90_scene_motion = float(
        np.mean(scene_motion_p90_scores)
    )

    burst_scores = {
        "mean_camera_shift_px": mean_camera_shift,
        "camera_jitter_score": camera_jitter,
        "mean_scene_motion_px": mean_scene_motion,
        "scene_motion_p90_px": p90_scene_motion,
    }

    return burst_scores, pair_results


# =========================================================
# MAIN
# =========================================================

def main():

    parser = argparse.ArgumentParser(
        description="Rank BurstSR bursts by camera shake and scene motion."
    )

    parser.add_argument(
        "--data_root",
        default="./burstsr_dataset",
        type=str
    )

    parser.add_argument(
        "--out_dir",
        default="./Results/Real/burst_motion_analysis",
        type=str
    )

    parser.add_argument(
        "--limit",
        default=0,
        type=int,
        help="Number of bursts to process. 0 means all bursts."
    )

    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # -----------------------------------------------------
    # Load validation dataset
    # -----------------------------------------------------

    print("Loading validation dataset...")

    dataset = BurstSRDataset(
        root=args.data_root,
        split="val",
        burst_size=NUM_FRAMES,
        crop_sz=PACKED_SIZE,
        random_flip=False,
        ref_id=0,
        shuffle_frames=False,
    )

    total_bursts = len(dataset)

    if args.limit > 0:
        total_bursts = min(args.limit, total_bursts)

    print(f"Analyzing {total_bursts} bursts.")

    burst_results = []
    pair_results_all = []

    # -----------------------------------------------------
    # Analyze every burst
    # -----------------------------------------------------

    for burst_index in range(total_bursts):

        print(
            f"\n[{burst_index + 1}/{total_bursts}] "
            f"Analyzing burst..."
        )

        burst, labels, meta_burst, meta_gt, burst_name = (
            dataset[burst_index]
        )

        burst_name = str(burst_name)

        scores, pair_results = analyze_burst(burst)

        burst_results.append({
            "burst": burst_name,
            **scores
        })

        for pair_result in pair_results:
            pair_results_all.append({
                "burst": burst_name,
                **pair_result
            })

        print(
            f"Camera jitter: {scores['camera_jitter_score']:.4f} | "
            f"Scene motion: {scores['mean_scene_motion_px']:.4f}"
        )

    # =====================================================
    # RANKING 1: CAMERA SHAKE
    # =====================================================

    camera_ranking = sorted(
        burst_results,
        key=lambda x: x["camera_jitter_score"],
        reverse=True
    )

    for rank, result in enumerate(camera_ranking, start=1):
        result["camera_shake_rank"] = rank

    # =====================================================
    # RANKING 2: SCENE MOVEMENT
    # =====================================================

    scene_ranking = sorted(
        burst_results,
        key=lambda x: x["mean_scene_motion_px"],
        reverse=True
    )

    for rank, result in enumerate(scene_ranking, start=1):
        result["scene_motion_rank"] = rank

    # =====================================================
    # SAVE CAMERA SHAKE RANKING
    # =====================================================

    camera_path = os.path.join(
        args.out_dir,
        "camera_shake_ranking.csv"
    )

    camera_fields = [
        "camera_shake_rank",
        "burst",
        "camera_jitter_score",
        "mean_camera_shift_px",
    ]

    with open(camera_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=camera_fields
        )

        writer.writeheader()

        for result in camera_ranking:
            writer.writerow({
                key: result[key]
                for key in camera_fields
            })

    # =====================================================
    # SAVE SCENE MOTION RANKING
    # =====================================================

    scene_path = os.path.join(
        args.out_dir,
        "scene_motion_ranking.csv"
    )

    scene_fields = [
        "scene_motion_rank",
        "burst",
        "mean_scene_motion_px",
        "scene_motion_p90_px",
    ]

    with open(scene_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=scene_fields
        )

        writer.writeheader()

        for result in scene_ranking:
            writer.writerow({
                key: result[key]
                for key in scene_fields
            })

    # =====================================================
    # SAVE ALL PAIRWISE MEASUREMENTS
    # =====================================================

    pair_path = os.path.join(
        args.out_dir,
        "pairwise_motion_scores.csv"
    )

    pair_fields = [
        "burst",
        "frame_pair",
        "camera_shift_px",
        "scene_motion_px",
        "scene_motion_p90_px",
    ]

    with open(pair_path, "w", newline="") as f:

        writer = csv.DictWriter(
            f,
            fieldnames=pair_fields
        )

        writer.writeheader()
        writer.writerows(pair_results_all)

    # =====================================================
    # PRINT RESULTS
    # =====================================================

    print("\n" + "=" * 70)
    print("CAMERA SHAKE RANKING — MOST TO LEAST")
    print("=" * 70)

    for result in camera_ranking[:10]:

        print(
            f"{result['camera_shake_rank']:>3}. "
            f"{result['burst']:<25} "
            f"Jitter: {result['camera_jitter_score']:.4f} "
            f"Mean shift: {result['mean_camera_shift_px']:.4f}"
        )

    print("\n" + "=" * 70)
    print("SCENE MOVEMENT RANKING — MOST TO LEAST")
    print("=" * 70)

    for result in scene_ranking[:10]:

        print(
            f"{result['scene_motion_rank']:>3}. "
            f"{result['burst']:<25} "
            f"Motion: {result['mean_scene_motion_px']:.4f} "
            f"P90: {result['scene_motion_p90_px']:.4f}"
        )

    print("\nAnalysis complete.")
    print(f"Camera ranking: {camera_path}")
    print(f"Scene ranking: {scene_path}")
    print(f"Pairwise measurements: {pair_path}")


if __name__ == "__main__":
    main()