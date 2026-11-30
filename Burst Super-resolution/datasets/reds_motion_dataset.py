"""Synthetic RAW bursts with real motion, built from REDS video frames.

Each burst is 14 consecutive frames of a REDS sequence (fetched by
scripts/fetch_reds_motion.py), cropped at the same place in every frame, so
camera motion and moving objects come from the video itself. Each frame goes
through the same inverse camera pipeline as Burstormer's synthetic training
data (datasets/synthetic_burst_train_set.py): smoothstep and gamma inverted,
a random colour matrix and white-balance gains, 4x bilinear downsampling,
RGGB mosaic, shot and read noise. The camera parameters and noise level are
drawn once per burst and shared by its frames, as in a real burst; the noise
itself is independent per frame.

Unlike BurstSR, every frame has its own clean ground truth (the linear HR crop
of that frame), so a reconstruction made with frame k as reference is scored
against frame k's ground truth and no shift control is needed.

Shapes match the Track 1 synthetic set: burst [14, 4, 48, 48] packed RGGB,
ground truth [14, 3, 384, 384] linear RGB.
"""

import os
import random

import cv2
import torch

import data_processing.camera_pipeline as rgb2raw
from data_processing.synthetic_burst_generation import single2lrburst


class REDSMotionBursts(torch.utils.data.Dataset):
    def __init__(self, root="./reds_dataset/val_orig", start=100, stride=4, burst_size=14,
                 crop_sz=384, crops_per_frame=3, seed=0):
        self.root = root
        self.burst_size = burst_size
        self.crop_sz = crop_sz
        self.border_crop = 24          # as in the synthetic training set
        self.downsample_factor = 4
        self.seed = seed
        self.frame_ids = [start + stride * i for i in range(burst_size)]

        sequences = sorted(
            s for s in os.listdir(root)
            if all(os.path.isfile(self._frame_path(s, f)) for f in self.frame_ids)
        ) if os.path.isdir(root) else []
        if not sequences:
            raise FileNotFoundError(
                f"No complete sequences in {root} for frames {self.frame_ids[0]}..{self.frame_ids[-1]} "
                f"step {stride}; run scripts/fetch_reds_motion.py with the same --start/--stride."
            )
        self.crops_per_frame = crops_per_frame
        self.items = [(s, c) for s in sequences for c in range(crops_per_frame)]
        self.burst_list = [self.burst_name(i) for i in range(len(self.items))]

    def _frame_path(self, sequence, frame_id):
        return os.path.join(self.root, sequence, f"{frame_id:08d}.png")

    def burst_name(self, index):
        sequence, crop = self.items[index]
        return f"reds{sequence}_c{crop}"

    def __len__(self):
        return len(self.items)

    def _crop_origin(self, height, width, crop):
        """Crops spread evenly across the frame width, centred vertically."""
        size = self.crop_sz + 2 * self.border_crop
        if self.crops_per_frame == 1:
            x0 = (width - size) // 2
        else:
            x0 = round(crop * (width - size) / (self.crops_per_frame - 1))
        return (height - size) // 2, x0, size

    def __getitem__(self, index):
        """
        Returns:
            burst: [14, 4, 48, 48] noisy packed RGGB burst, frame 0 first, capture order.
            frames_gt: [14, 3, 384, 384] linear RGB ground truth of every frame.
            meta_info: camera parameters (for converting outputs to sRGB with
                       camera_pipeline.process_linear_image_rgb).
            burst_name: e.g. 'reds004_c1' (sequence 004, crop 1).
        """
        sequence, crop = self.items[index]

        # Seed the generators the camera pipeline uses, so every run builds the same
        # burst, and restore them afterwards so callers' randomness is untouched.
        py_state, torch_state = random.getstate(), torch.get_rng_state()
        random.seed(self.seed * 100003 + index)
        torch.manual_seed(self.seed * 100003 + index)
        try:
            rgb2cam = rgb2raw.random_ccm()
            cam2rgb = rgb2cam.inverse()
            rgb_gain, red_gain, blue_gain = rgb2raw.random_gains()
            shot_noise, read_noise = rgb2raw.random_noise_levels()

            linear_frames, lr_frames = [], []
            for frame_id in self.frame_ids:
                bgr = cv2.imread(self._frame_path(sequence, frame_id), cv2.IMREAD_COLOR)
                y0, x0, size = self._crop_origin(*bgr.shape[:2], crop)
                rgb = cv2.cvtColor(bgr[y0:y0 + size, x0:x0 + size], cv2.COLOR_BGR2RGB)
                image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

                # Inverse camera pipeline, as in synthetic_burst_generation.rgb2rawburst.
                image = rgb2raw.invert_smoothstep(image)
                image = rgb2raw.gamma_expansion(image)
                image = rgb2raw.apply_ccm(image, rgb2cam)
                image = rgb2raw.safe_invert_gains(image, rgb_gain, red_gain, blue_gain)
                image = image.clamp(0.0, 1.0)
                linear_frames.append(image)

                # One "burst" of size 1: only the sampling-grid centring shift, the
                # border crop and the 4x downsampling of the training set.
                lr, _ = single2lrburst(image, burst_size=1, downsample_factor=self.downsample_factor,
                                       transformation_params={"border_crop": self.border_crop})
                lr_frames.append(lr[0])

            burst = rgb2raw.mosaic(torch.stack(lr_frames))
            burst = rgb2raw.add_noise(burst, shot_noise, read_noise).clamp(0.0, 1.0)
        finally:
            random.setstate(py_state)
            torch.set_rng_state(torch_state)

        b = self.border_crop
        frames_gt = torch.stack(linear_frames)[:, :, b:-b, b:-b]
        meta_info = {"rgb2cam": rgb2cam, "cam2rgb": cam2rgb, "rgb_gain": rgb_gain, "red_gain": red_gain,
                     "blue_gain": blue_gain, "smoothstep": True, "gamma": True,
                     "shot_noise_level": shot_noise, "read_noise_level": read_noise}
        return burst, frames_gt, meta_info, self.burst_name(index)
