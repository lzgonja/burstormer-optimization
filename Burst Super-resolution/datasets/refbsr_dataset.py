"""RefBSR test set (iPhone 14 Pro bursts) in the same format as BurstSRDataset.

Layout: RefBSR/test/<burst>/{lr_00 .. lr_13, gt, ref}/{im_raw.png, meta_info.pkl}.
lr_XX are packed RGGB RAW crops [80, 80, 4], gt is a [640, 640, 3] RAW-space RGB
image of the same view (8x, as in BurstSR), and ref is a separate high-resolution
photo used only by RefBSR's own method; Burstormer ignores it.

Differences from BurstSR handled here:
  * one camera (iPhone 14 Pro, 9 mm lens) for both burst and ground truth,
    with black level 528 and 12-bit white level for both;
  * cam_wb is stored in rawpy order (R, G, B, G2=0); it is rewritten as R, G, G, B,
    the order BurstSR's post-processing indexes;
  * EXIF fields use the 'EXIF ...' keys rather than 'Image ...'.

Each item matches BurstSRDataset: (burst, gt, meta_info_burst, meta_info_gt, name).
The ground truth is a separate image, so it is scored with the same aligned,
colour-matched metrics as BurstSR.
"""

import os

import cv2
import numpy as np
import pickle as pkl
import torch

from datasets.burstsr_dataset import BurstSRDataset, CanonImage, SamsungRAWImage

BLACK_LEVEL = 528.0
WHITE_LEVEL = 4095.0


def _load(path):
    im = cv2.imread(os.path.join(path, "im_raw.png"), cv2.IMREAD_UNCHANGED)
    im = torch.from_numpy(np.transpose(im, (2, 0, 1)).astype(np.float32))
    meta = pkl.load(open(os.path.join(path, "meta_info.pkl"), "rb"))
    r, g, b = (float(meta["cam_wb"][i]) for i in (0, 1, 2))
    return im, meta, [r, g, g, b]


class _IPhoneExif:
    def get_exposure_time(self):
        return self.exif_data["EXIF ExposureTime"].values[0].decimal()

    def get_f_number(self):
        return self.exif_data["EXIF FNumber"].values[0].decimal()

    def get_iso(self):
        return self.exif_data["EXIF ISOSpeedRatings"].values[0]


class IPhoneRAWImage(_IPhoneExif, SamsungRAWImage):
    @staticmethod
    def load(path):
        im, meta, cam_wb = _load(path)
        image = IPhoneRAWImage(im, [BLACK_LEVEL] * 4, cam_wb, meta["daylight_wb"], meta["color_matrix"],
                               meta["exif_data"])
        return image

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_factor = WHITE_LEVEL - BLACK_LEVEL

    def get_crop(self, r1, r2, c1, c2):
        return IPhoneRAWImage(self.im_raw[:, r1:r2, c1:c2], self.black_level, self.cam_wb, self.daylight_wb,
                              self.color_matrix, self.exif_data)


class IPhoneRGBImage(_IPhoneExif, CanonImage):
    @staticmethod
    def load(path):
        im, meta, cam_wb = _load(path)
        image = IPhoneRGBImage(im, [BLACK_LEVEL] * 3, [cam_wb[0], cam_wb[1], cam_wb[3]], meta["daylight_wb"],
                               torch.as_tensor(meta["rgb_xyz_matrix"]), meta["exif_data"])
        return image

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_factor = WHITE_LEVEL - BLACK_LEVEL

    def get_crop(self, r1, r2, c1, c2):
        return IPhoneRGBImage(self.im_raw[:, r1:r2, c1:c2], self.black_level, self.cam_wb, self.daylight_wb,
                              self.rgb_xyz_matrix, self.exif_data, self.crop_info)


class RefBSRDataset(BurstSRDataset):
    def __init__(self, root="./RefBSR", split="test", burst_size=14, crop_sz=80, center_crop=False,
                 random_flip=False, ref_id=0, shuffle_frames=False):
        # BurstSRDataset only accepts train/val; build as 'val', then point at the RefBSR split.
        super().__init__(root=root, burst_size=burst_size, crop_sz=crop_sz, center_crop=center_crop,
                         random_flip=random_flip, split="val", ref_id=ref_id, shuffle_frames=shuffle_frames)
        self.split = split
        self.root = os.path.join(root, split)
        self.burst_list = self._get_burst_list()

    def _get_burst_list(self):
        # Called once by the parent constructor with the placeholder 'val' root.
        return sorted(os.listdir(self.root)) if os.path.isdir(self.root) else []

    def _get_raw_image(self, burst_id, im_id):
        return IPhoneRAWImage.load(os.path.join(self.root, self.burst_list[burst_id], f"lr_{im_id:02d}"))

    def _get_gt_image(self, burst_id):
        return IPhoneRGBImage.load(os.path.join(self.root, self.burst_list[burst_id], "gt"))
