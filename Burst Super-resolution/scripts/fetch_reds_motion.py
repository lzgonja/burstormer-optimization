"""Download the REDS frames used for the motion bursts, without downloading whole zips.

REDS (Nah et al., CVPRW 2019, CC BY 4.0) is handheld GoPro video of dynamic
scenes: camera motion plus people, cars and foliage moving. The 120 fps
validation frames sit in two ~10 GB zips on Hugging Face (snah/REDS_orig). This
script reads each zip's directory with HTTP range requests and fetches only the
frames a burst needs: by default 14 frames per sequence taken every 4th frame
(30 fps, the rate of a phone burst), so about 630 MB for all 30 sequences.

Frames are saved as reds_dataset/val_orig/<sequence>/<frame>.png, the layout
datasets/reds_motion_dataset.py reads. Files already on disk are skipped.

Usage (from "Burst Super-resolution/"):
    python scripts/fetch_reds_motion.py                 # all 30 val sequences
    python scripts/fetch_reds_motion.py --sequences 000 004 --start 200
"""

import argparse
import io
import os
import urllib.request
import zipfile

ZIP_URLS = [
    "https://huggingface.co/datasets/snah/REDS_orig/resolve/main/val_orig_part0.zip",
    "https://huggingface.co/datasets/snah/REDS_orig/resolve/main/val_orig_part1.zip",
]


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file, fetched with HTTP range requests."""

    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as response:
            self.url = response.geturl()  # follow the redirect to the storage host once
            self.size = int(response.headers["Content-Length"])
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self.pos = {io.SEEK_SET: offset, io.SEEK_CUR: self.pos + offset, io.SEEK_END: self.size + offset}[whence]
        return self.pos

    def readinto(self, buffer):
        count = min(len(buffer), self.size - self.pos)
        if count <= 0:
            return 0
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + count - 1}"})
        with urllib.request.urlopen(request) as response:
            data = response.read()
        buffer[:len(data)] = data
        self.pos += len(data)
        return len(data)


def frame_indices(start, stride, num_frames):
    return [start + stride * i for i in range(num_frames)]


def main():
    parser = argparse.ArgumentParser(description="Fetch REDS 120 fps validation frames for motion bursts.")
    parser.add_argument("--out_dir", default="./reds_dataset/val_orig", type=str)
    parser.add_argument("--start", default=100, type=int, help="First frame (120 fps index, 0-499).")
    parser.add_argument("--stride", default=4, type=int, help="Take every n-th frame: 4 gives 30 fps.")
    parser.add_argument("--num_frames", default=14, type=int)
    parser.add_argument("--sequences", nargs="*", default=None, help="Sequence ids such as 000 017. Default: all.")
    args = parser.parse_args()

    wanted = frame_indices(args.start, args.stride, args.num_frames)
    if wanted[-1] > 499:
        parser.error(f"--start {args.start} with stride {args.stride} runs past frame 499.")

    fetched = skipped = 0
    for url in ZIP_URLS:
        print(f"Reading the directory of {url.rsplit('/', 1)[-1]} ...")
        archive = zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=1 << 20))
        members = {}
        for name in archive.namelist():
            parts = name.split("/")
            if name.endswith(".png") and len(parts) >= 2:
                members[(parts[-2], int(parts[-1][:-4]))] = name

        sequences = sorted({seq for seq, _ in members})
        if args.sequences:
            sequences = [s for s in sequences if s in args.sequences]

        for seq in sequences:
            os.makedirs(os.path.join(args.out_dir, seq), exist_ok=True)
            for index in wanted:
                target = os.path.join(args.out_dir, seq, f"{index:08d}.png")
                if os.path.exists(target):
                    skipped += 1
                    continue
                with archive.open(members[(seq, index)]) as source:
                    data = source.read()
                with open(target + ".part", "wb") as f:
                    f.write(data)
                os.replace(target + ".part", target)
                fetched += 1
            print(f"  sequence {seq}: frames {wanted[0]}..{wanted[-1]} step {args.stride}")

    print(f"Done: {fetched} frames fetched, {skipped} already present, in {args.out_dir}")


if __name__ == "__main__":
    main()
