# Reference-Frame Selection and Refinement for Burst Super-Resolution

*University of Toronto, CSC2529: Computational Imaging, Fall 2026*

This project builds on [Burstormer](https://arxiv.org/pdf/2304.01194.pdf) (Dudhane et al., CVPR 2023), a transformer
for burst image restoration. Burstormer aligns every frame of a burst to one reference frame and reconstructs the
scene as that frame sees it. The released model always uses the first frame. We ask whether a better choice of
reference, or a refined reference, improves real-world burst super-resolution (BurstSR, NTIRE 2021 Track 2), without
changing the network.

## What we are doing

| | Approach | Idea | Code |
|---|---|---|---|
| Baseline | Frame 0 | Burstormer's default: the first captured frame is the reference | |
| **Part 1** | Algorithm 1: Gradient-Based Reference Selection (GBRS) | Pick the frame with the strongest coherent gradient structure (Zhu & Milanfar, 2010), which is sharp without rewarding noise | `reference_selection/algorithm1.py` |
| **Part 1** | Algorithm 2: Central, exposure-consistent selection | Pick the healthy frame closest to the centre of the burst's motion whose brightness matches the burst | `reference_selection/algorithm2.py` |
| **Part 2** | Algorithm 3: Iterative reference refinement | Turn Burstormer's first output back into a pseudo-RAW frame, blend it with frame 0 (α = 0.25) and run the network a second time | `reference_selection/algorithm3.py` |

Part 1 only chooses a frame. The chosen frame is moved to the front of the burst and the other 13 keep their capture
order, so the trained model is used as is. Selectors see only the input burst, never the ground truth.

**Why scoring needs care.** The BurstSR ground truth is a DSLR image registered to frame 0. An output built on another
reference is displaced by a few to over a hundred output pixels, and the standard metric penalises it for that
position alone. Our **shift control** removes the penalty: it estimates the geometry between the frame-0 output and
the frame-k output, moves the frame-k output back into frame 0's position, and scores it there. Once corrected,
frame 0 turns out to be the worst reference on average, and frames near the middle of the burst the best. Details:
[docs/SHIFT_CONTROL.md](docs/SHIFT_CONTROL.md) and [docs/SHIFT_CONTROL_VALIDATION.md](docs/SHIFT_CONTROL_VALIDATION.md).

## Architecture and data flow

```mermaid
flowchart LR
    IN["BurstSR burst<br/>14 RAW frames<br/>packed RGGB 4×80×80"]
    GT["DSLR ground truth<br/>registered to frame 0"]

    subgraph P1["Part 1: reference selection"]
        direction TB
        SEL{"Selector<br/>frame 0 / GBRS / Algorithm 2"}
        REO["Reorder burst<br/>chosen frame first"]
        SEL --> REO
    end

    subgraph NET["Burstormer (unchanged)"]
        direction TB
        F["Feature extraction"] --> AL["Deformable alignment<br/>to the reference"]
        AL --> FU["Burst feature fusion"]
        FU --> UP["Progressive upsampling ×8"]
    end

    subgraph P2["Part 2: Algorithm 3"]
        direction TB
        PR["RGB output → pseudo-RAW"] --> BL["Blend with frame 0<br/>α = 0.25"]
        BL --> NET2["Burstormer<br/>second pass"]
    end

    subgraph EV["Evaluation"]
        direction TB
        SC["Shift control<br/>move output back to frame 0's view"]
        SR["Same-reference comparison"]
        MET["PSNR · SSIM · LPIPS gain<br/>vs frame 0"]
        SC --> MET
        SR --> MET
    end

    IN --> SEL
    REO --> NET
    NET -->|"RGB 3×640×640"| SC
    NET -->|"frame-0 output"| PR
    IN -->|"frames 1-13 unchanged"| BL
    NET2 --> SR
    GT --> SC
    GT --> SR
    MET --> CSV[("per_burst.csv<br/>+ comparison images")]
```

`Track_2_evaluation.py` runs this whole pipeline. For each burst it runs every selector, reconstructs each distinct
chosen reference once (frame 0 is always among them), scores the Part 1 outputs with the shift control, and then runs
Algorithm 3 from the cached frame-0 output. Algorithm 3 keeps frame 0's viewpoint, so it is scored against the
frame-0 output directly, over the region both share. The network itself is shown in
[block_diagram.png](block_diagram.png).

## Results so far

Shift-corrected gain over frame 0 on 40 held-out test bursts, with 95% bootstrap intervals over bursts. Positive is
better (for LPIPS, a reduction).

| Method | PSNR (dB) | SSIM (×1e-3) | LPIPS (×1e-3) |
|---|---|---|---|
| Algorithm 1 (GBRS) | +0.059 [+0.005, +0.118] | +0.019 [-0.091, +0.149] | +0.928 [+0.278, +1.652] |
| **Algorithm 2** | **+0.127 [+0.056, +0.204]** | **+0.217 [+0.020, +0.425]** | **+1.369 [+0.525, +2.269]** |
| Oracle (best frame per burst, uses ground truth) | +0.276 | +0.585 | +3.145 |

- Algorithm 2 is statistically tied with always using a middle frame on clean bursts. Its adaptivity matters when
  motion is uneven or the central frame is damaged (noise, blur, wrong exposure), where it falls back to a healthy
  neighbour.
- Algorithm 3 has not improved on the baseline yet. A larger share of the synthetic reference makes all three metrics
  worse, which points at the approximate RGB-to-RAW conversion.
- On bursts with scene motion (wind-blown foliage, camera rotation) all methods lose a little to frame 0.

Full method descriptions and results: [ALGORITHMS.md](ALGORITHMS.md) and [docs/ALGORITHM2.md](docs/ALGORITHM2.md).

## Setup

All commands run from `Burst Super-resolution/`. Tested on Windows 11, Python 3.14 and an RTX 4070 Super; a CUDA GPU
is required.

1. **Environment.** Install PyTorch with CUDA, then the pinned dependencies:
   ```
   pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
   pip install -r requirements-ref-frame.txt
   ```
   The original Burstormer conda environment is in [install.yml](install.yml).
2. **Data.** Download the BurstSR train and val sets into `burstsr_dataset/`:
   ```
   python scripts/download_burstsr_dataset.py .
   ```
   The val split is what we evaluate on. `splits/dev.txt` and `splits/test.txt` define the scenes used for tuning
   and for the reported numbers.
3. **Weights.** Download `burstormer_burstsr_train.pth` from the
   [t02-burstsr-v1 release](https://github.com/lzgonja/burstormer-optimization/releases/tag/t02-burstsr-v1) into
   `Trained_models/Real/`. This is Burstormer trained on the BurstSR train set
   ([docs/BURSTSR_TRAINING.md](docs/BURSTSR_TRAINING.md)). The PWC-Net weights used for metric alignment are in
   `pwcnet/`.

## Running

```
python Track_2_evaluation.py                     # all methods, every val burst
python Track_2_evaluation.py --skip_algorithm3   # Part 1 only
```

Outputs go to `Results/Real/Testing Phase/`:

- `per_burst.csv`: one row per burst and method, with the selected reference index, the PSNR and SSIM gains and the
  LPIPS improvement over frame 0, α for Algorithm 3, and the evaluation method used.
- `Visualizations/<burst>/`: the ground truth, each method's reconstruction, and a side-by-side `comparison.jpg`.

Other entry points:

| Script | Purpose |
|---|---|
| `shift_control.py` | Score all 14 references of each burst with the shift control; its `per_burst.csv` serves as labels |
| `score_ref_selectors.py --labels <per_burst.csv>` | Score selectors against those labels in seconds, without running the network |
| `shift_control_benchmark.py` | Known-answer benchmark that checks how accurately the shift control recovers the position penalty |
| `reference_frame_sweep.py` | Uncorrected sweep over reference frames ([docs/REFERENCE_FRAME_SWEEP.md](docs/REFERENCE_FRAME_SWEEP.md)) |
| `python -m pytest tests` | Unit tests for the selectors, the pipeline integration and the shift geometry |

## Repository layout

```
Burst Super-resolution/       Track 2 (real BurstSR): all of our work
  reference_selection/        Algorithms 1-3 and the shared selection interface
  Track_2_evaluation.py       Main experiment pipeline
  Track_2_visualization.py    Comparison images
  shift_control.py            Position-corrected scoring
  shift_geometry.py           Geometry estimation and warping used by the shift control
  Network_Real_burstSR.py     Burstormer model for real bursts
  datasets/, utils/, pwcnet/  Data loading, metrics, alignment network
  splits/, tests/             Scene splits and unit tests
docs/                         Method notes, validation and dated experiment logs
ALGORITHMS.md                 The three algorithms in detail
Burst De-noising/, Burst Enhancement/   Original Burstormer code, not used in this project
```

## Team

- Lana Zgonjanin: Algorithm 1 (GBRS)
- Stanley Cao: Algorithm 2 and the shift control
- Victoria Kreinin: Algorithm 3

Questions: lana.zgonjanin@mail.utoronto.ca

## Citation

This project uses the Burstormer architecture and code:

    @article{dudhane2023burstormer,
              title={Burstormer: Burst Image Restoration and Enhancement Transformer},
              author={Dudhane, Akshay and Zamir, Syed Waqas and Khan, Salman and Khan, Fahad Shahbaz and Yang, Ming-Hsuan},
              journal={arXiv preprint arXiv:2304.01194},
              year={2023}
            }

Burstormer's code is based on the [NTIRE21_BURSTSR](https://github.com/goutamgmb/NTIRE21_BURSTSR) toolbox.
