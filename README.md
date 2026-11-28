# Reference-Frame Selection and Refinement for Burst Super-Resolution

*University of Toronto, CSC2529: Computational Imaging, Fall 2026*

This project builds on [Burstormer](https://arxiv.org/pdf/2304.01194.pdf) (Dudhane et al., CVPR 2023) [1], a
transformer for burst image restoration. Burstormer aligns every frame of a burst to one reference frame and
reconstructs the scene as that frame sees it. The released model always uses the first frame. We ask whether a better
choice of reference, or a refined reference, improves real-world burst super-resolution (BurstSR [2], NTIRE 2021
Track 2), without changing the network. Numbers in brackets refer to the [References](#references) at the bottom.

## What we are doing

| | Approach | Idea | Code |
|---|---|---|---|
| Baseline | Frame 0 | Burstormer's default: the first captured frame is the reference | |
| **Part 1** | Algorithm 1: Gradient-Based Reference Selection (GBRS) | Pick the frame with the strongest coherent gradient structure, using the no-reference quality measure of Zhu & Milanfar [3], which is sharp without rewarding noise | `reference_selection/algorithm1.py` |
| **Part 1** | Algorithm 2: Central, exposure-consistent selection | Pick the healthy frame closest to the centre of the burst's motion whose brightness matches the burst. The brightness criterion follows Buades et al. [4], who take the middle-exposed frame as reference and normalise every frame to its exposure; HDR+ [5] also chooses its reference from within the burst | `reference_selection/algorithm2.py` |
| **Part 2** | Algorithm 3: Iterative reference refinement | Turn Burstormer's first output back into a pseudo-RAW frame, blend it with frame 0 (α = 0.25) and run the network a second time, in the spirit of iterative super-resolution [6, 7] | `reference_selection/algorithm3.py` |

Part 1 only chooses a frame. The chosen frame is moved to the front of the burst and the other 13 keep their capture
order, so the trained model is used as is. Selectors see only the input burst, never the ground truth.

**Why scoring needs care.** The BurstSR ground truth is a DSLR image registered to frame 0. An output built on another
reference is displaced by a few to over a hundred output pixels, and the standard metric penalises it for that
position alone. Our **shift control** removes the penalty: it estimates the geometry between the frame-0 output and
the frame-k output, moves the frame-k output back into frame 0's position, and scores it there. Once corrected,
frame 0 turns out to be the worst reference on average, and frames near the middle of the burst the best. Details:
[docs/SHIFT_CONTROL.md](docs/SHIFT_CONTROL.md) and [docs/SHIFT_CONTROL_VALIDATION.md](docs/SHIFT_CONTROL_VALIDATION.md).

## Architecture and data flow

Each method produces its own reconstruction. The three selectors each pick a frame from the burst, that frame is
moved to the front, and the burst goes through Burstormer. Algorithm 3 instead builds a new reference from the
frame-0 output and runs the model a second time.

```mermaid
flowchart LR
    IN["BurstSR burst<br/>14 RAW frames<br/>packed RGGB 4×80×80"]
    GT["DSLR ground truth<br/>registered to frame 0"]

    subgraph B0["Baseline"]
        direction LR
        A0["Frame 0"] --> R0["Reorder:<br/>frame 0 first"] --> M0["Burstormer"] --> O0["Frame-0<br/>output"]
    end

    subgraph B1["Algorithm 1: GBRS"]
        direction LR
        A1["Pick the frame with the<br/>strongest coherent gradients"] --> R1["Reorder:<br/>chosen frame first"] --> M1["Burstormer"] --> O1["GBRS<br/>output"]
    end

    subgraph B2["Algorithm 2"]
        direction LR
        A2["Pick the central,<br/>exposure-consistent frame"] --> R2["Reorder:<br/>chosen frame first"] --> M2["Burstormer"] --> O2["Algorithm 2<br/>output"]
    end

    subgraph B3["Algorithm 3"]
        direction LR
        P3["Frame-0 output →<br/>pseudo-RAW"] --> BL["Blend with frame 0<br/>α = 0.25"] --> M3["Burstormer<br/>second pass"] --> O3["Algorithm 3<br/>output"]
    end

    IN --> A0
    IN --> A1
    IN --> A2
    O0 --> P3
    IN -->|"frames 1-13 unchanged"| BL

    SC["Shift control<br/>move back to frame 0's view,<br/>score against ground truth"]
    SR["Same-reference comparison<br/>over the shared region"]
    O0 --> SC
    O1 --> SC
    O2 --> SC
    O0 --> SR
    O3 --> SR
    GT --> SC
    GT --> SR
    SC --> CSV[("per_burst.csv<br/>PSNR · SSIM · LPIPS gain<br/>vs frame 0, per method")]
    SR --> CSV
```

`Track_2_evaluation.py` runs this whole pipeline for each burst. If two selectors pick the same frame, the model runs
once for that frame and both methods share the output. GBRS and Algorithm 2 outputs are scored against the frame-0
output with the shift control. Algorithm 3 keeps frame 0's viewpoint, so it is compared with the frame-0 output
directly, over the region both share.

Inside each Burstormer box, the network is unchanged:

```mermaid
flowchart LR
    B["Burst,<br/>reference first"] --> F["Feature<br/>extraction"] --> AL["Deformable alignment<br/>to the reference"] --> FU["Burst feature<br/>fusion"] --> UP["Progressive<br/>upsampling ×8"] --> O["RGB<br/>3×640×640"]
```

The full network is shown in [block_diagram.png](block_diagram.png).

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
   ([docs/BURSTSR_TRAINING.md](docs/BURSTSR_TRAINING.md)). The PWC-Net [8] weights used for metric alignment are in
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

- Lana Zgonjanin: 
- Stanley Cao: 
- Victoria Kreinin: 

Questions: lana.zgonjanin@mail.utoronto.ca

## References

1. A. Dudhane, S. W. Zamir, S. Khan, F. S. Khan, M.-H. Yang, "Burstormer: Burst Image Restoration and Enhancement
   Transformer," *CVPR*, 2023. [arXiv:2304.01194](https://arxiv.org/abs/2304.01194). The architecture and code this
   project uses.
2. G. Bhat, M. Danelljan, L. Van Gool, R. Timofte, "Deep Burst Super-Resolution," *CVPR*, 2021. The BurstSR dataset.
3. X. Zhu, P. Milanfar, "Automatic Parameter Selection for Denoising Algorithms Using a No-Reference Measure of Image
   Content," *IEEE Transactions on Image Processing*, 19(12):3116–3132, 2010.
   [doi:10.1109/TIP.2010.2052820](https://doi.org/10.1109/TIP.2010.2052820). Basis of Algorithm 1.
4. A. Buades, O. Martorell, M. Sánchez-Beeckman, "Joint denoising and HDR for RAW video sequences,"
   [arXiv:2201.07066](https://arxiv.org/abs/2201.07066), 2022. Basis of Algorithm 2's brightness criterion: the
   middle-exposed reference and exposure normalisation (Sec. 3.2). Its well-exposedness weight (Sec. 4) was tested and
   dropped.
5. S. W. Hasinoff, D. Sharlet, R. Geiss, A. Adams, J. T. Barron, F. Kainz, J. Chen, M. Levoy, "Burst photography for
   high dynamic range and low-light imaging on mobile cameras," *ACM Transactions on Graphics (SIGGRAPH Asia)*,
   35(6), 2016. HDR+, reference choice within the burst.
6. C. Saharia, J. Ho, W. Chan, T. Salimans, D. J. Fleet, M. Norouzi, "Image Super-Resolution via Iterative
   Refinement," [arXiv:2104.07636](https://arxiv.org/abs/2104.07636), 2021. Background for Algorithm 3.
7. V. Bannore, L. Swierkowski, "An Iterative Approach to Image Super-Resolution," *Intelligent Information
   Processing III (IFIP IIP)*, 2006. Background for Algorithm 3.
8. D. Sun, X. Yang, M.-Y. Liu, J. Kautz, "PWC-Net: CNNs for Optical Flow Using Pyramid, Warping, and Cost Volume,"
   *CVPR*, 2018. Alignment used inside the BurstSR metric.

BibTeX for Burstormer, from its authors:

    @article{dudhane2023burstormer,
              title={Burstormer: Burst Image Restoration and Enhancement Transformer},
              author={Dudhane, Akshay and Zamir, Syed Waqas and Khan, Salman and Khan, Fahad Shahbaz and Yang, Ming-Hsuan},
              journal={arXiv preprint arXiv:2304.01194},
              year={2023}
            }

Burstormer's code is based on the [NTIRE21_BURSTSR](https://github.com/goutamgmb/NTIRE21_BURSTSR) toolbox.
