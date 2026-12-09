# ReFrame: Reference-Frame Selection and Refinement for Burst Super-Resolution

**Stanley Cao, Victoria Kreinin, and Lana Zgonjanin**

*University of Toronto · CSC2529: Computational Imaging · Fall 2026*

[Research Report (PDF)](REPORT.pdf) | [Research Poster (PDF)](POSTER.pdf)

ReFrame builds on the original [Burstormer](https://github.com/akshaydudhane16/Burstormer) implementation (Dudhane et al., CVPR 2023) for real-world burst super-resolution on [BurstSR](https://github.com/goutamgmb/deep-burst-sr). Burstormer uses the first frame of a burst to guide alignment and reconstruction, even when another frame may offer better sharpness, exposure, or alignment. We investigate whether selecting or refining the reference improves reconstruction without changing the network architecture or retraining it for each method.

## Methods

| Method | Description | Implementation (from repository root) |
|---|---|---|
| Baseline | Use frame 0 as the reference. | [`Burst Super-resolution/Track_2_evaluation.py`](Burst%20Super-resolution/Track_2_evaluation.py) |
| A1: Gradient-Based Reference Selection (GBRS) | Select the frame with the strongest coherent gradients, using the image-content measure of Zhu and Milanfar. | [`Burst Super-resolution/reference_selection/algorithm1.py`](Burst%20Super-resolution/reference_selection/algorithm1.py) |
| A2: Central, exposure-consistent selection | Select a reliable frame near the centre of the burst's motion with consistent brightness. | [`Burst Super-resolution/reference_selection/algorithm2.py`](Burst%20Super-resolution/reference_selection/algorithm2.py) |
| A3: Iterative reference refinement | Convert the first reconstruction to pseudo-RAW, blend it with frame 0 (25% synthetic, 75% original), and reconstruct the modified burst in a second pass. | [`Burst Super-resolution/reference_selection/algorithm3.py`](Burst%20Super-resolution/reference_selection/algorithm3.py) |

A1 and A2 move the selected reference to the first position, preserving the order of the other 13 frames. A3 replaces only frame 0 with the blended reference. All methods use the same trained checkpoint and require no ground truth during inference.

BurstSR ground truth is registered to frame 0. Changing the reference can shift the output and affect its score. We use reverse shift control to align alternative-reference outputs back to frame 0 and evaluate both reconstructions on their shared valid region. A3 retains the original viewpoint and uses a same-reference comparison.

See [ALGORITHMS.md](ALGORITHMS.md), [docs/SHIFT_CONTROL.md](docs/SHIFT_CONTROL.md), and the report for details.

## Architecture and data flow

Each method produces its own reconstruction. Algorithms 1 and 2 each select a frame from the burst, move it to the front, and pass the reordered burst through Burstormer. Algorithm 3 instead blends the original reference with a synthetic RAW frame generated from the frame-0 reconstruction and runs the model a second time.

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

[`Burst Super-resolution/Track_2_evaluation.py`](Burst%20Super-resolution/Track_2_evaluation.py) runs this whole pipeline for each burst. If both selectors choose the same reference frame, the model runs only once for that frame, and both methods share the reconstruction. The outputs of Algorithms 1 and 2 are compared against the frame-0 reconstruction using reverse shift control. Algorithm 3 preserves frame 0's viewpoint, allowing a direct comparison with the baseline over their shared valid region.

Inside each Burstormer box, the network is unchanged:

```mermaid
flowchart LR
    B["Burst,<br/>reference first"] --> F["Feature<br/>extraction"] --> AL["Deformable alignment<br/>to the reference"] --> FU["Burst feature<br/>fusion"] --> UP["Progressive<br/>upsampling ×8"] --> O["RGB<br/>3×640×640"]
```

## Results

Our selected checkpoint achieves 47.97 dB mean PSNR over 882 validation bursts, compared with 42.25 dB for bilinear interpolation of frame 0.

Mean gains relative to frame 0 are shown below. Positive values indicate improvement; `*` marks changes with 95% confidence intervals excluding zero.

| Evaluation | Method | PSNR (dB) | SSIM (×10⁻³) | LPIPS reduction (×10⁻³) |
|---|---|---:|---:|---:|
| Held-out (40 bursts) | A1 | +0.059* | +0.019 | +0.928* |
| | A2 | +0.127* | +0.217* | +1.369* |
| High-motion (25 bursts) | A1 | −0.100 | −0.412 | +0.126 |
| | A2 | +0.076 | +0.038 | +1.030 |
| | A3 | −0.103* | −0.208 | +0.659* |

Fixed intermediate frames are competitive on clean bursts. Under mixed noise, A1 and A2 gain 1.65 and 1.55 dB, respectively; A1 gains 1.50 dB under mixed blur. A3 gains 0.63 dB under uniform heavy noise. These gains are measured against frame 0 on the same degraded burst.

The six visual comparisons in [REPORT.pdf](REPORT.pdf) show that metric gains can coexist with local distortion, blur, or missing coverage. No single reference strategy consistently performs best across all conditions.

## Setup

The recorded experiment environment is Windows 11, Python 3.14, and an NVIDIA RTX 4070 SUPER. A CUDA-capable NVIDIA GPU and compatible driver are required for model inference, training, and aligned evaluation. The dataset and model weights must be downloaded separately.

Clone the repository and enter the real BurstSR folder:

```bash
git clone https://github.com/lzgonja/burstormer-optimization.git
cd burstormer-optimization
cd "Burst Super-resolution"
python -m venv .venv
```

If you downloaded the repository as a ZIP, extract it and enter `Burst Super-resolution/` instead. Activate the environment using `.venv\Scripts\Activate.ps1` (Windows PowerShell) or `source .venv/bin/activate` (Linux/macOS).

Install CUDA-enabled PyTorch and the dependencies from [`Burst Super-resolution/requirements-ref-frame.txt`](Burst%20Super-resolution/requirements-ref-frame.txt):

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-ref-frame.txt
```

Keep the pinned ExifRead version for dataset metadata compatibility. LPIPS may download pretrained feature-network weights on first use.

### Dataset and weights

For evaluation only, download `val.zip` from the [BurstSR dataset folder](https://drive.google.com/drive/folders/1A8FytFrYP-y7pZZhfFxVRzEPwcKl-Cp7) and extract it into `Burst Super-resolution/burstsr_dataset/`. To download both training and validation data, run the following from `Burst Super-resolution/`:

```bash
python scripts/download_burstsr_dataset.py .
```

Download `burstormer_burstsr_train.pth` (selected checkpoint, step 10,000) from the [t02-burstsr-v1 release](https://github.com/lzgonja/burstormer-optimization/releases/tag/t02-burstsr-v1). Download the [default PWC-Net weights](https://content.sniklaus.com/github/pytorch-pwc/network-default.pytorch), as listed in [`Burst Super-resolution/pwcnet/download.bash`](Burst%20Super-resolution/pwcnet/download.bash), and rename the file to `pwcnet-network-default.pth`.

The required layout, relative to the repository root, is:

```text
Burst Super-resolution/
├── burstsr_dataset/
│   ├── val/
│   └── train/                           # only for training
├── Trained_models/Real/
│   └── burstormer_burstsr_train.pth
└── pwcnet/
    └── pwcnet-network-default.pth
```

## Running

All Python commands below run from `Burst Super-resolution/`, not the repository root.

```bash
python Track_2_evaluation.py --limit 1          # one validation burst, all methods
python Track_2_evaluation.py                    # all validation bursts
python Track_2_evaluation.py --skip_algorithm3  # baseline, A1, and A2 only
```

Use `--selection_file <path>` to evaluate specific burst IDs and `--result_dir <path>` to change the output directory. By default, outputs are saved under `Burst Super-resolution/Results/Real/Testing Phase/`:

- `per_burst.csv`: reference indices and PSNR, SSIM, and LPIPS gains.
- `Visualizations/<burst>/`: ground truth, reconstructions, and side-by-side comparisons.
- `Dataset_Metric_Plots/`: aggregate metric plots and summary CSV.

## Reproducing the report

The commands below use the archived burst lists and the selected checkpoint. Each writes to a separate output directory.

**Held-out reference selection (40 bursts):**

```bash
python Track_2_evaluation.py --skip_algorithm3 --selection_file ../docs/logs/algorithm2_central_2026-11-27/track2_test_40_per_burst.csv --result_dir ./Results/Real/held_out
```

The saved 14-reference sweep also allows selectors, fixed references, and the ground-truth oracle to be scored without new model predictions:

```bash
python score_ref_selectors.py --labels ../docs/logs/shift_control_all_metrics_2026-11-24/test_40_bursts/per_burst.csv
```

**High-motion evaluation (25 bursts):**

```bash
python Track_2_evaluation.py --selection_file ../docs/high_motion/burst_list.csv --result_dir ./Results/Real/high_motion
```

The exact evaluated IDs and original numerical results are in [docs/high_motion/](docs/high_motion/). The original selection ranked bursts by independently moving block fraction after camera-motion compensation, with at most two bursts per scene. The repository's motion-ranking script uses a different score, so use the saved list to reproduce this experiment.

**Noise and blur (20 held-out bursts):**

```bash
python noise_selection_experiment.py --bursts_file ./splits/test.txt --limit 20 --out_dir ./Results/Real/noise_selection_test20
```

**Other experiments and saved logs:**

| Experiment | Reproduction instructions and results |
|---|---|
| Checkpoint training and evaluation | [docs/BURSTSR_TRAINING.md](docs/BURSTSR_TRAINING.md) |
| Initial reference-frame sweep | [docs/REFERENCE_FRAME_SWEEP.md](docs/REFERENCE_FRAME_SWEEP.md) |
| Reverse shift control and known-answer validation | [docs/SHIFT_CONTROL.md](docs/SHIFT_CONTROL.md), [docs/SHIFT_CONTROL_VALIDATION.md](docs/SHIFT_CONTROL_VALIDATION.md) |
| Held-out selector comparisons | [docs/ALGORITHM2.md](docs/ALGORITHM2.md) |
| Noise and blur | [docs/NOISE_ROBUSTNESS.md](docs/NOISE_ROBUSTNESS.md) |

Training requires the original real-data Burstormer weights at `Burst Super-resolution/Trained_models/Real/burstormer_real.pth` (see the [upstream real-data checkpoint link](Burst%20Super-resolution/Readme.md)). The selected and final checkpoint comparisons are archived in [docs/logs/burstsr_train_2026-11-21/summary.csv](docs/logs/burstsr_train_2026-11-21/summary.csv). All dated logs are under [docs/logs/](docs/logs/).

## Repository layout

```text
Burst Super-resolution/          # ReFrame implementation (real BurstSR)
├── reference_selection/         # A1, A2, A3, and shared interface
├── Track_2_evaluation.py        # Main evaluation pipeline
├── Track_2_visualization.py     # Visual comparisons
├── shift_control.py             # Reference-dependent scoring
├── shift_geometry.py            # Geometry and warping
├── shift_control_benchmark.py   # Known-answer validation
├── reference_frame_sweep.py     # All-reference evaluation
├── score_ref_selectors.py       # Selector and oracle comparisons
├── noise_selection_experiment.py
├── finetune_real.py
├── evaluate_checkpoints.py
├── Network_Real_burstSR.py      # Burstormer network
├── datasets/, utils/, pwcnet/   # Data, metrics, and optical flow
└── splits/, tests/              # Dataset splits and unit tests
docs/                            # Experiment notes and logs
ALGORITHMS.md                    # Detailed method descriptions
POSTER.pdf
REPORT.pdf
```

`Burst De-noising/` and `Burst Enhancement/` contain inherited Burstormer code not used in ReFrame.

## References and acknowledgements

ReFrame builds on [Burstormer (Dudhane et al., CVPR 2023)](https://arxiv.org/abs/2304.01194), itself based on the [NTIRE21_BURSTSR toolbox](https://github.com/goutamgmb/NTIRE21_BURSTSR). The reference-selection methods draw on Zhu and Milanfar (2010), Buades et al. (2022), and HDR+ (Hasinoff et al., 2016). Iterative refinement draws on Saharia et al. (2021) and Bannore and Swierkowski (2006). Aligned evaluation uses PWC-Net (Sun et al., 2018), SSIM, and LPIPS. Full citations are in [REPORT.pdf](REPORT.pdf) and [ALGORITHMS.md](ALGORITHMS.md). See [LICENSE](LICENSE) and the [PWC-Net documentation](Burst%20Super-resolution/pwcnet/README.md) for attribution and licensing information.
