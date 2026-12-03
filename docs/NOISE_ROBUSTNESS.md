# Reference selection on noisy and blurry bursts (issue #12)

Question: do the reference-selection algorithms help more when the input burst is noisy or blurry?

Raw outputs: [logs/noise_selection_2026-12-03/](logs/noise_selection_2026-12-03/). Script:
`Burst Super-resolution/noise_selection_experiment.py`. Model: `burstormer_burstsr_train.pth`.

## Summary

- **Selection only pays off when the frames differ in quality.** When every frame has the same noise or blur, GBRS
  and algorithm 2 gain no more than on clean bursts (about +0.1 dB or less). At heavy noise (0.01) they lose
  0.2-0.4 dB, with intervals that include zero. A fixed middle frame does the same or worse.
- **When the noise varies from frame to frame, both selectors gain about 15 times more than on clean bursts:** GBRS
  +1.65 dB, algorithm 2 +1.55 dB, against +2.19 dB for a perfect choice. Both intervals exclude zero.
- **When the blur varies from frame to frame, GBRS is clearly best:** +1.50 dB, against +0.31 dB for algorithm 2,
  which never picked one of the 3 sharpest frames.
- **Algorithm 3 is the only method that improves with uniform noise:** +0.63 dB at noise 0.01 (17 of 20 bursts),
  about as much as a perfect choice of frame (+0.65 dB). Feeding the reconstruction back in as the reference acts
  as a denoiser. On clean bursts it loses 0.10 dB.

## Setup

20 test bursts (`splits/test.txt`, spread across scenes). Each burst is damaged under 7 conditions. Every selector
then chooses its reference from the damaged burst, as it would in use. Burstormer is run with each of the 14 frames
as the reference, and every frame gets a shift-corrected gain over frame 0 on the same damaged burst. The
correction is the v2 reverse shift control (`shift_control.evaluate_reference_pair`), the same numbers
`Track_2_evaluation.py` reports. A selector's gain is the gain of the frame it picks, which also gives the oracle
(the best frame per burst by PSNR, which uses ground truth) and a fixed-frame baseline. The metric colour-matches
with the clean burst, so it scores the reconstruction, not the damage to its own colour reference. Algorithm 3
(alpha 0.25) is scored in frame 0's view against the frame-0 output on the same damaged burst.

| Condition | Damage | Frame-0 PSNR (dB) |
|---|---|---|
| clean | none | 49.16 |
| noise_all_0.001 / 0.003 / 0.01 | shot + read noise at that shot level on every frame (`robustness_sweep.degrade`) | 48.02 / 47.02 / 43.57 |
| blur_all_1 | Gaussian blur, sigma 1 packed raw pixel, on every frame | 42.54 |
| noise_mixed | each frame its own shot level, log-uniform in [0.0003, 0.03] | 45.39 |
| blur_mixed | each frame its own blur sigma, uniform in [0, 2] (handheld shake) | 44.19 |

In the mixed conditions frame 0 is as likely to be badly damaged as any other frame. The random draws depend only
on the seed and the burst, so every method sees the same damaged burst.

## Results

PSNR gain over frame 0 (dB), 95% bootstrap over the 20 bursts. SSIM and LPIPS are in
[summary.txt](logs/noise_selection_2026-12-03/summary.txt).

| Condition | GBRS | Algorithm 2 | Algorithm 3 | Fixed frame 7 | Oracle |
|---|---|---|---|---|---|
| clean | +0.10 [+0.02, +0.19] | +0.10 [+0.00, +0.20] | -0.10 [-0.16, -0.04] | +0.08 [-0.00, +0.17] | +0.29 |
| noise_all_0.001 | +0.07 [-0.11, +0.25] | +0.11 [+0.00, +0.26] | -0.05 [-0.11, +0.01] | +0.11 [-0.01, +0.26] | +0.36 |
| noise_all_0.003 | +0.03 [-0.12, +0.17] | +0.01 [-0.11, +0.13] | -0.01 [-0.09, +0.07] | +0.05 [-0.07, +0.16] | +0.42 |
| noise_all_0.01 | -0.37 [-1.05, +0.12] | -0.20 [-0.83, +0.29] | **+0.63 [+0.29, +1.00]** | -0.66 [-1.62, +0.13] | +0.65 |
| blur_all_1 | +0.02 [-0.03, +0.07] | -0.04 [-0.12, +0.03] | -0.02 [-0.08, +0.03] | -0.09 [-0.15, -0.03] | +0.18 |
| **noise_mixed** | **+1.65 [+0.55, +2.95]** | **+1.55 [+0.41, +2.89]** | +0.46 [-0.02, +1.03] | +0.45 [-0.39, +1.30] | +2.19 |
| **blur_mixed** | **+1.50 [+0.40, +2.68]** | +0.31 [-0.73, +1.39] | +0.58 [+0.28, +0.94] | +0.58 [-0.69, +1.91] | +3.33 |

Did the selector find a clean frame? Rank of the picked frame's damage among the 14 frames (0 = least damaged):

| | Frame 0 | GBRS | Algorithm 2 | Frame 7 | Oracle |
|---|---|---|---|---|---|
| noise_mixed: mean rank | 6.7 | **1.0** | 4.8 | 6.5 | 3.9 |
| noise_mixed: one of the 3 cleanest | 5/20 | **19/20** | 6/20 | 3/20 | 10/20 |
| blur_mixed: mean rank | 7.3 | 4.5 | 7.3 | 7.0 | 1.2 |
| blur_mixed: one of the 3 sharpest | 4/20 | 12/20 | **0/20** | 2/20 | 17/20 |

### What this shows

- **Noise across the whole burst:** with every frame equally noisy there is no cleaner frame to find. Moving the
  reference to the middle of the burst (most of algorithm 2's clean gain) stops helping as the noise grows. At 0.01
  the differences between references become large in both directions and no selector is reliable.
- **Uneven noise:** GBRS almost always finds the cleanest frame. Algorithm 2 does not (mean rank 4.8), but it still
  gains as much, because it combines avoiding noisy frames with centrality. The oracle's pick is often not the
  cleanest frame either (10 of 20 in the 3 cleanest): below a certain noise level, position in the burst matters
  more than the last bit of noise.
- **Uneven blur: algorithm 2's weak spot.** Its health gate excludes a frame only when its consistency cost is 30%
  above the burst median. When half the frames are blurred, the median itself is high. Blur also removes noise,
  which makes a blurred frame look more consistent with its neighbours. Centrality then decides, and the pick
  is about as blurred as a random frame. Its worst burst lost 5.4 dB. The earlier damage test
  ([ALGORITHM2.md](ALGORITHM2.md#damaged-frames)) blurred a single frame, where the gate works (71-79 of 80 avoided
  at sigma 1-2), so it did not show this.
- **GBRS is not risk-free either.** In blur_mixed it lost more than 0.5 dB on 4 of 20 bursts (worst -2.84 dB, on
  0120_0005, where it picked a frame at the far end of the burst). Algorithm 2 lost more than 0.5 dB on 5 of 20.
- **Algorithm 3 helps when the input is noisy and hurts when it is clean.** Its gain rises from -0.10 dB (clean) to
  +0.63 dB (noise 0.01). It also gains in blur_mixed (+0.58 dB, 17 of 20 bursts). It is the only method whose
  interval excludes zero under uniform heavy noise.

### Possible follow-ups

- Algorithm 2 could add a sharpness term (for example GBRS's Q score) relative to the sharpest frames, not to the
  median, so that uneven blur is caught.
- Combining selection with algorithm 3 (pick the frame, then refine) was not tested.

## Limits

- 20 bursts, one random draw per burst and condition. The mixed conditions vary a lot between bursts (intervals
  of about ±1 dB).
- The damage is synthetic. Real bursts rarely vary this much within a burst. The mixed conditions are a stress test
  of whether a selector can tell frames apart, not an estimate of typical gains.
- The oracle picks by PSNR, so it is not the best on SSIM and LPIPS (algorithm 3 beats it on LPIPS at noise 0.01).
- The shift correction is an estimate (RMSE 0.03-0.13 dB, [SHIFT_CONTROL.md](SHIFT_CONTROL.md)). That is small next
  to the gains in the mixed conditions.

## Commands

From `Burst Super-resolution/` (about 2 minutes per burst on an RTX 4070 SUPER):

```
python noise_selection_experiment.py --bursts_file ./splits/test.txt --limit 20 \
    --out_dir ./Results/Real/noise_selection_test20
# continue an interrupted run, at most N new bursts per call:
python noise_selection_experiment.py --bursts_file ./splits/test.txt --limit 20 \
    --out_dir ./Results/Real/noise_selection_test20 --resume --max_new 2
```
