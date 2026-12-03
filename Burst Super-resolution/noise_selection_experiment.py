"""Issue #12: does reference-frame selection help more when the input burst is noisy or blurry?

Real BurstSR val bursts are damaged on purpose, then every selector chooses its reference from the damaged burst,
exactly as it would in use. Burstormer is run with each of the 14 frames as the reference, so every frame gets a
shift-corrected gain over frame 0 (the v2 reverse shift control, `shift_control.evaluate_reference_pair`, the same
numbers `Track_2_evaluation.py` reports). A selector's gain on a burst is the gain of the frame it picks, which also
gives the oracle (best frame per burst, uses ground truth) and fixed-frame baselines for free.

Conditions (--conditions):
    clean          no damage
    noise_all_X    shot + read noise at shot level X on every frame (robustness_sweep.degrade). Every frame is
                   equally bad, so a selector cannot find a cleaner frame; this asks whether the reference matters
                   more once the input is noisy
    blur_all_X     Gaussian blur, sigma X packed raw pixels, on every frame
    noise_mixed    each frame gets its own noise level, log-uniform in [NOISE_MIXED_RANGE]: some frames are much
                   cleaner than others, as with gain changes or a flickering light. Frame 0 is as likely to be bad
                   as any other frame
    blur_mixed     each frame gets its own blur sigma, uniform in [BLUR_MIXED_RANGE]: handheld shake that varies
                   from frame to frame
The random draws depend only on the seed and the burst, so every selector sees the same damaged burst.

The metric colour-matches with the clean burst, so it scores the reconstruction, not the damage to the colour
reference (as in robustness_sweep.py). Algorithm 3 is scored in frame 0's view against the frame-0 output on the
same damaged burst (`evaluate_same_reference_pair`).

Outputs in --out_dir: per_frame.csv (every reference, every burst and condition), per_burst.csv (one row per
selector), summary.csv / summary.txt (mean gain with 95% bootstrap intervals) and frame0_absolute.csv (frame-0 PSNR,
SSIM, LPIPS per condition, to show how much each damage costs).

Example (from Burst Super-resolution/):
    python noise_selection_experiment.py --bursts_file ./splits/test.txt --limit 20 \
        --out_dir ./Results/Real/noise_selection_test20
"""

import argparse
import csv
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import torch

from datasets.burstsr_dataset import BurstSRDataset
from pwcnet.pwcnet import PWCNet
from reference_frame_sweep import NUM_FRAMES, FastAlignedMetrics, load_model, select_bursts, set_seed
from reference_selection import reorder_burst, select_reference_frame
from reference_selection.algorithm3 import FINAL_ALPHA, build_synthetic_reference_burst
from robustness_sweep import degrade
from shift_control import bootstrap, evaluate_reference_pair, evaluate_same_reference_pair

DEFAULT_CONDITIONS = ['clean', 'noise_all_0.001', 'noise_all_0.003', 'noise_all_0.01', 'blur_all_1',
                      'noise_mixed', 'blur_mixed']
NOISE_MIXED_RANGE = (3e-4, 3e-2)
BLUR_MIXED_RANGE = (0.0, 2.0)
SELECTORS = ['frame0', 'gbrs', 'algorithm2']   # pick a frame from the damaged burst
FIXED_MIDDLE = 7                               # fixed-frame baseline in the middle of the burst
METRICS = ['psnr', 'ssim', 'lpips']
GAIN_KEYS = {'psnr': 'psnr_gain_vs_frame0', 'ssim': 'ssim_gain_vs_frame0', 'lpips': 'lpips_improvement_vs_frame0'}


def damage(burst: torch.Tensor, condition: str, gen: torch.Generator) -> Tuple[torch.Tensor, List[float]]:
    """Damaged copy of burst [1, N, 4, H, W] and the damage level of each frame (0 = untouched)."""
    n = burst.shape[1]
    if condition == 'clean':
        return burst, [0.0] * n
    if condition.startswith(('noise_all_', 'blur_all_')):
        kind, level = condition.split('_all_')
        level = float(level)
        return degrade(burst, kind, level, gen), [level] * n
    if condition in ('noise_mixed', 'blur_mixed'):
        u = torch.rand(n, generator=gen, device=burst.device).tolist()
        if condition == 'noise_mixed':
            lo, hi = map(math.log, NOISE_MIXED_RANGE)
            levels = [math.exp(lo + x * (hi - lo)) for x in u]
            kind = 'noise'
        else:
            lo, hi = BLUR_MIXED_RANGE
            levels = [lo + x * (hi - lo) for x in u]
            kind = 'blur'
        out = burst.clone()
        for i, level in enumerate(levels):
            if level > 0:
                out[:, i:i + 1] = degrade(burst[:, i:i + 1], kind, level, gen)
        return out, levels
    raise ValueError(f'Unknown condition {condition}')


def load_finished(out_dir: str, conditions: List[str], n_methods: int):
    """Rows of the bursts a previous run finished under every condition; partly finished bursts are dropped."""
    def read(fname):
        path = os.path.join(out_dir, fname)
        if not os.path.exists(path):
            return []
        with open(path, newline='') as f:
            return [{k: (v if k in ('burst', 'condition', 'method', 'ref') else float(v)) for k, v in r.items()}
                    for r in csv.DictReader(f)]
    frame_rows, burst_rows, abs_rows = read('per_frame.csv'), read('per_burst.csv'), read('frame0_absolute.csv')
    count = defaultdict(int)
    for r in burst_rows:
        if r['condition'] in conditions:
            count[r['burst']] += 1
    done = {b for b, c in count.items() if c == len(conditions) * n_methods}
    keep = lambda rows: [r for r in rows if r['burst'] in done and r['condition'] in conditions]
    for rows in (frame_rows, burst_rows):
        for r in rows:
            r['ref'] = int(r['ref']) if r['ref'] != '' else ''
    return keep(frame_rows), keep(burst_rows), keep(abs_rows), done


def summarise(per_burst: List[Dict], conditions: List[str], methods: List[str]) -> List[Dict]:
    by = defaultdict(list)
    for r in per_burst:
        by[(r['condition'], r['method'])].append(r)
    out = []
    for cond in conditions:
        for method in methods:
            rows = by[(cond, method)]
            if not rows:
                continue
            entry = {'condition': cond, 'method': method, 'n_bursts': len(rows)}
            for m in METRICS:
                x = np.array([r[f'{m}_gain'] for r in rows], dtype=float)
                lo, hi = bootstrap(x)
                entry[f'{m}_gain'] = float(x.mean())
                entry[f'{m}_lo'], entry[f'{m}_hi'] = lo, hi
            psnr = np.array([r['psnr_gain'] for r in rows], dtype=float)
            entry['wins'], entry['losses'] = int((psnr > 1e-9).sum()), int((psnr < -1e-9).sum())
            entry['frame_damage'] = float(np.mean([r['frame_damage'] for r in rows]))
            out.append(entry)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description='Reference selection on noisy / blurry bursts (issue #12)')
    parser.add_argument('--weights', default='./Trained_models/Real/burstormer_burstsr_train.pth', type=str)
    parser.add_argument('--data_root', default='./burstsr_dataset', type=str)
    parser.add_argument('--pwcnet', default='./pwcnet/pwcnet-network-default.pth', type=str)
    parser.add_argument('--bursts_file', default='./splits/test.txt', type=str)
    parser.add_argument('--limit', default=20, type=int, help='Number of bursts, spread across scenes')
    parser.add_argument('--conditions', default=DEFAULT_CONDITIONS, nargs='+')
    parser.add_argument('--out_dir', default='./Results/Real/noise_selection', type=str)
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', action='store_true',
                        help='Keep the bursts already finished in --out_dir and run only the rest')
    parser.add_argument('--max_new', default=None, type=int,
                        help='Run at most this many new bursts, then write the summary (use with --resume)')
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(50)

    alignment_net = PWCNet(load_pretrained=True, weights_path=args.pwcnet).cuda()
    metrics = FastAlignedMetrics(alignment_net)
    model = load_model(args.weights)
    dataset = BurstSRDataset(root=args.data_root, split='val', burst_size=NUM_FRAMES, crop_sz=80,
                             random_flip=False, ref_id=0, shuffle_frames=False)
    indices = select_bursts(dataset.burst_list, args.bursts_file, args.limit)
    gen = torch.Generator(device='cuda')

    frame_rows, burst_rows, abs_rows = [], [], []
    methods = SELECTORS + ['algorithm3', f'frame{FIXED_MIDDLE}', 'oracle']
    done = set()
    if args.resume:
        frame_rows, burst_rows, abs_rows, done = load_finished(args.out_dir, args.conditions, len(methods))
        print(f'Resuming: {len(done)} bursts already finished', flush=True)
    start = time.time()
    n_new = 0
    for n_done, idx in enumerate(indices):
        if dataset.burst_list[idx] in done:
            continue
        if args.max_new is not None and n_new >= args.max_new:
            break
        n_new += 1
        burst, gt, _, _, name = dataset[idx]
        burst, gt = burst[None].cuda(), gt[None].cuda()
        for ci, cond in enumerate(args.conditions):
            gen.manual_seed(args.seed * 1000003 + idx * 101 + ci)
            bad, levels = damage(burst, cond, gen)

            with torch.no_grad():
                outputs = {k: model(reorder_burst(bad, k)).clamp(0.0, 1.0) for k in range(NUM_FRAMES)}
                # Shift-corrected gain of every reference over frame 0; colour-matched with the clean burst
                gains = {k: evaluate_reference_pair(outputs, k, burst, gt, metrics, alignment_net)
                         for k in range(NUM_FRAMES)}
                alg3_out = model(build_synthetic_reference_burst(bad, outputs[0], FINAL_ALPHA)).clamp(0.0, 1.0)
                alg3 = evaluate_same_reference_pair(outputs[0], alg3_out, burst, gt, metrics)
                p0, s0, l0 = metrics(outputs[0], gt, burst)
            abs_rows.append({'burst': name, 'condition': cond, 'psnr': p0, 'ssim': s0, 'lpips': l0})

            for k in range(NUM_FRAMES):
                frame_rows.append({'burst': name, 'condition': cond, 'ref': k, 'frame_damage': levels[k],
                                   **{f'{m}_gain': gains[k][GAIN_KEYS[m]] for m in METRICS}})

            bad_cpu = bad.cpu()  # algorithm2 converts to numpy without moving to the CPU first
            picks = {s: select_reference_frame(bad_cpu, s) for s in SELECTORS}
            picks[f'frame{FIXED_MIDDLE}'] = FIXED_MIDDLE
            picks['oracle'] = max(range(NUM_FRAMES), key=lambda k: gains[k]['psnr_gain_vs_frame0'])
            for method in methods:
                if method == 'algorithm3':
                    row = {'ref': '', 'frame_damage': levels[0], **{f'{m}_gain': alg3[GAIN_KEYS[m]] for m in METRICS}}
                else:
                    k = picks[method]
                    row = {'ref': k, 'frame_damage': levels[k],
                           **{f'{m}_gain': gains[k][GAIN_KEYS[m]] for m in METRICS}}
                burst_rows.append({'burst': name, 'condition': cond, 'method': method, **row})
            print(f'[{n_done + 1}/{len(indices)}] {name} {cond:>16}: frame0 {p0:.2f} dB | '
                  + ' '.join(f'{s} {picks[s]}:{gains[picks[s]]["psnr_gain_vs_frame0"]:+.2f}'
                             for s in ['gbrs', 'algorithm2', 'oracle'])
                  + f' | alg3 {alg3["psnr_gain_vs_frame0"]:+.2f}  ({time.time() - start:.0f}s)', flush=True)

        for fname, rows in (('per_frame.csv', frame_rows), ('per_burst.csv', burst_rows),
                            ('frame0_absolute.csv', abs_rows)):
            with open(os.path.join(args.out_dir, fname), 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    summary = summarise(burst_rows, args.conditions, methods)
    with open(os.path.join(args.out_dir, 'summary.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)

    absolute = defaultdict(list)
    for r in abs_rows:
        absolute[r['condition']].append(r['psnr'])
    n_bursts = len({r['burst'] for r in burst_rows})
    lines = [f'Gain over frame 0 on the same damaged burst, shift-corrected; {n_bursts} bursts from '
             f'{args.bursts_file}. PSNR in dB, SSIM and LPIPS x1e-3, 95% bootstrap over bursts. '
             'frame_damage: mean damage level of the frame used as reference.', '']
    for cond in args.conditions:
        lines.append(f'{cond}  (frame-0 PSNR {np.mean(absolute[cond]):.2f} dB)')
        for s in (s for s in summary if s['condition'] == cond):
            lines.append(f'  {s["method"]:>11}  PSNR {s["psnr_gain"]:+.3f} [{s["psnr_lo"]:+.3f}, {s["psnr_hi"]:+.3f}]'
                         f'  SSIM {1e3 * s["ssim_gain"]:+.3f}  LPIPS {1e3 * s["lpips_gain"]:+.3f}'
                         f'  W/L {s["wins"]}/{s["losses"]}  frame_damage {s["frame_damage"]:.4g}')
        lines.append('')
    text = '\n'.join(lines)
    with open(os.path.join(args.out_dir, 'summary.txt'), 'w') as f:
        f.write(text)
    print('\n' + text)


if __name__ == '__main__':
    main()
