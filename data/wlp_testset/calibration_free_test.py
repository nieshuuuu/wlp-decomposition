"""Can the calibration be replaced by an empirical noise model, or by no calibration at all?

Three tests, none of which uses a known composition in its objective:

1. BIAS vs VARIANCE — how much of the uncalibrated error could a noise model even address?
2. AIR ANCHOR — does the image contain a free HU anchor?
3. FEASIBILITY SELF-CALIBRATION — pick the HU offset that minimises the mean squared negative
   fraction. This uses only the physics that volume fractions cannot be negative, so it needs no
   ground truth. Tested per-voxel and on pooled region means.

Ground truth is used ONLY to score the outcome, never inside any objective.

    python3 calibration_free_test.py
"""
import os
import numpy as np
import pandas as pd
import pca_mmd_test as M
import wlp_delivered as D

PHYS = M.PHYS
THEO = D.THEO
QI = np.linalg.inv(np.vstack([np.ones(3), THEO.T]))
MIDZ = 1
RPX = {'circular': 11, 'sector': 7}
TRUE_BIAS = (-2.26, 0.51)          # measured on the 52 rods, docs/theo_vs_poly2_check.jl

def plane(scan, kev):
    a = M.load_raw(os.path.join(PHYS, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'), np.float32)[MIDZ]
    return np.clip(a, -1024.0, None)

def decode(hl, hh, off=(0.0, 0.0)):
    return (QI @ np.vstack([np.ones(hl.size), hl.ravel() - off[0], hh.ravel() - off[1]])).T

def load_rois():
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)[MIDZ]
            for g in ('circular', 'sector')}
    HU, T, vox = [], [], []
    for scan in sorted(gt.scan.unique()):
        g_ = 'circular' if 'circular' in scan else 'sector'
        lo, hi = plane(scan, 70), plane(scan, 150)
        gate = (hi > D.GATE_LO) & (hi < D.GATE_HI)
        vox.append(np.stack([lo[gate], hi[gate]], axis=1))
        for _, g in gt[gt.scan == scan].iterrows():
            j, i = np.nonzero(labs[g_] == int(g.label))
            k = (i - i.mean()) ** 2 + (j - j.mean()) ** 2 <= RPX[g_] ** 2
            HU.append([lo[j[k], i[k]].mean(), hi[j[k], i[k]].mean()])
            T.append([g.f_water, g.f_lipid, g.f_protein])
    return np.array(HU), np.array(T), np.concatenate(vox)

def main():
    HU, T, VOX = load_rois()
    rmse = lambda off, c=0: np.sqrt(((decode(HU[:, 0], HU[:, 1], off)[:, c] - T[:, c]) ** 2).mean())
    r2 = lambda off, c=0: (lambda p, t: 1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum())(
        decode(HU[:, 0], HU[:, 1], off)[:, c], T[:, c])

    print('1. BIAS vs VARIANCE of the uncalibrated decode')
    P = decode(HU[:, 0], HU[:, 1])
    for c, n in enumerate(('f_w', 'f_l', 'f_p')):
        e = P[:, c] - T[:, c]; mse = (e ** 2).mean(); b = e.mean()
        print(f'   {n}: RMSE {np.sqrt(mse):.4f}  bias {b:+.4f}  bias^2/MSE {b**2/mse:.0%}  '
              f'residual sd {np.sqrt(mse - b**2):.4f}')
    print('   A noise model describes the residual sd column. It cannot move the bias column.\n')

    print('2. AIR ANCHOR')
    lo, hi = plane('phys_circular_sim1', 70), plane('phys_circular_sim1', 150)
    c = (slice(0, 40), slice(0, 40))
    print(f'   corner ROI reads {lo[c].mean():.1f} / {hi[c].mean():.1f} HU; physical air is -1000/-1000.')
    print('   This is out-of-FOV padding, not air — no usable anchor in this simulation.\n')

    print('3. FEASIBILITY SELF-CALIBRATION  (objective: mean squared negative fraction)')
    for label, data in (('per voxel', VOX), ('pooled ROI means', HU)):
        f = lambda off: np.minimum(decode(data[:, 0], data[:, 1], off), 0.0)
        obj = lambda off: (f(off) ** 2).sum(1).mean()
        print(f'   {label}: infeasible at zero offset = '
              f'{(decode(data[:,0],data[:,1]).min(1) < 0).mean():.1%}')
        g0 = np.linspace(-30, 10, 81); g1 = np.linspace(-20, 10, 61)
        S = np.array([[obj((a, b)) for b in g1] for a in g0])
        i, j = np.unravel_index(S.argmin(), S.shape)
        edge = i in (0, len(g0) - 1) or j in (0, len(g1) - 1)
        print(f'     argmin ({g0[i]:+.1f}, {g1[j]:+.1f}) HU vs true bias {TRUE_BIAS}'
              f'{"   <-- ON THE GRID EDGE: the objective is running away, not converging" if edge else ""}')
        if label == 'pooled ROI means':
            best = min(((rmse((a, b)), (a, b)) for a in g0 for b in g1))
            print(f'\n     {"offset":<36}{"f_w RMSE":>10}{"f_w R2":>9}')
            for nm, off in (('none (theoretical endpoints)', (0.0, 0.0)),
                            ('self-calibrated (feasibility)', (g0[i], g1[j])),
                            ('true recon bias', TRUE_BIAS),
                            (f'accuracy-optimal ({best[1][0]:+.1f},{best[1][1]:+.1f}) — needs truth', best[1])):
                print(f'     {nm:<36}{rmse(off):10.4f}{r2(off):9.3f}')
    print('\n   The feasibility objective is degenerate in 2-D: it runs to the corner and the accuracy')
    print('   there is worse than doing nothing. The constraint does not identify the offset.')
    print('   Note also that the accuracy-optimal single offset is NOT the true bias — a pure shift')
    print('   is the wrong model for an error that is gain + offset, which is why an affine')
    print('   correction (4 numbers) beats an offset-only one (2 numbers).')

if __name__ == '__main__':
    main()
