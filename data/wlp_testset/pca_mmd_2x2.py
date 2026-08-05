"""Two methods x two calibration states, scored identically. Honest per-ROI standard deviation.

  Hamid, no calibration   his shipped 6-material library, his 5 triangles, his 3-pass clamped solver
  Hamid, calibrated       identical, except water/lipid/collagen are refitted on the 52 cal cores
  Shu,   no calibration   theoretical NIST endpoints, affine inverse f = Q^-1·[1,HU70,HU150]
  Shu,   calibrated       three poly2 surfaces in (HU70,HU150) fitted on the 52 cores, sum-normalised
                          (wlp_decomposition.jl:578-583) — the delivered mean estimator

No denoising anywhere. TV is a separate stage that applies to either method and it crushes the
within-ROI scatter without moving the ROI mean, so including it would make the standard deviations
dishonest. Everything below is the raw decode, full insert masks, all 129 held-out regions.

Default scoring is the DELIVERED protocol of wlp_decomposition.jl: eroded interior cores (11 px
circular / 7 px sector from the label centroid) on the middle slice, for both the calibration fit
and the test. That reproduces fig5 to two decimals. `--full` scores full insert masks over all three
slices instead, which is harsher on both methods and does not change the ranking.

    python3 pca_mmd_2x2.py
    python3 pca_mmd_2x2.py --full
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pca_mmd_test as M

PHYS, CAL, ASSET = M.PHYS, os.path.join(M.HERE, 'calibration'), M.ASSET
AIR, W, L, C = M.AIR, M.WATER, M.LIPID, M.COLLAGEN

FULL = '--full' in sys.argv
RPX = (None, None) if FULL else (11, 7)          # circular, sector
ZSLICE = None if FULL else 1                     # None = all three slices
TAG = '_full' if FULL else ''
PROTO = ('full insert masks, all 3 slices' if FULL else
         'eroded cores (11 px circular / 7 px sector), middle slice — the delivered protocol')

THEO = np.array([[0.0, 0.0], [-111.69487998422547, -81.21299890609298],
                 [270.5833989652018, 290.09786893836923]])          # water, lipid, protein (NIST)

def load(scan, kev, folder=PHYS):
    a = np.clip(M.load_raw(os.path.join(folder, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'),
                           np.float32), -1024.0, None)
    return a if ZSLICE is None else a[ZSLICE:ZSLICE + 1]

def core(labmap, label, rpx):
    """Eroded interior core: voxels within rpx of the label centroid. rpx=None keeps the full mask."""
    m = labmap == label if ZSLICE is None else labmap[ZSLICE:ZSLICE + 1] == label
    z, j, i = np.nonzero(m)
    if rpx is None:
        return z, j, i
    keep = (i - i.mean()) ** 2 + (j - j.mean()) ** 2 <= rpx ** 2
    return z[keep], j[keep], i[keep]

def poly2(lo, hi):
    return np.stack([np.ones_like(lo), lo, hi, lo ** 2, hi ** 2, lo * hi], axis=-1)

def cal_cores():
    """52 calibration cores: ROI-mean HU at both energies + known volume fractions."""
    gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    gt = gt[gt.scan.str.startswith('noise_sim')]
    lab = M.load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)
    F, H = [], []
    for scan in sorted(gt.scan.unique()):
        lo, hi = load(scan, 70, CAL), load(scan, 150, CAL)
        for _, g in gt[gt.scan == scan].iterrows():
            c = core(lab, int(g.label), RPX[0])
            F.append([g.f_water, g.f_lipid, g.f_protein]); H.append([lo[c].mean(), hi[c].mean()])
    return np.array(F), np.array(H)

def main():
    F, H = cal_cores()
    MU_FIT = np.linalg.lstsq(F, H, rcond=None)[0]                   # Hamid, calibrated: 3 vertices
    Xc = poly2(H[:, 0], H[:, 1])
    COEF = np.stack([np.linalg.lstsq(Xc, F[:, j], rcond=None)[0] for j in range(3)])  # Shu, calibrated
    print('Hamid calibrated vertices (HU 70/150): water %.1f/%.1f  lipid %.1f/%.1f  protein %.1f/%.1f'
          % tuple(MU_FIT.ravel()))

    LIB_CAL = M.LIBRARY.copy()
    LIB_CAL[[W, L, C]] = MU_FIT                                     # only the 3 soft-tissue rows move

    def hamid(lo, hi, lib):
        return M.decompose(lo, hi, lib, M.TRIANGLES)['fractions'][..., [W, L, C]]

    def shu_theo(lo, hi):
        Q = np.vstack([np.ones(3), THEO.T])
        return np.linalg.solve(Q, np.stack([np.ones(lo.size), lo.ravel(), hi.ravel()])).T.reshape(lo.shape + (3,))

    def shu_cal(lo, hi):
        f = poly2(lo.ravel(), hi.ravel()) @ COEF.T                  # 3 surfaces, then normalise
        return (f / f.sum(axis=1, keepdims=True)).reshape(lo.shape + (3,))

    CFG = (('Hamid — no calibration', lambda lo, hi: hamid(lo, hi, M.LIBRARY)),
           ('Hamid — calibrated (52 cores)', lambda lo, hi: hamid(lo, hi, LIB_CAL)),
           ('Shu — no calibration', shu_theo),
           ('Shu — calibrated (52 cores)', shu_cal))

    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)
            for g in ('circular', 'sector')}
    res = {nm: {'p': [], 'sd': []} for nm, _ in CFG}
    T, geom = [], []
    for scan in sorted(gt.scan.unique()):
        g_ = 'circular' if 'circular' in scan else 'sector'
        lo, hi = load(scan, 70), load(scan, 150)
        out = {nm: fn(lo, hi) for nm, fn in CFG}
        for _, g in gt[gt.scan == scan].iterrows():
            c = core(labs[g_], int(g.label), RPX[0] if g_ == 'circular' else RPX[1])
            T.append([g.f_water, g.f_lipid, g.f_protein]); geom.append(g_)
            for nm, _ in CFG:
                v = out[nm][c]
                res[nm]['p'].append(v.mean(axis=0)); res[nm]['sd'].append(v.std(axis=0, ddof=1))
    T = np.array(T); circ = np.array([g == 'circular' for g in geom])
    names = ('f_w', 'f_l', 'f_p')

    for nm, _ in CFG:
        res[nm]['p'] = np.array(res[nm]['p']); res[nm]['sd'] = np.array(res[nm]['sd'])
        print(f'\n{nm}')
        for j, n in enumerate(names):
            m = M.metrics(T[:, j], res[nm]['p'][:, j])
            print(f'    {n}: RMSE {m["rmse"]:.4f}  CCC {m["ccc"]:.4f}  slope {m["slope"]:.3f}  '
                  f'R2 {m["r2"]:>8.4f}  mean sd within ROI {res[nm]["sd"][:, j].mean():.4f}')

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 12.6), dpi=115)
    for j in range(3):
        # one shared square window per fraction row, so the four methods are visually comparable
        lo_ = min(T[:, j].min(), min((res[nm]['p'][:, j] - res[nm]['sd'][:, j]).min() for nm, _ in CFG))
        hi_ = max(T[:, j].max(), max((res[nm]['p'][:, j] + res[nm]['sd'][:, j]).max() for nm, _ in CFG))
        d = 0.05 * (hi_ - lo_)
        for i, (nm, _) in enumerate(CFG):
            ax = axes[j, i]
            p, s = res[nm]['p'][:, j], res[nm]['sd'][:, j]
            m = M.metrics(T[:, j], p)
            ax.plot([lo_, hi_], [lo_, hi_], '--', color='gray', lw=1.1, zorder=1)
            ax.errorbar(T[:, j], p, yerr=s, fmt='none', ecolor=(0, 0, 0, 0.40), elinewidth=0.9,
                        capsize=2, zorder=2)
            ax.scatter(T[circ, j], p[circ], s=16, c='steelblue', zorder=3, label='circular')
            ax.scatter(T[~circ, j], p[~circ], s=16, c='orange', zorder=3, label='sector')
            ax.set(xlim=(lo_ - d, hi_ + d), ylim=(lo_ - d, hi_ + d), aspect='equal',
                   xlabel=f'true {names[j]}' if j == 2 else '',
                   ylabel=f'{names[j]}   recovered' if i == 0 else '')
            if j == 0:
                ax.set_title(nm, fontsize=11, fontweight='bold')
            ax.text(0.03, 0.97, f'RMSE  {m["rmse"]:.3f}\nCCC   {m["ccc"]:.3f}\nslope {m["slope"]:.2f}\n'
                                f'R²    {m["r2"]:.3f}\nsd(ROI) {s.mean():.3f}',
                    transform=ax.transAxes, va='top', ha='left', fontsize=8.5, family='monospace')
            ax.grid(alpha=0.22)
            if i == 0 and j == 0:
                ax.legend(loc='lower right', fontsize=7.5)
    fig.suptitle(
        f'Two methods x two calibration states — physiological held-out set, n=129 ROIs, '
        f'raw decode with NO denoising\nscoring: {PROTO}\n'
        "error bars = each ROI's own standard deviation over its voxels · identical scoring, identical "
        'axes within a row · blue=circular, orange=sector\n'
        'Hamid = 3-pass clamped barycentric (his triangles); Shu = unclamped, poly2 surfaces when '
        'calibrated / affine NIST inverse when not',
        fontsize=10.5, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(os.path.join(ASSET, f'pcammd_2x2{TAG}.png'), bbox_inches='tight')
    print(f'\nwrote pcammd_2x2{TAG}.png')

if __name__ == '__main__':
    main()
