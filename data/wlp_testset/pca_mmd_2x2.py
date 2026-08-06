"""Two methods x two calibration states, complete pipelines, scored identically.

  Hamid, no calibration   his shipped 6-material library, his 5 triangles, his 3-pass clamped solver
  Hamid, calibrated       identical, except water/lipid/collagen are refitted on the 52 cal cores
  Shu,   no calibration   analytic inverse f = Q^-1[1,HU_lo,HU_hi] from theoretical endpoints
                          (ZERO fitted numbers) + the full sigma_f-weighted Huber-TV stage
  Shu,   calibrated       the DELIVERED estimator: poly2 surfaces + the same TV (wlp_delivered.py,
                          verified against provenance.phys_rmse to five decimals)

Shu's method carries loss functions (least-squares calibration surface, TV objective, GT-supervised
lambda), so both of its columns run the complete pipeline including TV. Hamid's method has no loss
function and no denoising stage; to keep that from rigging the comparison, Hamid+TV is computed as a
control and printed.

Error bars are each region's own standard deviation over its voxels **of that column's own delivered
output** — Hamid's raw map (he has no denoising stage), Shu's TV-smoothed map. That is what each
method actually hands you, so it is the like-for-like comparison at the product level.

Two other spreads are printed alongside, because they answer different questions and the delivered
standard deviation answers neither on its own:
  raw sd   the same statistic before TV — how much information one voxel actually carries
  SEM      std(raw)/sqrt(N/acf_len) — the uncertainty of the REGION MEAN, which is what the plotted
           point is. wlp_decomposition.jl:930-939 computes it from the raw decode on purpose: TV
           crushes within-region scatter without moving the region mean, so the smoothed map's
           standard deviation understates the mean's error by roughly 5x at the shipped lambda.

Scoring defaults to the delivered protocol: eroded cores (11 px circular / 7 px sector), middle
slice. `--full` uses full insert masks over all three slices.

    python3 pca_mmd_2x2.py
    python3 pca_mmd_2x2.py --full
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pca_mmd_test as M
import wlp_delivered as D

PHYS, CAL, ASSET = M.PHYS, os.path.join(M.HERE, 'calibration'), M.ASSET
W, L, C = M.WATER, M.LIPID, M.COLLAGEN

FULL = '--full' in sys.argv
RPX = (None, None) if FULL else (11, 7)
ZS = (0, 1, 2) if FULL else (1,)
TAG = '_full' if FULL else ''
PROTO = ('full insert masks, all 3 slices' if FULL else
         'eroded cores (11 px circular / 7 px sector), middle slice — the delivered protocol')

def planes(scan, kev, folder=PHYS):
    a = np.clip(M.load_raw(os.path.join(folder, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'),
                           np.float32), -1024.0, None)
    return [a[z] for z in ZS]

def core(labmap, label, rpx):
    j, i = np.nonzero(labmap == label)
    if rpx is None:
        return j, i
    k = (i - i.mean()) ** 2 + (j - j.mean()) ** 2 <= rpx ** 2
    return j[k], i[k]

def cal_cores():
    gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    gt = gt[gt.scan.str.startswith('noise_sim')]
    lab = M.load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)
    F, H = [], []
    for scan in sorted(gt.scan.unique()):
        los, his = planes(scan, 70, CAL), planes(scan, 150, CAL)
        for _, g in gt[gt.scan == scan].iterrows():
            for z, lo, hi in zip(ZS, los, his):
                c = core(lab[z], int(g.label), RPX[0])
                F.append([g.f_water, g.f_lipid, g.f_protein]); H.append([lo[c].mean(), hi[c].mean()])
    return np.array(F), np.array(H)

def acf_len_of(resid):
    """Voxels per independent sample along x: 1 + 2*sum(max(ACF,0)), wlp_decomposition.jl:822."""
    num = np.zeros(7); den = 0.0
    for r in resid:
        den += (r ** 2).mean() * r.size
        for d in range(7):
            num[d] += (r[:r.size - d] * r[d:]).sum()
    return 1 + 2 * np.maximum((num / den)[1:], 0).sum()

def main():
    F, H = cal_cores()
    MU_FIT = np.linalg.lstsq(F, H, rcond=None)[0]
    LIB_CAL = M.LIBRARY.copy(); LIB_CAL[[W, L, C]] = MU_FIT
    print('Hamid calibrated vertices (HU 70/150): water %.1f/%.1f  lipid %.1f/%.1f  protein %.1f/%.1f'
          % tuple(MU_FIT.ravel()))

    def hamid(lo, hi, lib):
        r = M.decompose(lo, hi, lib, M.TRIANGLES)['fractions'][..., [W, L, C]]
        return r, r                                                   # no denoising stage
    def hamid_tv(lo, hi, lib):
        raw, _ = hamid(lo, hi, lib)
        mask = (hi > D.GATE_LO) & (hi < D.GATE_HI)
        vl, vp = D.sigma_f_var(lo.astype(float), hi.astype(float))
        fl, fp = D.tv_coupled(raw[..., 1], raw[..., 2], mask, w=1.0 / np.maximum(vl + vp, 1e-6))
        return np.stack([1 - fl - fp, fl, fp], axis=-1), raw

    # (name, fn -> (delivered, raw)); `raw` is what the error bars are computed from
    CFG = (('Hamid — no calibration', lambda lo, hi: hamid(lo, hi, M.LIBRARY)),
           ('Hamid — calibrated (52 cores)', lambda lo, hi: hamid(lo, hi, LIB_CAL)),
           ('Shu — no calibration\n(analytic inverse + TV)', lambda lo, hi: D.deliver(lo, hi, analytic=True)),
           ('Shu — calibrated (52 cores)\n(delivered: poly2 + TV)', lambda lo, hi: D.deliver(lo, hi)))
    CTRL = (('Hamid + TV — no calibration', lambda lo, hi: hamid_tv(lo, hi, M.LIBRARY)),
            ('Hamid + TV — calibrated', lambda lo, hi: hamid_tv(lo, hi, LIB_CAL)))

    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)
            for g in ('circular', 'sector')}
    ALL = CFG + CTRL
    res = {nm: {'p': [], 'sd': [], 'sd_raw': [], 'n': []} for nm, _ in ALL}
    T, geom, hu_resid = [], [], []
    for scan in sorted(gt.scan.unique()):
        g_ = 'circular' if 'circular' in scan else 'sector'
        los, his = planes(scan, 70), planes(scan, 150)
        out = {nm: [fn(lo, hi) for lo, hi in zip(los, his)] for nm, fn in ALL}
        for _, g in gt[gt.scan == scan].iterrows():
            rpx = RPX[0] if g_ == 'circular' else RPX[1]
            T.append([g.f_water, g.f_lipid, g.f_protein]); geom.append(g_)
            for z, lo in zip(ZS, los):
                v = lo[core(labs[g_][z], int(g.label), rpx)]; hu_resid.append(v - v.mean())
            for nm, _ in ALL:
                dv = np.concatenate([o[0][core(labs[g_][z], int(g.label), rpx)] for z, o in zip(ZS, out[nm])])
                rv = np.concatenate([o[1][core(labs[g_][z], int(g.label), rpx)] for z, o in zip(ZS, out[nm])])
                res[nm]['p'].append(dv.mean(axis=0))
                res[nm]['sd'].append(dv.std(axis=0, ddof=1))        # the DELIVERED map's own spread
                res[nm]['sd_raw'].append(rv.std(axis=0, ddof=1))    # before TV
                res[nm]['n'].append(dv.shape[0])
    T = np.array(T); circ = np.array([g == 'circular' for g in geom])
    names = ('f_w', 'f_l', 'f_p')
    acf_len = acf_len_of(hu_resid)
    print(f'\nacf_len = {acf_len:.2f} voxels per independent sample')

    for nm, _ in ALL:
        for k in ('p', 'sd', 'sd_raw'):
            res[nm][k] = np.array(res[nm][k])
        res[nm]['n'] = np.array(res[nm]['n'])
        res[nm]['sem'] = res[nm]['sd_raw'] / np.sqrt(res[nm]['n'][:, None] / acf_len)
        print(f'\n{nm.replace(chr(10), " ")}')
        for j, n in enumerate(names):
            m = M.metrics(T[:, j], res[nm]['p'][:, j])
            print(f'    {n}: RMSE {m["rmse"]:.4f}  CCC {m["ccc"]:.4f}  slope {m["slope"]:.3f}  '
                  f'R2 {m["r2"]:>8.4f}  |  sd delivered {res[nm]["sd"][:, j].mean():.4f}  '
                  f'sd raw {res[nm]["sd_raw"][:, j].mean():.4f}  '
                  f'SEM of ROI mean {res[nm]["sem"][:, j].mean():.4f}')

    fig, axes = plt.subplots(3, 4, figsize=(16.5, 13.0), dpi=115)
    for j in range(3):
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
                ax.set_title(nm, fontsize=10, fontweight='bold')
            ax.text(0.03, 0.97, f'RMSE  {m["rmse"]:.3f}\nCCC   {m["ccc"]:.3f}\nslope {m["slope"]:.2f}\n'
                                f'R²    {m["r2"]:.3f}\nsd delivered {s.mean():.3f}\n'
                                f'sd raw       {res[nm]["sd_raw"][:, j].mean():.3f}\n'
                                f'SEM of mean  {res[nm]["sem"][:, j].mean():.4f}',
                    transform=ax.transAxes, va='top', ha='left', fontsize=8, family='monospace')
            ax.grid(alpha=0.22)
            if i == 0 and j == 0:
                ax.legend(loc='lower right', fontsize=7.5)
    fig.suptitle(
        f'Two methods x two calibration states, COMPLETE pipelines — physiological held-out set, n=129 ROIs\n'
        f'scoring: {PROTO}\n'
        "Shu's columns run the full delivered estimator including the sigma_f-weighted Huber-TV "
        '(lambda=12.12); Hamid has no denoising stage (Hamid+TV control is printed, not plotted)\n'
        "error bars = each column's OWN delivered output — Hamid's raw map, Shu's TV-smoothed map. "
        'The raw spread and the SEM of the region mean are annotated too:\n'
        'the delivered sd is a property of the product, NOT the uncertainty of the plotted point — '
        'TV crushes scatter without moving the mean, so only the SEM bounds the mean',
        fontsize=10, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(ASSET, f'pcammd_2x2{TAG}.png'), bbox_inches='tight')
    print(f'\nwrote pcammd_2x2{TAG}.png')

if __name__ == '__main__':
    main()
