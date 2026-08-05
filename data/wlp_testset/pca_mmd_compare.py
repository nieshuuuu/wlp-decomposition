"""Two questions: is the big ROI standard deviation real, and where does the gap to Hamid come from?

Ladder, each rung changing exactly ONE thing, so the gap can be attributed:

  A  Hamid's library + Hamid's clamping solver        (verbatim — what pca_mmd_test.py reports)
  B  theoretical endpoints + Hamid's clamping solver  (isolates the LIBRARY)
  C  theoretical endpoints + plain affine inverse     (isolates the CLAMP; calibration-free)
  D  calibration-fitted endpoints + affine inverse    (what calibration alone buys on top of C)

C is the honest "no calibration" comparison: NIST endpoints out of wlp_model_70_150.toml, nothing
fitted on this data. D is the only rung that touches the calibration cores.

    python3 pca_mmd_compare.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pca_mmd_test as M

PHYS, CAL, ASSET = M.PHYS, os.path.join(M.HERE, 'calibration'), M.ASSET
W, L, C, A = M.WATER, M.LIPID, M.COLLAGEN, M.AIR

# NIST theoretical endpoints — wlp_model_70_150.toml [endpoints_hu], no fitting on this data
THEO = np.array([[0.0, 0.0], [-111.69487998422547, -81.21299890609298],
                 [270.5833989652018, 290.09786893836923]])          # water, lipid, protein

def load(scan, kev):
    return np.clip(M.load_raw(os.path.join(PHYS, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'),
                              np.float32), -1024.0, None)

def affine(lo, hi, MU):
    """f = Q^-1·[1, HU70, HU150] — no simplex projection, no clamping."""
    Q = np.vstack([np.ones(3), MU.T])
    return np.linalg.solve(Q, np.stack([np.ones(lo.size), lo.ravel(), hi.ravel()])).T.reshape(lo.shape + (3,))

def clamped(lo, hi, MU):
    """Hamid's three-pass solver on a water/lipid/protein triangle (+ the air rail it needs)."""
    lib = np.vstack([[-1000.0, -1000.0], MU])
    tris = np.array([[1, 2, 3], [2, 0, 1]], dtype=np.int32)          # W/L/P, and lipid/air/water
    return M.decompose(lo, hi, lib, tris)['fractions'][..., [1, 2, 3]]

def cal_cores():
    gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    gt = gt[gt.scan.str.startswith('noise_sim')]
    lab = M.load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)
    F, H = [], []
    for scan in sorted(gt.scan.unique()):
        lo = M.load_raw(os.path.join(CAL, f'{scan}_vmi70keV_512x512x3_float32.raw'), np.float32)
        hi = M.load_raw(os.path.join(CAL, f'{scan}_vmi150keV_512x512x3_float32.raw'), np.float32)
        for _, g in gt[gt.scan == scan].iterrows():
            sel = lab == int(g.label)
            F.append([g.f_water, g.f_lipid, g.f_protein]); H.append([lo[sel].mean(), hi[sel].mean()])
    return np.array(F), np.array(H)

def fit_endpoints(F, H):
    """Rung D: 6 free numbers — linear mixing HU_e = Σ f_m·μ_me on the 52 calibration cores."""
    return np.linalg.lstsq(F, H, rcond=None)[0]

def fit_offset(F, H):
    """Rung C+: 2 free numbers — the mean HU the recon sits below linear-mix theory, per energy.
    Theoretical endpoints kept; only the global offset is taken from the calibration cores."""
    return (H - F @ THEO).mean(axis=0)

def main():
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)
            for g in ('circular', 'sector')}
    F, H = cal_cores()
    MU_FIT = fit_endpoints(F, H)
    OFF = fit_offset(F, H)
    print(f'recon sits {OFF[0]:+.2f} / {OFF[1]:+.2f} HU off linear-mix theory at 70 / 150 keV '
          '(2 numbers, the whole of rung C+)')

    print('endpoints (HU at 70 / 150 keV)')
    for nm, t, f, h in (('water', THEO[0], MU_FIT[0], M.LIBRARY[W]),
                        ('lipid', THEO[1], MU_FIT[1], M.LIBRARY[L]),
                        ('protein', THEO[2], MU_FIT[2], M.LIBRARY[C])):
        print(f'  {nm:<8s} theoretical ({t[0]:7.1f},{t[1]:7.1f})   calibrated ({f[0]:7.1f},{f[1]:7.1f})'
              f'   Hamid ({h[0]:7.1f},{h[1]:7.1f})')

    RUNGS = ('A  Hamid library + clamp', 'B  theoretical + clamp', 'C  theoretical + affine',
             'C+ theoretical + 2-number offset', 'D  calibrated + affine')
    acc = {k: [] for k in RUNGS}
    truth, geoms, circled = [], [], None

    for scan in sorted(gt.scan.unique()):
        geom = 'circular' if 'circular' in scan else 'sector'
        lo, hi = load(scan, 70), load(scan, 150)
        out = {RUNGS[0]: M.decompose(lo, hi)['fractions'][..., [W, L, C]],
               RUNGS[1]: clamped(lo, hi, THEO),
               RUNGS[2]: affine(lo, hi, THEO),
               RUNGS[3]: affine(lo - OFF[0], hi - OFF[1], THEO),
               RUNGS[4]: affine(lo, hi, MU_FIT)}
        for _, g in gt[gt.scan == scan].iterrows():
            sel = labs[geom] == int(g.label)
            truth.append([g.f_water, g.f_lipid, g.f_protein]); geoms.append(geom)
            for k in RUNGS:
                acc[k].append(dict(p=out[k][sel].mean(axis=0), sd=out[k][sel].std(axis=0, ddof=1)))
            if scan == 'phys_circular_sim3' and int(g.label) == 8:     # the circled ROI
                circled = {k: out[k][sel] for k in RUNGS} | {'t': (g.f_water, g.f_lipid, g.f_protein)}

    T = np.array(truth)
    names = ('f_w', 'f_l', 'f_p')

    # ── Q1: is the circled ROI's standard deviation real? ───────────────────────────────────────
    print(f'\ncircled ROI phys_circular_sim3 label 8, true f_w = {circled["t"][0]:.4f}, '
          f'{circled[RUNGS[0]].shape[0]} voxels')
    for k in RUNGS:
        v = circled[k][:, 0]
        print(f'  {k:<26s} mean {v.mean():.3f}  sd {v.std(ddof=1):.3f}  '
              f'[p5 {np.percentile(v,5):.3f}, p95 {np.percentile(v,95):.3f}]  '
              f'exactly 0: {100*np.mean(v <= 1e-9):.1f}%')

    fig, axes = plt.subplots(1, len(RUNGS), figsize=(18, 4.0), dpi=110, sharey=True)
    for ax, k in zip(axes, RUNGS):
        v = circled[k][:, 0]
        ax.hist(v, bins=60, color='steelblue', edgecolor='none')
        ax.axvline(circled['t'][0], color='crimson', lw=2, label=f'true {circled["t"][0]:.3f}')
        ax.axvline(v.mean(), color='black', lw=1.5, ls='--', label=f'mean {v.mean():.3f}')
        ax.set(title=k, xlabel='recovered f_w')
        ax.legend(fontsize=8)
    axes[0].set_ylabel('voxels')
    fig.suptitle('The circled ROI (true f_w = 0.425), voxel histogram of recovered f_w — the wide error bar '
                 'is a real per-voxel spread,\nand under clamping it is a spike at zero plus a tail, not a Gaussian',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(ASSET, 'pcammd_roi_histogram.png'), bbox_inches='tight')
    print('wrote pcammd_roi_histogram.png')

    # ── Q2: the ladder ──────────────────────────────────────────────────────────────────────────
    print()
    rows = {}
    for k in RUNGS:
        P = np.array([r['p'] for r in acc[k]]); SD = np.array([r['sd'] for r in acc[k]])
        rows[k] = [(M.metrics(T[:, j], P[:, j]), SD[:, j].mean()) for j in range(3)]
        print(f'{k}')
        for j, nm in enumerate(names):
            m, sd = rows[k][j]
            print(f'    {nm}: RMSE {m["rmse"]:.4f}  CCC {m["ccc"]:.4f}  slope {m["slope"]:.3f}  '
                  f'R2 {m["r2"]:>8.4f}  mean sd within ROI {sd:.4f}')

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=130)
    xs = np.arange(len(RUNGS))
    for j, (ax, nm) in enumerate(zip(axes, names)):
        r2 = [rows[k][j][0]['r2'] for k in RUNGS]
        bars = ax.bar(xs, r2, color=['#c0392b', '#e67e22', '#7f8c8d', '#27ae60', '#2980b9'])
        ax.axhline(0, color='black', lw=1)
        ax.set(title=nm, xticks=xs, ylabel='R² vs identity' if j == 0 else '',
               ylim=(min(-0.4, min(r2) * 1.15), 1.05))
        ax.set_xticklabels([k.split(' ', 1)[1].strip() for k in RUNGS], rotation=20, ha='right', fontsize=8)
        for b, v in zip(bars, r2):
            ax.text(b.get_x() + b.get_width() / 2, v + (0.03 if v >= 0 else -0.09),
                    f'{v:.2f}', ha='center', fontsize=9, fontweight='bold')
        ax.grid(axis='y', alpha=0.25)
    fig.suptitle('Where the gap comes from — each rung changes exactly one thing (R² < 0 means the constant '
                 'predictor wins)\nA→B: the material library.  B→C: dropping the simplex clamp.  '
                 'C→C+: two calibration numbers.  C+→D: six.',
                 fontsize=11, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.savefig(os.path.join(ASSET, 'pcammd_ladder.png'), bbox_inches='tight')
    print('wrote pcammd_ladder.png')

if __name__ == '__main__':
    main()
