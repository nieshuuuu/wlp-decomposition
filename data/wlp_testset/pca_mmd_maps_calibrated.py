"""Fraction maps AFTER calibration, both methods side by side.

Hamid calibrated = his shipped library with only the water/lipid/collagen rows refitted on the 52
calibration cores; triangles, air rail and 3-pass solver untouched.
Shu calibrated    = the delivered estimator (poly2 surfaces + sigma_f-weighted Huber-TV).

Same middle slice, same insert masks, same colour scales as the earlier verbatim maps, so the
figures stack against assets/pcammd_phys_maps_*.png.

    python3 pca_mmd_maps_calibrated.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pca_mmd_test as M
import wlp_delivered as D

PHYS, CAL, ASSET = M.PHYS, os.path.join(M.HERE, 'calibration'), M.ASSET
W, L, C = M.WATER, M.LIPID, M.COLLAGEN
N, MIDZ, RPX = 512, 1, {'circular': 11, 'sector': 7}
NAMES = ('f_w', 'f_l', 'f_p')

def plane(scan, kev, folder=PHYS):
    a = M.load_raw(os.path.join(folder, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'), np.float32)[MIDZ]
    return np.clip(a, -1024.0, None)

def core(labmap, label, rpx):
    j, i = np.nonzero(labmap == label)
    k = (i - i.mean()) ** 2 + (j - j.mean()) ** 2 <= rpx ** 2
    return j[k], i[k]

def fit_library():
    """Refit only the three soft-tissue vertices on the 52 calibration cores: HU_e = sum_m f_m mu_me."""
    gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    gt = gt[gt.scan.str.startswith('noise_sim')]
    lab = M.load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)[MIDZ]
    F, H = [], []
    for scan in sorted(gt.scan.unique()):
        lo, hi = plane(scan, 70, CAL), plane(scan, 150, CAL)
        for _, g in gt[gt.scan == scan].iterrows():
            c = core(lab, int(g.label), RPX['circular'])
            F.append([g.f_water, g.f_lipid, g.f_protein]); H.append([lo[c].mean(), hi[c].mean()])
    mu = np.linalg.lstsq(np.array(F), np.array(H), rcond=None)[0]
    lib = M.LIBRARY.copy(); lib[[W, L, C]] = mu
    return lib, mu

def main():
    LIB, MU = fit_library()
    print('refitted vertices (HU 70/150): water %.1f/%.1f  lipid %.1f/%.1f  protein %.1f/%.1f'
          % tuple(MU.ravel()))
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))

    for geom, scan in (('circular', 'phys_circular_sim1'), ('sector', 'phys_sector_sim1')):
        labmap = M.load_raw(os.path.join(PHYS, f'labels_{geom}_512x512x3_uint8.raw'), np.uint8)[MIDZ]
        lo, hi = plane(scan, 70), plane(scan, 150)
        ham = M.decompose(lo, hi, LIB, M.TRIANGLES)['fractions'][..., [W, L, C]]
        shu, _ = D.deliver(lo, hi)

        tru = np.full((N, N, 3), np.nan)
        for _, g in gt[gt.scan == scan].iterrows():
            tru[labmap == int(g.label)] = [g.f_water, g.f_lipid, g.f_protein]
        jj, ii = np.nonzero(~np.isnan(tru[..., 1])); pad = 25
        sl = (slice(jj.min() - pad, jj.max() + pad), slice(ii.min() - pad, ii.max() + pad))

        fig, axes = plt.subplots(3, 7, figsize=(15.5, 7.4), dpi=130,
                                 gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1, 0.08, 0.08]))
        for a in axes[:, 5:].ravel():
            a.axis('off')
        TITLES = ('true', 'Hamid, calibrated', 'error', 'Shu, calibrated (delivered)', 'error')
        for row in range(3):
            t = tru[sl][..., row]
            h = np.where(np.isnan(t), np.nan, ham[sl][..., row])
            s = np.where(np.isnan(t), np.nan, shu[sl][..., row])
            panels = ((t, 'jet', (0, 1)), (h, 'jet', (0, 1)), (h - t, 'RdBu_r', (-0.3, 0.3)),
                      (s, 'jet', (0, 1)), (s - t, 'RdBu_r', (-0.3, 0.3)))
            for col, (img, cm, cr) in enumerate(panels):
                ax = axes[row, col]
                im = ax.imshow(img, cmap=cm, vmin=cr[0], vmax=cr[1], interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0:
                    ax.set_title(TITLES[col], fontsize=10.5, fontweight='bold')
                if col == 0:
                    ax.set_ylabel(NAMES[row], fontsize=11, fontweight='bold')
                if col == 1:
                    frac_im = im
                if col == 2:
                    err_im = im
        fig.colorbar(frac_im, ax=axes[:, 5], fraction=1.0, aspect=38, label='fraction (true / recovered)')
        fig.colorbar(err_im, ax=axes[:, 6], fraction=1.0, aspect=38, label='error (recovered − true)')
        fig.suptitle(
            f'{geom.capitalize()} phantom ({scan}) — fraction maps AFTER calibration on the 52 cores\n'
            'Hamid: his solver and triangles unchanged, only the water/lipid/collagen vertices refitted · '
            'Shu: delivered poly2 + sigma_f-weighted Huber-TV\n'
            'jet 0–1 for fractions, blue–white–red ±0.3 for error, masked to the inserts',
            fontsize=11, fontweight='bold')
        out = os.path.join(ASSET, f'pcammd_maps_calibrated_{geom}.png')
        fig.savefig(out, bbox_inches='tight')
        print(f'wrote {os.path.basename(out)}')

if __name__ == '__main__':
    main()
