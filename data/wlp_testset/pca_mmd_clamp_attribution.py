"""Why does the UNCALIBRATED clamped solver beat the uncalibrated affine inverse?

Two experiments, both scored on the delivered protocol (eroded cores 11/7, middle slice, 129 ROIs).

1. ATTRIBUTION LADDER — each rung changes exactly one thing between the theoretical-endpoint affine
   inverse and Hamid's verbatim solver. f_w and f_l are comparable throughout since
   f_w = 1 - f_l - f_third regardless of what the third material is; rows C-F decode the third
   material as collagen, so their third fraction is NOT comparable to true f_protein.

2. SIGN TEST — is the clamp's benefit a genuine error reduction, or a one-sided wall that happens to
   oppose this scanner's bias? Start from CALIBRATED endpoints, where the decode is unbiased, then
   inject a known HU offset of each sign. The offset is the controlled variable; the real
   reconstruction sits at (-2.26, +0.51) HU relative to linear-mix theory.

    python3 pca_mmd_clamp_attribution.py
"""
import os
import numpy as np
import pandas as pd
import pca_mmd_test as M
import wlp_delivered as D

PHYS, CAL = M.PHYS, os.path.join(M.HERE, 'calibration')
W, L, C = M.WATER, M.LIPID, M.COLLAGEN
MIDZ = 1
RPX = {'circular': 11, 'sector': 7}

# theoretical NIST endpoints (wlp_model_70_150.toml) vs the three soft-tissue rows of Hamid's library
SW, SL, SP = np.array([0.0, 0.0]), np.array(D.THEO[1]), np.array(D.THEO[2])
HW, HL, HC = M.LIBRARY[W].copy(), M.LIBRARY[L].copy(), M.LIBRARY[C].copy()

def plane(scan, kev, folder=PHYS, off=0.0):
    a = M.load_raw(os.path.join(folder, f'{scan}_vmi{kev}keV_512x512x3_float32.raw'), np.float32)[MIDZ]
    return np.clip(a, -1024.0, None) + off

def core(labmap, label, rpx):
    j, i = np.nonzero(labmap == label)
    k = (i - i.mean()) ** 2 + (j - j.mean()) ** 2 <= rpx ** 2
    return j[k], i[k]

def affine(lo, hi, V):
    """f = Q^-1 [1, HU_lo, HU_hi] — unbiased, unconstrained, can return negative fractions."""
    Q = np.vstack([np.ones(3), np.vstack(V).T])
    return np.linalg.solve(Q, np.stack([np.ones(lo.size), lo.ravel(), hi.ravel()])).T.reshape(lo.shape + (3,))

def clamped(lo, hi, V):
    """Hamid's 3-pass solver on a single water/lipid/third triangle (+ the air rail it requires)."""
    lib = np.vstack([[-1000.0, -1000.0], np.vstack(V)])
    tris = np.array([[1, 2, 3], [2, 0, 1]], dtype=np.int32)
    return M.decompose(lo, hi, lib, tris)['fractions'][..., [1, 2, 3]]

def score(fn, off=(0.0, 0.0)):
    """ROI-mean recovered vs true over the 129 held-out regions."""
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)[MIDZ]
            for g in ('circular', 'sector')}
    T, P = [], []
    for scan in sorted(gt.scan.unique()):
        g_ = 'circular' if 'circular' in scan else 'sector'
        f = fn(plane(scan, 70, off=off[0]), plane(scan, 150, off=off[1]))
        for _, g in gt[gt.scan == scan].iterrows():
            c = core(labs[g_], int(g.label), RPX[g_])
            T.append([g.f_water, g.f_lipid, g.f_protein]); P.append(f[c].mean(axis=0))
    return np.array(T), np.array(P)

def stats(t, p):
    return dict(r2=1 - ((p - t) ** 2).sum() / ((t - t.mean()) ** 2).sum(),
                rmse=np.sqrt(((p - t) ** 2).mean()), bias=p.mean() - t.mean())

def fit_endpoints():
    """Correct endpoints from the 52 calibration cores, so the decode starts unbiased."""
    gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    gt = gt[gt.scan.str.startswith('noise_sim')]
    lab = M.load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)[MIDZ]
    F, H = [], []
    for scan in sorted(gt.scan.unique()):
        lo, hi = plane(scan, 70, CAL), plane(scan, 150, CAL)
        for _, g in gt[gt.scan == scan].iterrows():
            c = core(lab, int(g.label), RPX['circular'])
            F.append([g.f_water, g.f_lipid, g.f_protein]); H.append([lo[c].mean(), hi[c].mean()])
    return np.linalg.lstsq(np.array(F), np.array(H), rcond=None)[0]

def main():
    for nm, V in (('theoretical W/L/P', (SW, SL, SP)), ('Hamid W/L/collagen', (HW, HL, HC))):
        G = np.column_stack([V[1] - V[0], V[2] - V[0]])
        s = np.linalg.inv(G) @ np.array([-2.26, 0.51])
        print(f'{nm:<20} cond(G) = {np.linalg.cond(G):5.2f}   '
              f'HU offset (-2.26,+0.51) -> df_w = {-s.sum():+.4f}')

    print('\n── 1. attribution ladder ' + '─' * 56)
    LADDER = [('A  theoretical W/L/P, affine', lambda lo, hi: affine(lo, hi, (SW, SL, SP))),
              ('B  A but water -> Hamid water', lambda lo, hi: affine(lo, hi, (HW, SL, SP))),
              ('C  A but 3rd vertex -> collagen', lambda lo, hi: affine(lo, hi, (SW, SL, HC))),
              ('D  all 3 vertices -> Hamid', lambda lo, hi: affine(lo, hi, (HW, HL, HC))),
              ('E  D + clamp (one triangle)', lambda lo, hi: clamped(lo, hi, (HW, HL, HC))),
              ('F  Hamid full (5 triangles, 6 materials)',
               lambda lo, hi: M.decompose(lo, hi, M.LIBRARY, M.TRIANGLES)['fractions'][..., [W, L, C]])]
    print(f'{"configuration":<42}{"f_w R2":>9}{"f_w RMSE":>10}{"f_w bias":>10}{"f_l R2":>9}{"f_l RMSE":>10}')
    for nm, fn in LADDER:
        T, P = score(fn)
        a, b = stats(T[:, 0], P[:, 0]), stats(T[:, 1], P[:, 1])
        print(f'{nm:<42}{a["r2"]:9.3f}{a["rmse"]:10.4f}{a["bias"]:+10.4f}{b["r2"]:9.3f}{b["rmse"]:10.4f}')
    print('rows C-F decode the 3rd material as collagen: only f_w and f_l are comparable to truth.')

    print('\n── 2. sign test: is the clamp a one-sided wall? ' + '─' * 34)
    MU = fit_endpoints()
    print(f'calibrated endpoints (HU 70/150): water {MU[0,0]:.1f}/{MU[0,1]:.1f}  '
          f'lipid {MU[1,0]:.1f}/{MU[1,1]:.1f}  protein {MU[2,0]:.1f}/{MU[2,1]:.1f}')
    print(f'{"injected HU offset":<22}{"unclamped bias":>16}{"R2":>9}{"clamped bias":>15}{"R2":>9}{"dR2":>9}')
    for off in ((0, 0), (-3, 1), (3, -1), (-6, 2), (6, -2)):
        Ta, Pa = score(lambda lo, hi: affine(lo, hi, MU), off)
        Tc, Pc = score(lambda lo, hi: clamped(lo, hi, MU), off)
        a, c = stats(Ta[:, 0], Pa[:, 0]), stats(Tc[:, 0], Pc[:, 0])
        print(f'{str(off):<22}{a["bias"]:+16.4f}{a["r2"]:9.3f}{c["bias"]:+15.4f}{c["r2"]:9.3f}'
              f'{c["r2"] - a["r2"]:+9.3f}')
    print('Pushed DOWN the wall at f_w=0 halves the bias; pushed UP it is not engaged at all.')

if __name__ == '__main__':
    main()
