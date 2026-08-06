"""Port of the DELIVERED wlp-decomposition estimator, driven entirely by wlp_model_70_150.toml.

decode (poly2 surfaces, sum-normalised) -> soft-tissue gate -> sigma_f weight -> coupled Huber-TV
-> f_w by closure. Same constants as the shipped model; nothing is re-fitted here.

`analytic=True` swaps the decode for the closed-form inverse f = Q^-1 [1, HU_lo, HU_hi] built from
the theoretical endpoints — zero fitted numbers — and keeps every other stage identical.

Self-check: `python3 wlp_delivered.py` scores the physiological set and compares against
provenance.phys_rmse in the TOML, which is what wlp_decomposition.jl's fig5 reports.
"""
import os
import tomllib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = tomllib.load(open(os.path.join(HERE, '..', '..', 'wlp_model_70_150.toml'), 'rb'))

CW = np.array(MODEL['poly2']['cw']); CL = np.array(MODEL['poly2']['cl']); CP = np.array(MODEL['poly2']['cp'])
SC_LO = np.array(MODEL['noise']['sigma_quad_low']); SC_HI = np.array(MODEL['noise']['sigma_quad_high'])
RHO = MODEL['noise']['rho']
GATE_LO, GATE_HI = MODEL['gate']['soft_hu_lo'], MODEL['gate']['soft_hu_hi']
TV_LAMBDA = MODEL['tv']['lambda']; TV_ITERS = MODEL['tv']['iters']; TV_EPS = MODEL['tv']['eps']
EP = MODEL['endpoints_hu']
THEO = np.array([EP['water'], EP['lipid'], EP['protein']], dtype=float)

def poly2(hl, hh):
    return np.stack([np.ones_like(hl), hl, hh, hl ** 2, hh ** 2, hl * hh], axis=-1)

def dpoly_lo(hl, hh):
    return np.stack([np.zeros_like(hl), np.ones_like(hl), np.zeros_like(hl), 2 * hl, np.zeros_like(hl), hh], axis=-1)

def dpoly_hi(hl, hh):
    return np.stack([np.zeros_like(hl), np.zeros_like(hl), np.ones_like(hl), np.zeros_like(hl), 2 * hh, hl], axis=-1)

def quad_sigma(c, H):
    return c[0] * H ** 2 + c[1] * H + c[2]

def decode_poly2(hl, hh):
    X = poly2(hl, hh)
    f = np.stack([X @ CW, X @ CL, X @ CP], axis=-1)
    return f / f.sum(axis=-1, keepdims=True)

def decode_analytic(hl, hh):
    """f = Q^-1 [1, HU_lo, HU_hi] — the closed-form inverse of volume-additive mixing, 0 fitted numbers."""
    Q = np.vstack([np.ones(3), THEO.T])
    rhs = np.stack([np.ones(hl.size), hl.ravel(), hh.ravel()])
    return np.linalg.solve(Q, rhs).T.reshape(hl.shape + (3,))

def sigma_f_var(hl, hh, analytic=False):
    """Per-voxel variance of (f_l, f_p): the measured sigma(HU) ladder pushed through the decode
    gradient (delta method), with the inter-energy correlation rho."""
    s_lo = quad_sigma(SC_LO, hl); s_hi = quad_sigma(SC_HI, hh)
    if analytic:
        Qi = np.linalg.inv(np.vstack([np.ones(3), THEO.T]))       # rows: f_w,f_l,f_p; cols: 1,HU_lo,HU_hi
        g = np.array([[Qi[1, 1], Qi[1, 2]], [Qi[2, 1], Qi[2, 2]]])
        gl_l, gh_l, gl_p, gh_p = g[0, 0], g[0, 1], g[1, 0], g[1, 1]
    else:
        Dl, Dh = dpoly_lo(hl, hh), dpoly_hi(hl, hh)
        gl_l, gh_l, gl_p, gh_p = Dl @ CL, Dh @ CL, Dl @ CP, Dh @ CP
    vl = gl_l ** 2 * s_lo ** 2 + gh_l ** 2 * s_hi ** 2 + 2 * RHO * gl_l * gh_l * s_lo * s_hi
    vp = gl_p ** 2 * s_lo ** 2 + gh_p ** 2 * s_hi ** 2 + 2 * RHO * gl_p * gh_p * s_lo * s_hi
    return vl, vp

def _shift(a, di, dj):
    """shifted[i,j] = a[i+di, j+dj]; also returns which entries are in bounds."""
    n, m = a.shape
    out = np.zeros_like(a); ok = np.zeros(a.shape, bool)
    si = slice(max(0, di), n + min(0, di)); di_dst = slice(max(0, -di), n + min(0, -di))
    sj = slice(max(0, dj), m + min(0, dj)); dj_dst = slice(max(0, -dj), m + min(0, -dj))
    out[di_dst, dj_dst] = a[si, sj]; ok[di_dst, dj_dst] = True
    return out, ok

def tv_coupled(yl, yp, mask, lam=TV_LAMBDA, iters=TV_ITERS, eps=TV_EPS, w=None):
    """Coupled edge-preserving Huber-TV on (f_l, f_p), lagged-diffusivity sweeps.
    den = w + sum_nbr lam/max(||grad f||, eps), w = 1/sigma_f^2. Simplex projected ONCE at the end."""
    fl = np.where(mask, np.nan_to_num(yl), 0.0); fp = np.where(mask, np.nan_to_num(yp), 0.0)
    wij = np.ones_like(fl) if w is None else np.where(np.isfinite(w), w, 1.0)
    Yl = np.where(mask, np.nan_to_num(yl), 0.0); Yp = np.where(mask, np.nan_to_num(yp), 0.0)
    for _ in range(iters):
        rl = wij * Yl; rp = wij * Yp; den = wij.copy()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nl, ok = _shift(fl, di, dj); npp, _ = _shift(fp, di, dj); nm, _ = _shift(mask, di, dj)
            use = ok & nm & mask
            d = np.sqrt((nl - fl) ** 2 + (npp - fp) ** 2)
            c = np.where(use, lam / np.maximum(d, eps), 0.0)
            rl += c * nl; rp += c * npp; den += c
        new_l = rl / den; new_p = rp / den
        fl = np.where(mask, new_l, fl); fp = np.where(mask, new_p, fp)
    a = np.maximum(fl, 0.0); b = np.maximum(fp, 0.0); s = a + b          # simplex, ONCE
    fl = np.where(s > 1, a / np.where(s > 1, s, 1.0), a)
    fp = np.where(s > 1, b / np.where(s > 1, s, 1.0), b)
    return np.where(mask, fl, np.nan), np.where(mask, fp, np.nan)

def deliver(hu_lo, hu_hi, analytic=False, lam=TV_LAMBDA):
    """Full delivered pipeline on one 2-D plane. Returns (delivered fractions, raw decode fractions)."""
    hl = hu_lo.astype(float); hh = hu_hi.astype(float)
    raw = decode_analytic(hl, hh) if analytic else decode_poly2(hl, hh)
    mask = (hh > GATE_LO) & (hh < GATE_HI)
    vl, vp = sigma_f_var(hl, hh, analytic)
    w = 1.0 / np.maximum(vl + vp, 1e-6)
    fl, fp = tv_coupled(raw[..., 1], raw[..., 2], mask, lam=lam, w=w)
    return np.stack([1 - fl - fp, fl, fp], axis=-1), np.where(mask[..., None], raw, np.nan)

if __name__ == '__main__':
    import pandas as pd
    import pca_mmd_test as M
    PHYS = M.PHYS
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: M.load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)[1]
            for g in ('circular', 'sector')}
    T, P = [], []
    for scan in sorted(gt.scan.unique()):
        g_ = 'circular' if 'circular' in scan else 'sector'
        lo = M.load_raw(os.path.join(PHYS, f'{scan}_vmi70keV_512x512x3_float32.raw'), np.float32)[1]
        hi = M.load_raw(os.path.join(PHYS, f'{scan}_vmi150keV_512x512x3_float32.raw'), np.float32)[1]
        d, _ = deliver(np.clip(lo, -1024, None), np.clip(hi, -1024, None))
        for _, g in gt[gt.scan == scan].iterrows():
            jj, ii = np.nonzero(labs[g_] == int(g.label))
            rpx = 11 if g_ == 'circular' else 7
            k = (ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2 <= rpx ** 2
            T.append([g.f_water, g.f_lipid, g.f_protein]); P.append(d[jj[k], ii[k]].mean(axis=0))
    T, P = np.array(T), np.array(P)
    got = np.sqrt(((P - T) ** 2).mean(axis=0))
    want = np.array(MODEL['provenance']['phys_rmse'])
    print('port self-check — physiological RMSE (eroded cores, middle slice)')
    for j, n in enumerate(('f_w', 'f_l', 'f_p')):
        print(f'  {n}: this port {got[j]:.5f}   wlp_decomposition.jl fig5 {want[j]:.5f}   '
              f'delta {100*(got[j]-want[j])/want[j]:+.1f}%')
    assert np.allclose(got, want, rtol=0.12), 'TV port does not reproduce the shipped numbers'
    print('OK — port reproduces the delivered estimator')
