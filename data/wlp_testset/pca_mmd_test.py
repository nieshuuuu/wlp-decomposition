"""Score the PCA-MMD notebook (03_standalone_vectorized_PCAmmd.ipynb) on the physiological test set.

The decomposition below is copied VERBATIM from the notebook's cells 7/13/15. Only the material
library changes: the notebook's LIBRARY holds Hamid's PCCT rod HU (air/water/iodine/HAp/collagen/
lipid), which is a scanner-specific calibration, not part of the method. Here the water/lipid/protein
endpoints are fitted on the 52 disjoint calibration cores, then the notebook's 3-pass barycentric
solver runs unchanged on the held-out physiological set.

    python3 pca_mmd_test.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
ASSET = os.path.join(HERE, "..", "..", "assets")
PHYS = os.path.join(HERE, "physiological")
CAL = os.path.join(HERE, "calibration")

N = 512
MIDZ = 1                      # notebook scores the mid slice: Julia size(v,3)÷2+1 = 2 → 0-based 1
CORE_RPX_CIRC = 11            # round(INS_R/RECON_PX_MM - EROSION_PX), wlp_decomposition.jl:485
CORE_RPX_SECT = 7             # wlp_decomposition.jl:896
ROD0 = 8

# ── notebook cell 7 ────────────────────────────────────────────────────────────────────────────
def fit_pca(points):
    pts = np.asarray(points, dtype=np.float64)
    finite = np.all(np.isfinite(pts), axis=1)
    fit_pts = pts[finite]
    if fit_pts.shape[0] < 2:
        raise ValueError('PCA requires >= 2 finite measurements')
    mean = fit_pts.mean(axis=0)
    centered = fit_pts - mean
    cov = (centered.T @ centered) / (fit_pts.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    for i in range(eigvecs.shape[1]):
        j = np.argmax(np.abs(eigvecs[:, i]))
        if eigvecs[j, i] < 0:
            eigvecs[:, i] *= -1.0
    return mean, eigvecs.T, eigvals

# ── notebook cell 13 ───────────────────────────────────────────────────────────────────────────
EPS = 1e-6

def signed_area(a, b, c):
    return 0.5 * ((b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1])
                  - (b[..., 1] - a[..., 1]) * (c[..., 0] - a[..., 0]))

def barycentric_batch(points, tri_verts):
    v0 = tri_verts[:, 0, :][None, :, :]
    v1 = tri_verts[:, 1, :][None, :, :]
    v2 = tri_verts[:, 2, :][None, :, :]
    p = points[:, None, :]
    A_full = signed_area(v0, v1, v2)
    return np.stack([signed_area(p, v1, v2) / A_full,
                     signed_area(v0, p, v2) / A_full,
                     signed_area(v0, v1, p) / A_full], axis=-1)

def is_inside(lambdas, eps=EPS):
    bounds = np.all((lambdas >= -eps) & (lambdas <= 1.0 + eps), axis=-1)
    return bounds & (np.abs(lambdas.sum(axis=-1) - 1.0) <= eps)

def edge_distances_batch(points, tri_verts):
    a = tri_verts[None, :, :, :]
    b = tri_verts[:, [1, 2, 0], :][None, :, :, :]
    p = points[:, None, None, :]
    ab = b - a
    ap = p - a
    ab2 = (ab ** 2).sum(axis=-1)
    ab2_safe = np.where(ab2 > 1e-30, ab2, 1.0)
    t = np.clip((ap * ab).sum(axis=-1) / ab2_safe, 0.0, 1.0)
    foot = a + t[..., None] * ab
    return np.linalg.norm(p - foot, axis=-1), foot

def closest_edge_per_triangle(edge_dist, edge_foot):
    M, K, _ = edge_dist.shape
    closest_idx = np.argmin(edge_dist, axis=-1)
    rows = np.arange(M)[:, None]
    cols = np.arange(K)[None, :]
    return edge_dist[rows, cols, closest_idx], edge_foot[rows, cols, closest_idx]

def barycentric_per_voxel(points, tri_verts):
    v0, v1, v2 = tri_verts[:, 0], tri_verts[:, 1], tri_verts[:, 2]
    A_full = signed_area(v0, v1, v2)
    return np.stack([signed_area(points, v1, v2) / A_full,
                     signed_area(v0, points, v2) / A_full,
                     signed_area(v0, v1, points) / A_full], axis=-1)

# ── notebook cell 15 ───────────────────────────────────────────────────────────────────────────
PASS_INTERIOR, PASS_EDGE, PASS_PROJECTION = 1, 2, 3

def _decompose_chunk(pca_points, points_orig, tri_verts_pca, library_values, triangles_idx,
                     water_idx, eps=EPS):
    M = pca_points.shape[0]
    Nm = library_values.shape[0]
    out = np.zeros((M, Nm), dtype=np.float64)
    pass_idx = np.zeros(M, dtype=np.int8)

    centroids = tri_verts_pca.mean(axis=1)
    diff_c = pca_points[:, None, :] - centroids[None, :, :]
    d_sq = (diff_c ** 2).sum(axis=-1)

    lambdas = barycentric_batch(pca_points, tri_verts_pca)
    inside = is_inside(lambdas, eps)
    has_int = inside.any(axis=1)

    if has_int.any():
        d_masked = np.where(inside, d_sq, np.inf)
        chosen = np.argmin(d_masked, axis=1)
        idx = np.where(has_int)[0]
        chosen_v = chosen[idx]
        out[idx[:, None], triangles_idx[chosen_v]] = lambdas[idx, chosen_v, :]
        pass_idx[idx] = PASS_INTERIOR

    pending = ~has_int
    if pending.any():
        edge_dist, edge_foot = edge_distances_batch(pca_points[pending], tri_verts_pca)
        min_edge = edge_dist.min(axis=-1)
        adheres = min_edge < eps
        any_adheres = adheres.any(axis=1)
        if any_adheres.any():
            d_masked_e = np.where(adheres, d_sq[pending], np.inf)
            chosen_e = np.argmin(d_masked_e, axis=1)
            sub = np.where(any_adheres)[0]
            global_idx = np.where(pending)[0][sub]
            chosen_v = chosen_e[sub]
            out[global_idx[:, None], triangles_idx[chosen_v]] = lambdas[pending][sub, chosen_v, :]
            pass_idx[global_idx] = PASS_EDGE
            pending = pending.copy()
            pending[global_idx] = False

    if pending.any():
        sub_pts = pca_points[pending]
        edge_dist, edge_foot = edge_distances_batch(sub_pts, tri_verts_pca)
        proj_dist, proj_foot = closest_edge_per_triangle(edge_dist, edge_foot)
        sub_d_sq = d_sq[pending]
        score = proj_dist + 1e-12 * (sub_d_sq / (sub_d_sq.max() + 1.0))
        chosen_p = np.argmin(score, axis=1)
        feet = proj_foot[np.arange(sub_pts.shape[0]), chosen_p]
        lam_proj = barycentric_per_voxel(feet, tri_verts_pca[chosen_p])
        lam_proj = np.clip(lam_proj, 0.0, None)
        sums = lam_proj.sum(axis=-1, keepdims=True)
        safe = sums > 0
        lam_proj = np.where(safe, lam_proj / np.where(safe, sums, 1.0), np.full_like(lam_proj, 1 / 3))
        global_idx = np.where(pending)[0]
        out[global_idx[:, None], triangles_idx[chosen_p]] = lam_proj
        pass_idx[global_idx] = PASS_PROJECTION

    # notebook's air rail: voxels whose nearest library point is the lowest-HU material are put on
    # the (lowest -> water) line. Needs Air present, else lipid inherits the rail and f_p is killed.
    lowest_idx = int(np.argmin(library_values.sum(axis=1)))
    dists = np.linalg.norm(points_orig[:, None, :] - library_values[None, :, :], axis=-1)
    selected = np.argmin(dists, axis=-1) == lowest_idx
    if selected.any():
        a = library_values[lowest_idx]
        ab = library_values[water_idx] - a
        t = np.clip(((points_orig[selected] - a) @ ab) / float(ab @ ab), 0.0, 1.0)
        idx = np.where(selected)[0]
        out[idx, :] = 0.0
        out[idx, lowest_idx] = 1.0 - t
        out[idx, water_idx] = t
        pass_idx[idx] = PASS_PROJECTION
    return out, pass_idx

def decompose(I1, I2, library_values, triangles_idx, water_idx, eps=EPS, chunk_size=200_000):
    flat_shape = I1.shape
    points = np.column_stack([I1.ravel(), I2.ravel()]).astype(np.float64)
    M, Nm = points.shape[0], library_values.shape[0]
    mean, W, eigvals = fit_pca(points)
    pca_points_full = (points - mean) @ W.T
    tri_verts_pca = (library_values[triangles_idx] - mean) @ W.T
    fractions = np.empty((M, Nm))
    pass_index = np.empty(M, dtype=np.int8)
    for s in range(0, M, chunk_size):
        e = min(s + chunk_size, M)
        f, p = _decompose_chunk(pca_points_full[s:e], points[s:e], tri_verts_pca,
                                library_values, triangles_idx, water_idx, eps)
        fractions[s:e], pass_index[s:e] = f, p
    return {'fractions': fractions.reshape(flat_shape + (Nm,)),
            'pass_index': pass_index.reshape(flat_shape), 'mean': mean, 'W': W, 'eigvals': eigvals}

# ── data ───────────────────────────────────────────────────────────────────────────────────────
def load_raw(path, dtype):
    return np.fromfile(path, dtype).reshape(3, N, N)[MIDZ]

def cores(labmap, lab, rpx):
    """Eroded interior core: voxels within rpx of the label centroid (wlp_decomposition.jl:672)."""
    jj, ii = np.nonzero(labmap == lab)
    if jj.size == 0:
        return None
    d2 = (ii - ii.mean()) ** 2 + (jj - jj.mean()) ** 2
    keep = d2 <= rpx ** 2
    return jj[keep], ii[keep]

def affine_decode(lo, hi, MU):
    """Unclamped affine inverse f = Q^-1·[1,HU70,HU150] — the theory baseline the README documents.
    Control only: identical to PCA-MMD's interior pass, but never projected onto the simplex."""
    Q = np.vstack([np.ones(3), MU.T])
    return np.linalg.solve(Q, np.stack([np.ones(lo.size), lo.ravel(), hi.ravel()])).T.reshape(lo.shape + (3,))

def scan_rois(folder, scan, labmap, gt, rpx, lib, tris, water_idx, mat_cols, MU):
    lo = load_raw(os.path.join(folder, f'{scan}_vmi70keV_512x512x3_float32.raw'), np.float32)
    hi = load_raw(os.path.join(folder, f'{scan}_vmi150keV_512x512x3_float32.raw'), np.float32)
    res = decompose(lo, hi, lib, tris, water_idx)
    frac = res['fractions'][..., mat_cols]
    aff = affine_decode(lo, hi, MU)
    rows = []
    for _, g in gt[gt.scan == scan].iterrows():
        c = cores(labmap, int(g.label), rpx)
        if c is None:
            continue
        v = frac[c]                                     # (n_core, 3)
        rows.append(dict(scan=scan, label=int(g.label),
                         t=np.array([g.f_water, g.f_lipid, g.f_protein]),
                         p=v.mean(axis=0), sd=v.std(axis=0, ddof=1), n=v.shape[0],
                         a=aff[c].mean(axis=0), pas=res['pass_index'][c], lo=lo[c], hi=hi[c]))
    return rows, frac, lo, hi

def metrics(t, r):
    """wlp_decomposition.jl:417 — R² is vs the identity line, not Pearson r²."""
    mt, mr = t.mean(), r.mean()
    st2 = ((t - mt) ** 2).mean(); sr2 = ((r - mr) ** 2).mean(); str_ = ((t - mt) * (r - mr)).mean()
    return dict(ccc=2 * str_ / (st2 + sr2 + (mt - mr) ** 2), slope=str_ / st2,
                rmse=np.sqrt(((r - t) ** 2).mean()),
                r2=1 - ((r - t) ** 2).sum() / ((t - mt) ** 2).sum(), sd_t=np.sqrt(st2))

def acf_len_of(resid_rows):
    """Voxels per independent sample along x (wlp_decomposition.jl:822): 1 + 2·Σ max(ACF,0)."""
    lag_num = np.zeros(7); lag_den = 0.0
    for r in resid_rows:
        lag_den += (r ** 2).mean() * r.size
        for d in range(7):
            lag_num[d] += (r[:r.size - d] * r[d:]).sum() if d else (r * r).sum()
    acf = lag_num / lag_den
    return 1 + 2 * np.maximum(acf[1:], 0).sum()

def main():
    # 1 ── endpoints from the 52 CALIBRATION cores. Pure linear mixing, no intercept:
    #      HU_e = Σ_m f_m · μ_{m,e}. This is the affine model the README documents.
    cal_gt = pd.read_csv(os.path.join(CAL, 'label_comps.csv'))
    cal_gt = cal_gt[cal_gt.scan.str.startswith('noise_sim')]     # the 52 cores the README documents;
    cal_lab = load_raw(os.path.join(CAL, 'labels_512x512x3_uint8.raw'), np.uint8)  # deliveredmap is a display thorax
    F, H = [], []
    for scan in sorted(cal_gt.scan.unique()):
        lo = load_raw(os.path.join(CAL, f'{scan}_vmi70keV_512x512x3_float32.raw'), np.float32)
        hi = load_raw(os.path.join(CAL, f'{scan}_vmi150keV_512x512x3_float32.raw'), np.float32)
        for _, g in cal_gt[cal_gt.scan == scan].iterrows():
            c = cores(cal_lab, int(g.label), CORE_RPX_CIRC)
            F.append([g.f_water, g.f_lipid, g.f_protein])
            H.append([lo[c].mean(), hi[c].mean()])
    F, H = np.array(F), np.array(H)
    MU, *_ = np.linalg.lstsq(F, H, rcond=None)                      # rows: water, lipid, protein
    resid = H - F @ MU
    print(f'endpoint fit on {len(F)} calibration cores, residual std '
          f'{resid[:, 0].std():.2f} / {resid[:, 1].std():.2f} HU (70/150 keV)')
    for nm, m in zip(('water', 'lipid', 'protein'), MU):
        print(f'  mu_{nm:<8s} ({m[0]:8.2f}, {m[1]:8.2f}) HU')

    AIR, WATER, LIPID, PROTEIN = 0, 1, 2, 3
    LIB = np.vstack([[-1000.0, -1000.0], MU])
    TRIS = np.array([[WATER, LIPID, PROTEIN], [LIPID, AIR, WATER]], dtype=np.int32)
    MAT_COLS = [WATER, LIPID, PROTEIN]
    # cond of the lipid/protein directions measured from water — wlp_decomposition.jl:1800
    print(f'cond(G) = {np.linalg.cond((MU[1:] - MU[0]).T):.1f}')

    # 2 ── decompose the held-out physiological set
    gt = pd.read_csv(os.path.join(PHYS, 'label_comps.csv'))
    labs = {g: load_raw(os.path.join(PHYS, f'labels_{g}_512x512x3_uint8.raw'), np.uint8)
            for g in ('circular', 'sector')}
    rois, maps = [], {}
    for scan in sorted(gt.scan.unique()):
        geom = 'circular' if 'circular' in scan else 'sector'
        rpx = CORE_RPX_CIRC if geom == 'circular' else CORE_RPX_SECT
        r, frac, lo, hi = scan_rois(PHYS, scan, labs[geom], gt, rpx, LIB, TRIS, WATER, MAT_COLS, MU)
        for x in r:
            x['geom'] = geom
        rois += r
        if scan in ('phys_circular_sim1', 'phys_sector_sim1'):
            maps[geom] = (frac, scan)
    print(f'scored {len(rois)} ROIs ({sum(r["geom"]=="circular" for r in rois)} circular + '
          f'{sum(r["geom"]=="sector" for r in rois)} sector)')

    # 3 ── SEM of the ROI mean, n_eff = N / acf_len (correlated noise ⇒ √N understates it)
    acf_len = acf_len_of([r['lo'] - r['lo'].mean() for r in rois])
    print(f'acf_len = {acf_len:.2f} voxels per independent sample')
    T = np.array([r['t'] for r in rois]); P = np.array([r['p'] for r in rois])
    SEM = np.array([r['sd'] / np.sqrt(r['n'] / acf_len) for r in rois])
    circ = np.array([r['geom'] == 'circular' for r in rois])

    # Where does the slope go? Every core voxel that leaves the triangle is projected back onto it,
    # a ONE-SIDED move applied before the ROI mean — Jensen bias, not noise. The unclamped affine
    # inverse is the same estimator without that projection, so the two slopes isolate it.
    pas = np.concatenate([r['pas'] for r in rois])
    print('pass mix over core voxels: ' + '  '.join(
        f'{nm} {100*np.mean(pas==k):.1f}%' for k, nm in ((1, 'interior'), (2, 'edge'), (3, 'projected'))))
    A = np.array([r['a'] for r in rois])
    for k, nm in enumerate(('f_w', 'f_l', 'f_p')):
        mp, ma = metrics(T[:, k], P[:, k]), metrics(T[:, k], A[:, k])
        print(f'  {nm}: slope PCA-MMD {mp["slope"]:.3f} vs unclamped affine {ma["slope"]:.3f}   '
              f'| RMSE {mp["rmse"]:.4f} vs {ma["rmse"]:.4f}')

    # 4 ── accuracy scatter
    names = ('f_w', 'f_l', 'f_p')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), dpi=130)
    for k, ax in enumerate(axes):
        t, p, s = T[:, k], P[:, k], SEM[:, k]
        m = metrics(t, p)
        lo_, hi_ = min(t.min(), (p - s).min()), max(t.max(), (p + s).max())
        d = 0.06 * (hi_ - lo_)
        ax.plot([lo_, hi_], [lo_, hi_], '--', color='gray', lw=1.2, zorder=1)
        ax.errorbar(t, p, yerr=s, fmt='none', ecolor=(0, 0, 0, 0.55), elinewidth=1.1, capsize=2.5, zorder=2)
        ax.scatter(t[circ], p[circ], s=26, c='steelblue', zorder=3, label='circular')
        ax.scatter(t[~circ], p[~circ], s=26, c='orange', zorder=3, label='sector')
        ax.set(xlim=(lo_ - d, hi_ + d), ylim=(lo_ - d, hi_ + d), aspect='equal',
               xlabel=f'true {names[k]}', ylabel='recovered' if k == 0 else '', title=names[k])
        ax.text(0.03, 0.97, f'RMSE   {m["rmse"]:.3f}\nCCC    {m["ccc"]:.3f}\n  sd(true) {m["sd_t"]:.3f}\n'
                            f'slope  {m["slope"]:.2f}\nR²     {m["r2"]:.3f}',
                transform=ax.transAxes, va='top', ha='left', fontsize=9, family='monospace')
        ax.grid(alpha=0.25)
        if k == 0:
            ax.legend(loc='lower right', fontsize=8)
        print(f'  {names[k]}: RMSE {m["rmse"]:.4f}  CCC {m["ccc"]:.4f}  slope {m["slope"]:.3f}  '
              f'R2 {m["r2"]:.4f}  sd_t {m["sd_t"]:.4f}')
    fig.suptitle(
        f'PCA-MMD on the physiological held-out set — n={len(rois)} ROIs '
        f'({circ.sum()} circular + {(~circ).sum()} sector), eroded cores, per-voxel decode, no denoising\n'
        'library endpoints fitted on the 52 disjoint calibration cores · blue=circular, orange=sector · '
        f'error bars = standard error of the ROI mean, n_eff = N/{acf_len:.1f} (correlated noise)',
        fontsize=10, fontweight='bold')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(ASSET, 'pcammd_phys_accuracy.png'))
    print('wrote pcammd_phys_accuracy.png')

    # 5 ── true / recovered / error maps, masked to the inserts (same decode as the scatter)
    for geom, rpx in (('circular', CORE_RPX_CIRC), ('sector', CORE_RPX_SECT)):
        frac, scan = maps[geom]
        labmap = labs[geom]
        tru = np.full((N, N, 3), np.nan)
        for _, g in gt[gt.scan == scan].iterrows():
            sel = labmap == int(g.label)
            tru[sel] = [g.f_water, g.f_lipid, g.f_protein]
        jj, ii = np.nonzero(~np.isnan(tru[..., 1]))
        pad = 25
        sl = (slice(max(0, jj.min() - pad), jj.max() + pad), slice(max(0, ii.min() - pad), ii.max() + pad))
        fig, axes = plt.subplots(3, 5, figsize=(12, 9.6), dpi=150,
                                 gridspec_kw=dict(width_ratios=[1, 1, 1, 0.07, 0.07]))
        for a in axes[:, 3:].ravel():
            a.axis('off')
        for row in range(3):
            tl = tru[sl][..., row]; rf = np.where(np.isnan(tl), np.nan, frac[sl][..., row])
            for col, (img, ttl, cm, cr) in enumerate((
                    (tl, 'true', 'jet', (0, 1)), (rf, 'recovered', 'jet', (0, 1)),
                    (rf - tl, 'error', 'RdBu_r', (-0.3, 0.3)))):
                ax = axes[row, col]
                im = ax.imshow(img, cmap=cm, vmin=cr[0], vmax=cr[1], interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                if row == 0:
                    ax.set_title(ttl, fontweight='bold')
                if col == 0:
                    ax.set_ylabel(('f_w', 'f_l', 'f_p')[row], fontweight='bold')
                if col == 1:
                    frac_im = im
                if col == 2:
                    err_im = im
        fig.colorbar(frac_im, ax=axes[:, 3], fraction=1.0, aspect=40,
                     label='fraction (true / recovered)')
        fig.colorbar(err_im, ax=axes[:, 4], fraction=1.0, aspect=40,
                     label='error (recovered − true)')
        fig.suptitle(f'{geom.capitalize()} phantom ({scan}) — PCA-MMD true & recovered (jet 0–1) '
                     'vs error (blue–white–red), f_w / f_l / f_p\n'
                     'per-voxel decode, no denoising — the scatter of a single voxel is the method, not an artifact',
                     fontsize=12, fontweight='bold')
        out = os.path.join(ASSET, f'pcammd_phys_maps_{geom}.png')
        fig.savefig(out, bbox_inches='tight')
        print(f'wrote {os.path.basename(out)}')

if __name__ == '__main__':
    main()
