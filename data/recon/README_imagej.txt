ImageJ → File → Import → Raw…
  Image type       = 32-bit Real  (*_float32.raw)   |   8-bit  (*_labels*_uint8.raw)
  Width = nx, Height = ny, Number of images = nz (= 3)   ·   ☑ Little-endian byte order
Column-major, NOT dim2-reversed (notebook figures use yreversed=true ⇒ ImageJ row 0 = top).
calibration/: noise_sim1..4 + deliveredmap ; labels = shared insert stack (8..20).
test/:  the SPANNING composition set (diverse_comps) only —
        circular_sim1..5 · sector_sim1..4 + sector_deliveredmap
        labels_circular (8..20) · labels_sector (8..23).
        The PHYSIOLOGICAL set (draw_wlp) shares this geometry and these label stacks; it lives only in
        data/wlp_phys_cache_70_150.jls and is not exported as raw, to keep this folder small.
VMI keV pair: 70 / 150.  label_comps.csv (per folder) → each scan's per-label
(f_water, f_lipid, f_protein) ground truth.
