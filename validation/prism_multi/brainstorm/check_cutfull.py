"""Full light-curve depths of the pipeline group cut (package reduction, slopes only) against SOSS:
scatter about a cubic in wavelength compared with what the errors allow.
  python prism_multi/brainstorm/check_cutfull.py      (from validation/)
"""
import numpy as np

R = 'wasp39/results/'
s = {o: np.load(R + f'soss_spectrum_self_ld_order{o}.npz') for o in (1, 2)}
st = {round(float(e), 2): (float(d), float(er)) for o in (2, 1)
      for e, d, er in zip(s[o]['edges'][:-1], s[o]['depth'], s[o]['error'])}
for name in ('prism_spectrum_trunccrds_best_ld', 'prism_spectrum_trunc_best_ld',
             'prism_spectrum_self_grow1_ld', 'prism_spectrum_best_ld'):
    p = np.load(R + name + '.npz')
    t = np.array([(float(a), float(b), float(c), *st[round(float(a), 2)])
                  for a, b, c in zip(p['edges'][:-1], p['depth'], p['error'])
                  if round(float(a), 2) in st])
    wl = t[:, 0] + 0.02
    for lo, hi in ((0.6, 2.06), (0.86, 2.06), (1.0, 1.7), (2.06, 2.84)):
        m = (wl > lo) & (wl < hi)
        if m.sum() < 5:
            continue
        unit = 1e6 if abs(t[m, 1]).max() < 1 else 1
        r = (t[m, 1] - t[m, 3])*unit
        ep, es = t[m, 2]*unit, t[m, 4]*unit
        c = np.polyval(np.polyfit(wl[m], r, 3), wl[m])
        chi2 = np.sum((r - c)**2/(ep**2 + es**2))
        print(f'{name:36s} {lo}-{hi}: {m.sum():3d} bins mean {r.mean():6.0f} rms {r.std():5.0f} '
              f'about cubic {(r - c).std():5.0f}; median errors PRISM {np.median(ep):4.0f} SOSS '
              f'{np.median(es):4.0f}; expected from errors '
              f'{np.hypot(np.median(ep), np.median(es)):4.0f}; chi2 {chi2:6.1f}/{m.sum() - 4}')
