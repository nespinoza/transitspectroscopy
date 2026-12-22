"""The package's read-error reference files (transitspectroscopy.core.read_weights.ReadErrors) from the fits of
read_weight_calib.py on the training transits, and a check of the package's weights against version 4's own.

Two files, so that no target weighs its reads with its own transits: 'others' (every star but TRAPPIST-1; WASP-39 is
never in training) for any target, 't1' for TRAPPIST-1.
  python prism_multi/read_weight_reference.py   (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/ref/prism_nrs1_sub512_read_errors[_t1].fits
"""
import sys

import numpy as np

sys.path.insert(0, '../tests')
import _support  # noqa: F401,E402
import flag_pipeline as FPL  # noqa: E402
import read_weight_calib as RW  # noqa: E402
import zero_group_model as ZG  # noqa: E402
from transitspectroscopy.core.read_weights import ReadErrors, prepare_read_weights  # noqa: E402

for tag, name, note in (('others', '', 'training transits of every star but TRAPPIST-1 and WASP-39'),
                        ('t1', '_t1', 'training fit used for TRAPPIST-1 in version 4')):
    C = RW.curves(RW.OUT/f'fit_{tag}.npz')
    s = lambda t, reg, k: tuple(float(x) for x in C['sig'][(t, reg)](k))                      # noqa: E731
    e = ReadErrors(zero_knots=tuple(RW.KZ), zero_own=s('Z', False, RW.KZ), zero_region=s('Z', True, RW.KZ),
                   group_knots=tuple(RW.KG), group_own=s('G', False, RW.KG), group_region=s('G', True, RW.KG),
                   bias_sd=C['sb'], bias_mean=C['mb'], noise_scale=C['kappa'], noise_scale_zero=C.get('kappa_z', 1.0),
                   read_noise=FPL.RN, reset_noise=float(ZG.KTC),
                   metadata=dict(instrument='NIRSPEC', detector='NRS1', mode='PRISM SUB512', training=note,
                                 source=f'validation/prism_multi/read_weight_calib.py, fit_{tag}.npz'))
    f = f'runs/prism_multi/ref/prism_nrs1_sub512_read_errors{name}.fits'
    e.save(f)
    print(f, ReadErrors.load(f))
    if tag == 'others':
        v = 'wasp39'
        X = np.load(f'runs/prism_multi/pipeline/{v}/extract.npz')['Xmed'].astype(float)
        z = np.load(f'runs/prism_multi/pipeline/{v}/zcal_scheme.npz')
        M, fl, _ = FPL.masks(X)
        Y = RW.SF.resp(RW.SF.TH_M2, X)
        no = np.zeros((1,) + fl.shape[1:], bool)
        w = prepare_read_weights(X, Y, np.concatenate([no, M['grow']]), fl.any(0), e, float(z['delta']),
                                 float(z['nshape']))
        same = ~z['guard'] & ~w.guarded & (z['om'].sum(0) > 0)
        print(f'zero group ratio {w.ratio:.5f} (version 4 {float(z["a"]):.5f}); largest weight difference '
              f'{np.abs(w.weights - z["om"])[:, same].max():.1e} over {same.sum()} pixels; guarded {w.guarded.sum()} '
              f'(version 4 {z["guard"].sum()}, with each pixel\'s own response)')
