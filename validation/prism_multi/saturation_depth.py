"""How deep do the archive ramps saturate, and how far does the full region spread? (check of the calibration request)

For every visit: per column, the peak light per group (first group difference, before anything fills), the depth
reached by the last group if the peak kept collecting (peak light x groups / fill) and, at the last group, the rows
that are full (level > FULL) against the rows whose OWN light would fill them by then (light per group x groups > FILL).
More full rows than the own-light count = charge spilled from full pixels into their neighbours (blooming).
  PRISM_ARCHIVE=1 python prism_multi/saturation_depth.py     (from validation/, PYTHONPATH=prism_multi)
Output: runs/prism_multi/diff/saturation_depth.{txt,npz}
"""
import json
from pathlib import Path

import numpy as np

import flow_law as FL

FILL, FULL = 53.5e3, 50e3
OUT = Path('runs/prism_multi/diff')


def main():
    FL.ARCH_EXCLUDE = ('vhs1256b_03375',)
    vf = FL.visit_files()
    rows, out = [], {}
    for v, fs in vf.items():
        h = json.loads(str(np.load(fs[0])['header']))
        ng = int(h['NGROUPS'])
        X, nint = FL.levels(v, vf)
        F = X[1] - X[0]
        r = F.max(0)                                                   # peak light per group, each column
        c = int(np.argmax(r))
        lit = r > 300
        depth = r*ng/FILL
        nfull = (X[-1] > FULL).sum(0)
        nown = (F*ng > FILL).sum(0)
        # group at which each row of the brightest column passes FULL (0 = never)
        k = np.argmax(X[:, :, c] > FULL, axis=0)
        k = np.where((X[:, :, c] > FULL).any(0), k + 1, 0)
        out[v] = np.r_[ng, nint, r[c], depth[c], nfull[c], nown[c], nfull.max(), (nfull > 0).sum(), lit.sum()]
        rows.append((v, ng, r[c], depth[c], nfull[c], nown[c], nfull.max(), (nfull > 0).sum(), (nfull > nown).sum(),
                     ' '.join(f'{x:d}' for x in k[k > 0])))
        print(f'{v:34s} {ng:4d} gr  peak {r[c]:7.0f} DN/gr  depth {depth[c]:5.2f}x  full rows {nfull[c]:2d} '
              f'(own light {nown[c]:2d})', flush=True)
    rows.sort(key=lambda x: -x[3])
    lines = [f'fill {FILL:.0f} DN, full = last-group level > {FULL:.0f} DN; brightest column; depth = peak light x '
             'groups / fill',
             f'{"visit":34s} {"groups":>6s} {"peak DN/gr":>10s} {"depth":>6s} {"full rows":>9s} {"own-light":>9s} '
             f'{"max full":>8s} {"cols full":>9s} {"cols bloom":>10s}  group each full row filled (brightest col)']
    for v, ng, r, d, nf, no, mx, ncf, nbl, ks in rows:
        lines.append(f'{v:34s} {ng:6d} {r:10.0f} {d:6.2f} {nf:9d} {no:9d} {mx:8d} {ncf:9d} {nbl:10d}  {ks}')
    (OUT/'saturation_depth.txt').write_text('\n'.join(lines) + '\n')
    np.savez(OUT/'saturation_depth.npz', **out)


if __name__ == '__main__':
    main()
