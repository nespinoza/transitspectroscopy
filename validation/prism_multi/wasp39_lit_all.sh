#!/bin/bash
# juliet bin fits of the published PRISM light curves, six at a time, 2.8-4 um first; finished bins are
# skipped on a rerun. Run from validation/ after wasp39_lit_prepare.py and the white-light fits.
PY=~/anaconda3/envs/transitspectroscopy-py313/bin/python
OUT=runs/wasp39/juliet
run_one() {
  e=$OUT/err_$1_$2.txt
  if $PY prism_multi/wasp39_juliet.py fit $1 $2 2> "$e" >> $OUT/fit_$1.log; then rm -f "$e"; else echo "FAILED $1 $2" >> $OUT/failed_lit.log; fi
}
export -f run_one; export PY OUT
$PY -c "
import numpy as np
rows = []
for i in ('firefly', 'eureka', 'tshirt', 'tiberius', 'carter'):
    c = np.load('$OUT/lc_%s.npz' % i)['centres']
    rows += [(0 if 2.8 <= x < 4.0 else 1, j, i) for j, x in enumerate(c)]
for r in sorted(rows):
    print(r[2], r[1])
" | xargs -P 6 -L 1 bash -c 'run_one $0 $1'
echo finished
