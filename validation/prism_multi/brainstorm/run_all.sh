#!/bin/bash
# All the quick checks behind cloude_brainstorming.md, in order; run from validation/.
# Results go to runs/prism_multi/brainstorm/logs. check_ross.py is left out: it downloads 1.5 GB per
# exposure (see its docstring) and its cropped output is reused.
set -u
PY=${PY:-$HOME/anaconda3/envs/transitspectroscopy-py313/bin/python}
B=prism_multi/brainstorm
L=runs/prism_multi/brainstorm/logs
mkdir -p "$L"
run() {
    name=$1; shift
    echo "== $name: $*"
    "$PY" "$@" > "$L/$name.log" 2>&1
    echo "   exit $?"
}
run depthmap $B/check_depthmap.py
run misc $B/check_misc.py
run prize $B/check_prize.py
run cut_split $B/check_cut_split.py
run cutfull $B/check_cutfull.py
run stretch_pixel $B/check_stretch_pixel.py 0.1
export PRISM_GHOST_SCALE=0.02
run diff_stage2 $B/check_differential.py stage2 runs/prism_multi/share_stage2_fit.npz
run diff_stage2_kept $B/check_differential.py stage2 runs/prism_multi/share_stage2_fit.npz kept
unset PRISM_GHOST_SCALE
run diff_stage6 $B/check_differential.py stage6 runs/prism_multi/reduced/stage6_lin.npz
run diff_stage6_kept $B/check_differential.py stage6 runs/prism_multi/reduced/stage6_lin.npz kept
run diff_static $B/check_differential.py static runs/prism_multi/static/sat_all.npz
run diff_static_kept $B/check_differential.py static runs/prism_multi/static/sat_all.npz kept
run classes $B/check_classes.py
run soft $B/check_soft.py
run colsum $B/check_colsum.py
run static_nonsat $B/check_static_nonsat.py
run laws $B/check_laws.py
run jitter $B/check_jitter.py
# lamp ramps and the laws derived from them (run with -I: they read downloaded files)
run lamp2 -I $B/check_lamp2.py
run lamp_law -I $B/check_lamp_law.py
run lamp_edge -I $B/check_lamp_edge.py
run lamp_test $B/check_lamp_test.py
run lamp_abs $B/check_lamp_abs.py
run flat4 -I $B/check_flat4.py
run flat4_rate -I $B/check_flat4_rate.py
run longramps -I $B/check_longramps.py runs/prism_multi/brainstorm/rate
run ross2 $B/check_ross2.py
run conservation $B/check_conservation.py
run colsum_lin $B/check_colsum_lin.py
run colsum_loss $B/check_colsum_loss.py
