#!/bin/bash
# All bins of prism_multi/wasp39_juliet.py, five at a time; finished bins are skipped on a rerun.
# Run from validation/. Optional argument: a tag; _u fits u1, u2 instead of q1, q2.
TAG=${1:-}
PY=~/anaconda3/envs/transitspectroscopy-py313/bin/python
OUT=runs/wasp39/juliet
run_one() {
  e=$OUT/err_$1_$2.txt
  if $PY prism_multi/wasp39_juliet.py fit $1 $2 500 dynamic_dynesty $TAG 2> "$e" >> $OUT/fit_$1$TAG.log; then rm -f "$e"; else echo "FAILED $1 $2" >> $OUT/failed.log; fi
}
export -f run_one; export PY OUT TAG
(for i in $(seq 0 55); do echo soss $i; echo prism $i; done; for i in $(seq 56 93); do echo prism $i; done) \
  | xargs -P 5 -L 1 bash -c 'run_one $0 $1'
echo finished
